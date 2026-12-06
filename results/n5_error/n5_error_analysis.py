"""N5 miss rates for YOLOv8s on VisDrone test-dev, defect seed 401."""
import csv
import gzip
import json
import logging
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.ndimage import distance_transform_cdt

WORKDIR = Path(__file__).resolve().parent
CODE = Path(r"F:\在研项目\UAV缺陷SCI\code")
RESULTS = CODE / "results_multi" / "test-dev"
SEED = 401
MODELS = ("T0s42", "T1s42")
CONDITIONS = ("clean", "dots_1", "col1_1", "clu3_1", "clu9_1", "mixed_1")
SIZES = ("S1", "S2", "S3", "S4")
DISTANCES = ("D0", "D1", "D2", "D3")
SIZE_LIMITS = (16**2, 32**2, 96**2)
LOGGER = logging.getLogger("n5")


def read_json(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


WS = " \n\r\t,[]"


def stream_predictions(path, min_score=0.25, chunk=1 << 23):
    """Parse a JSON list of flat prediction dicts incrementally; yield only score >= min_score."""
    decoder = json.JSONDecoder()
    buf, pos = "", 0
    with gzip.open(path, "rt", encoding="utf-8") as file:
        started = False
        while True:
            data = file.read(chunk)
            buf = buf[pos:] + data
            pos = 0
            while True:
                while pos < len(buf) and buf[pos] in WS:
                    if buf[pos] == "[":
                        started = True
                    pos += 1
                if pos >= len(buf):
                    break
                try:
                    obj, end = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    break  # incomplete object at buffer end
                pos = end
                if obj["score"] >= min_score:
                    yield obj
            if not data:
                if buf[pos:].strip(WS):
                    raise ValueError(f"Trailing data in {path}")
                break
        if not started:
            raise ValueError(f"No JSON list in {path}")


def corners(boxes):
    xyxy = np.asarray(boxes, dtype=float)
    xyxy[:, 2:] += xyxy[:, :2]
    return xyxy


def greedy_matches(annotations, predictions):
    """Return a found flag for each GT index, with stable input-order ties."""
    gt_by_class = defaultdict(list)
    pred_by_class = defaultdict(list)
    for index, ann in enumerate(annotations):
        gt_by_class[ann["category_id"]].append(index)
    for pred in predictions:
        if pred["category_id"] in gt_by_class:
            pred_by_class[pred["category_id"]].append(pred)

    found = np.zeros(len(annotations), dtype=bool)
    for category, candidates in pred_by_class.items():
        indices = np.asarray(gt_by_class[category])
        gt_boxes = corners([annotations[index]["bbox"] for index in indices])
        gt_areas = np.prod(gt_boxes[:, 2:] - gt_boxes[:, :2], axis=1)
        ordered = sorted(candidates, key=lambda pred: pred["score"], reverse=True)
        for box in corners([pred["bbox"] for pred in ordered]):
            matched = found[indices]
            if matched.all():
                break
            intersection = np.maximum(
                np.minimum(gt_boxes[:, 2:], box[2:]) -
                np.maximum(gt_boxes[:, :2], box[:2]), 0
            ).prod(axis=1)
            union = gt_areas + np.prod(box[2:] - box[:2]) - intersection
            iou = np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)
            iou[matched] = -1
            best = int(iou.argmax())
            if iou[best] >= 0.5:
                found[indices[best]] = True
    return found


def box_distance_bin(box, mask, distance):
    x, y, width, height = box
    image_h, image_w = mask.shape
    # Rounded xyxy bounds are used as half-open pixel slices.
    x0, x1 = max(0, round(x)), min(image_w, round(x + width))
    y0, y1 = max(0, round(y)), min(image_h, round(y + height))
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"Box {box} rounds to an empty rectangle in {mask.shape}")
    if mask[y0:y1, x0:x1].any():
        return 0
    nearest = min(
        distance[y0, x0:x1].min(),
        distance[y1 - 1, x0:x1].min(),
        distance[y0:y1, x0].min(),
        distance[y0:y1, x1 - 1].min(),
    )
    return 1 + int(nearest > 4) + int(nearest > 16)


def load_run(model, condition, handling):
    path = RESULTS / model / condition / f"s{SEED}" / handling
    gt = read_json(path / "ground_truth.json.gz")
    images = {image["id"]: (image["file_name"], image["height"], image["width"])
              for image in gt["images"]}
    annotations = defaultdict(list)
    predictions = defaultdict(list)
    for ann in gt["annotations"]:
        if ann["iscrowd"] == 0:
            annotations[ann["image_id"]].append(ann)
    for pred in stream_predictions(path / "predictions_filtered.json.gz"):  # Claude 11-26: MemoryError fix
        predictions[pred["image_id"]].append(pred)
    expected = sum(ann["iscrowd"] == 0 for ann in gt["annotations"])
    return images, annotations, predictions, expected


def analyze_condition(condition, defects):
    handlings = ("H0",) if condition == "clean" else ("H0", "H4")
    runs = {(model, handling): load_run(model, condition, handling)
            for model in MODELS for handling in handlings}
    images = runs[(MODELS[0], handlings[-1])][0]
    for key, (other_images, _, _, _) in runs.items():
        if other_images != images:
            raise ValueError(f"Image headers differ for {condition} {key}")
    defect_run = condition != "clean"
    counts = {key: np.zeros((len(SIZES), len(DISTANCES) if defect_run else 1, 2),
                            dtype=np.int64) for key in runs}
    defective_pixels = expected_pixels = 0
    spec = defects.condition_spec(condition)

    for index, (image_id, (name, height, width)) in enumerate(images.items(), 1):
        if defect_run:
            second_name, second_h, second_w = runs[(MODELS[1], "H4")][0][image_id]
            mask = defects.generate_mask(
                height, width, *spec, defects.test_seed(name, condition, SEED)
            )[0]
            other_mask = defects.generate_mask(
                second_h, second_w, *spec, defects.test_seed(second_name, condition, SEED)
            )[0]
            if not np.array_equal(mask, other_mask):
                raise ValueError(f"T0 and T1 H4 masks differ for {condition} {name}")
            del other_mask
            pixels = int(np.count_nonzero(mask))
            if not pixels:
                raise ValueError(f"Empty defect mask for {condition} {name}")
            if condition == "dots_1":
                defective_pixels += pixels
                expected_pixels += round(0.01 * height * width)
            distance = distance_transform_cdt(mask == 0, metric="chessboard")

        distance_bins = {}
        for key, (_, annotations, predictions, _) in runs.items():
            image_annotations = annotations.get(image_id, ())
            found = greedy_matches(image_annotations, predictions.get(image_id, ()))
            for ann, matched in zip(image_annotations, found):
                box = tuple(ann["bbox"])
                area = box[2] * box[3]
                size_bin = sum(area >= limit for limit in SIZE_LIMITS)
                if defect_run and box not in distance_bins:
                    distance_bins[box] = box_distance_bin(box, mask, distance)
                cell = counts[key][size_bin, distance_bins.get(box, 0)]
                cell[0] += 1
                cell[1] += matched
        if index % 100 == 0 or index == len(images):
            LOGGER.info("%s images %d/%d", condition, index, len(images))

    for (model, handling), result in counts.items():
        expected = runs[(model, handling)][3]
        actual = int(result[:, :, 0].sum())
        if actual != expected:
            raise ValueError(f"GT count mismatch for {model} {condition} {handling}: "
                             f"{actual} vs {expected}")
        LOGGER.info("%s %s %s GT count %d agrees with input", model, condition, handling, actual)
    if defect_run:
        LOGGER.info("%s H4 masks identical for T0 and T1 across %d images",
                    condition, len(images))
    if condition == "dots_1":
        if defective_pixels != expected_pixels:
            raise ValueError(f"dots_1 pixel count {defective_pixels} vs {expected_pixels}")
        LOGGER.info("dots_1 defective pixels %d; expected %d", defective_pixels, expected_pixels)
    return counts


def miss_rate(n_gt, n_found):
    return (n_gt - n_found) / n_gt if n_gt else float("nan")


def write_csv(results):
    with (WORKDIR / "miss_rates.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "condition", "handling", "size_bin", "distance_bin",
                         "n_gt", "n_found", "miss_rate"))
        for condition, runs in results.items():
            distances = ("no defects",) if condition == "clean" else DISTANCES
            for (model, handling), counts in runs.items():
                for size, size_counts in zip(SIZES, counts):
                    strata = list(zip(distances, size_counts))
                    strata.append(("all", size_counts.sum(axis=0)))
                    for distance, (n_gt, n_found) in strata:
                        rate = f"{miss_rate(n_gt, n_found):.10f}" if n_gt else ""
                        writer.writerow((model, condition, handling, size, distance,
                                         n_gt, n_found, rate))


def pct(count):
    return f"{100 * miss_rate(*count):.2f}" if count[0] else ""


def pooled_groups(results):
    for model in MODELS:
        for handling in ("H0", "H4"):
            pooled = sum(results[cond][(model, handling)] for cond in CONDITIONS[1:])
            yield f"{model[:2]} + {handling}", pooled
    for model in MODELS:
        yield f"{model[:2]} clean", results["clean"][(model, "H0")]


def write_summary(groups):
    size_rows = ["# Miss rate by size (%)", "",
                 "| Run | S1 | S2 | S3 | S4 |", "| --- | ---: | ---: | ---: | ---: |"]
    distance_rows = [
        "## Miss rate by distance (%)", "",
        "| Run | Size | D0 | D1 | D2 | D3 | No defects |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, counts in groups:
        by_size = [pct(count) for count in counts.sum(axis=1)]
        size_rows.append("| " + " | ".join([label, *by_size]) + " |")
        for size, size_counts in zip(SIZES[:2], counts[:2]):
            by_distance = [pct(count) for count in size_counts]
            if len(by_distance) == 1:
                by_distance = [""] * len(DISTANCES) + by_distance
            else:
                by_distance.append("")
            distance_rows.append("| " + " | ".join([label, size, *by_distance]) + " |")
    with (WORKDIR / "summary.md").open("x", encoding="utf-8", newline="\n") as file:
        file.write("\n".join([*size_rows, "", *distance_rows, ""]))


def write_figure(groups):
    # Keep Matplotlib's temporary config and font cache in the workdir.
    with tempfile.TemporaryDirectory(dir=WORKDIR) as cache:
        with patch.object(Path, "home", return_value=Path(cache)):
            import matplotlib
            matplotlib.get_cachedir()
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        with matplotlib.rc_context({"font.family": "sans-serif"}):
            fig = Figure(figsize=(8, 3.4), layout="constrained")
            FigureCanvasAgg(fig)
            left, right = fig.subplots(1, 2, sharey=True)
            for label, color in (("T0 + H0", "tab:blue"), ("T0 + H4", "tab:orange"),
                                 ("T0 clean", "0.35")):
                counts = groups[label]
                clean = label == "T0 clean"
                left.plot(range(4), [100 * miss_rate(*n) for n in counts.sum(axis=1)],
                          marker="o", color=color, linestyle="--" if clean else "-",
                          label=label)
                small = counts[:2].sum(axis=0)
                if clean:
                    right.axhline(100 * miss_rate(*small[0]), color=color, linestyle="--")
                else:
                    right.plot(range(4), [100 * miss_rate(*n) for n in small],
                               marker="o", color=color)
            left.set_xticks(range(4), ("<256", "256–<1,024", "1,024–<9,216", "≥9,216"))
            right.set_xticks(range(4), ("Inside", "1–4", "5–16", ">16"))
            left.set_xlabel("Ground-truth box area (px²)")
            right.set_xlabel("Distance to nearest defect (px)")
            left.set_ylabel("Miss rate (%)")
            right.set_title("S1 + S2")
            left.set_ylim(0, 100)
            left.legend(frameon=False)
            with (WORKDIR / "fig_n5.png").open("xb") as file:
                fig.savefig(file, format="png", dpi=300)


def main():
    sys.path.insert(0, str(CODE))
    import defects

    for name in ("miss_rates.csv", "summary.md", "fig_n5.png"):
        if (WORKDIR / name).exists():
            raise FileExistsError(WORKDIR / name)
    results = {condition: analyze_condition(condition, defects) for condition in CONDITIONS}
    clean_counts = results["clean"][(MODELS[0], "H0")].sum(axis=(0, 1))
    recall = clean_counts[1] / clean_counts[0]
    if not 0.2 <= recall <= 0.9:
        raise ValueError(f"Clean T0 recall out of range: {recall:.8f}")
    LOGGER.info("Clean T0 recall %.8f (%d/%d)", recall, clean_counts[1], clean_counts[0])
    groups = list(pooled_groups(results))
    write_csv(results)
    write_summary(groups)
    write_figure(dict(groups))
    LOGGER.info("Finished all N5 outputs")


if __name__ == "__main__":
    logging.basicConfig(filename=WORKDIR / "n5.log", encoding="utf-8", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        main()
    except Exception:
        LOGGER.exception("N5 analysis stopped")
        raise SystemExit(1)
