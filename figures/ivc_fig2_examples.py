"""Fig. 2. Defects differ in how much image they border, not only in how many pixels they cover."""
import argparse
import csv
import re
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import figlib_ivc as fi
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.patches import Rectangle
from ivc_fig3_descriptors import run, save_checked, setup_figure

ROOT = Path(__file__).resolve().parent.parent
SEED = 401
SIDE = 64
REAL_LABELS = {"real_decam": "DECam", "real_decamctr": "DECam centre",
               "real_hayabusa": "Hayabusa2"}
REAL_CHOICES = {"real_decam": "H4", "real_decamctr": "H0", "real_hayabusa": "H4"}


def import_evaluation():
    """Load the actual evaluator even if its unused COCO scoring extra is absent."""
    try:
        import evaluate_multi_v2 as ev
    except ModuleNotFoundError as exc:
        if exc.name != "pycocotools":
            raise

        def unavailable(*args, **kwargs):
            raise RuntimeError("COCO scoring requires pycocotools")

        modules = {"pycocotools": ModuleType("pycocotools")}
        for child, symbol in (("coco", "COCO"), ("cocoeval", "COCOeval")):
            name = f"pycocotools.{child}"
            modules[name] = ModuleType(name)
            setattr(modules[name], symbol, unavailable)
        with patch.dict(sys.modules, modules):
            import evaluate_multi_v2 as ev
            import evaluate_realmap as real
        return ev, real, True

    import evaluate_realmap as real
    return ev, real, False


def select_image():
    from study_io import jpeg_shape, split_paths

    folder, annotations = split_paths("test-dev")
    paths = sorted(folder.glob("*.jpg"))
    if len(paths) != 1610:
        raise RuntimeError(f"test-dev: expected 1610 images, found {len(paths)}")
    for count, path in enumerate(paths, start=1):
        shape = jpeg_shape(fi.read_input(path))
        if count == 1:
            first = path, shape
        if shape == (765, 1360):
            break
    else:
        path, shape = first
    if not (annotations / f"{path.stem}.txt").is_file():
        raise FileNotFoundError(annotations / f"{path.stem}.txt")
    return path, shape, count


def references():
    brief = fi.read_input(Path("F:/codex_tasks/2026-11-28_fig45/brief.md"))
    mapping = brief.read_text(encoding="utf-8").split("## Shared label mapping", 1)[1]
    labels = dict(re.findall(r'(\w+(?:\.\d+)?(?:_maskerr)?) "([^"]+)"',
                             mapping.split("Studies:", 1)[0]))
    labels = {key: label.replace("3x3", "3×3").replace("9x9", "9×9")
              for key, label in labels.items()}
    labels.update(REAL_LABELS)

    csv_path = ROOT / "code/results_multi/descriptor_compare/descriptor_values.csv"
    with fi.read_input(csv_path).open(encoding="utf-8", newline="") as stream:
        means = {row["condition"]: float(row["boundary_density"]) for row in csv.DictReader(stream)}

    table = fi.read_input(ROOT / "manuscript/06_tables_figures.md").read_text(encoding="utf-8")
    rows = re.findall(r"(?m)^\| ([\w.]+) \| [^|]+ \| [^|]+ \| (0\.\d+) \| [^|]+ \| (H[04]) \|$", table)
    table_values = {key: float(density) for key, density, _ in rows}
    choices = {key: choice for key, _, choice in rows}
    assert means.keys() == table_values.keys() == choices.keys()
    choices.update(REAL_CHOICES)

    protocol = fi.read_input(ROOT / "PROTOCOL.md").read_text(encoding="utf-8")
    real_refs = {
        key: float(re.search(rf"{key}\s+\([^\n]*?\bdensity ~(0\.\d+)", protocol)[1])
        for key in REAL_LABELS
    }
    return labels, means, table_values, real_refs, choices


def synthetic_examples(ev, image, filename):
    # evaluate_realmap changes three aliases on ev. defects holds the original
    # synthetic aliases that evaluate_multi_v2.pipeline uses before that change.
    from defects import CONDITIONS, condition_spec, generate_mask, test_seed

    h, w = image.shape[:2]
    for condition in CONDITIONS[1:]:
        spec = condition_spec(condition)
        mask, values, units = generate_mask(h, w, *spec, test_seed(filename, condition, SEED))
        supplied = mask
        if condition.endswith("_maskerr"):
            supplied = ev.drop_units(mask, units, .1, test_seed(filename, condition, SEED, True))
        yield condition, ev.apply_defects(image, mask, values), mask, supplied


def crop_position(supplied):
    h, w = supplied.shape
    rows, cols = np.nonzero(supplied)
    # Double the coordinates to use the exact pixel-centre midpoint in integers.
    # np.nonzero returns row-major order, so argmin also resolves ties.
    distance = (2 * rows - (h - 1)) ** 2 + (2 * cols - (w - 1)) ** 2
    nearest = distance.argmin()
    row, col = int(rows[nearest]), int(cols[nearest])
    x0 = min(max(col - SIDE // 2, 0), w - SIDE)
    y0 = min(max(row - SIDE // 2, 0), h - SIDE)
    return x0, y0, row, col


def draw(image, crops, labels):
    width, height = 137, 106
    fig = setup_figure(height)
    panel = 20
    for i, (condition, crop, density, choice, _, _) in enumerate(crops, start=1):
        row, col = divmod(i, 6)
        x = (col + 0.5) * width / 6
        y = 74 - row * 32
        ax = fig.add_axes([(x - panel / 2) / width, y / height, panel / width, panel / height])
        ax.imshow(crop, interpolation="nearest")
        ax.set_axis_off()
        label = labels[condition]
        # Mathtext scales the subscript to 70%, so size the symbol separately.
        symbol = TextArea(r"$\rho_b$", textprops={"fontsize": 11.5})
        value = TextArea(f"= {density:.4f}  {choice}", textprops={"fontsize": 8})
        density_line = HPacker(children=[symbol, value], align="baseline", pad=0, sep=2)
        fig.add_artist(AnnotationBbox(density_line, (x / width, (y + panel + 0.8) / height),
                                      xycoords=fig.transFigure, box_alignment=(0.5, 0),
                                      frameon=False, pad=0))
        fig.text(x / width, (y + panel + 5.2) / height, label, fontsize=8,
                 ha="center", va="bottom")

    clean = fig.add_axes([1.25 / width, 74 / height, panel / width, panel / height])
    clean.imshow(image[:, :, ::-1], interpolation="nearest")
    for _, _, _, _, x0, y0 in crops:
        clean.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), SIDE, SIDE, fill=False,
                                  edgecolor="white", linewidth=0.5))
    clean.set_axis_off()
    fig.text(1 / 12, (74 + panel + 5.2) / height, "Clean image", fontsize=8,
             ha="center", va="bottom")

    key_entries = [
        (fi.HANDLING_COLOR["P8"], "none", "boundary pixel (removed by 3×3 erosion)"),
        ("black", "none", "dead (0)"),
        ("white", "gray", "hot (255)"),
    ]
    handles = [Line2D([], [], linestyle="none", marker="s", markersize=6,
                      markerfacecolor=face, markeredgecolor=edge, markeredgewidth=0.5)
               for face, edge, _ in key_entries]
    fig.legend(handles, [label for _, _, label in key_entries], ncols=3, fontsize=8,
               loc="center", bbox_to_anchor=(0.5, 6 / height), frameon=False,
               handlelength=0.85, handleheight=0.85, handletextpad=0.4, columnspacing=1.3)
    fig.text(0.5, 1.2 / height, "Unmapped defects are shown in their original colours.",
             ha="center", va="bottom", fontsize=8)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opencv-site", type=Path, help="Path to an existing OpenCV package directory")
    args = parser.parse_args()
    if args.opencv_site is not None:
        sys.path.append(str(args.opencv_site))
    sys.path.insert(0, str(ROOT / "code"))

    import cv2
    from camera_policy import BOUNDARY_THRESHOLD, camera_handling

    assert BOUNDARY_THRESHOLD == fi.THRESHOLD_DENSITY
    ev, real, scoring_unavailable = import_evaluation()
    for name in ("defects.py", "study_io.py", "evaluate.py", "evaluate_multi_v2.py",
                 "evaluate_realmap.py", "make_conditions.py", "camera_policy.py"):
        fi.read_input(ROOT / "code" / name)
    fi.read_input(ROOT / "realmap/realmap.py")
    fi.read_input(real.realmap.DECAM)
    fi.read_input(real.realmap.HAYABUSA)
    labels, means, table_values, real_refs, choices = references()
    path, (h, w), inspected = select_image()
    image = ev.image_read(path)
    assert image.shape == (h, w, 3)
    violet = np.rint(np.array(to_rgb(fi.HANDLING_COLOR["P8"])) * 255).astype(np.uint8)

    def examples():
        yield from synthetic_examples(ev, image, path.name)
        for condition in real.CAMERAS:
            mask, values, _ = real.real_mask(h, w, condition)
            yield condition, ev.apply_defects(image, mask, values), mask, mask

    crops = []
    check = []
    windows = []
    mismatches = []
    report_path = fi.OUT / "check_figs_schematic.txt"
    previous = report_path.read_text(encoding="utf-8").split("\nRound 2", 1)[0]
    baseline = {key: (float(density), choice) for key, density, choice in re.findall(
        r"(?m)^(\w+[.\w]*)\s+(0\.\d+)\s+0\.\d+\s+\S+\s+\d+\.\d+\s+(H[04]) /", previous)}
    kernel = np.ones((3, 3), np.uint8)
    for condition, defective, true_mask, supplied in examples():
        eroded = cv2.erode(supplied, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        boundary = (supplied != 0) & (eroded == 0)
        density = boundary.sum() / boundary.size
        choice = camera_handling(density)
        old_density, old_choice = baseline[condition]
        if boundary.sum() != round(old_density * boundary.size) or choice != old_choice:
            raise RuntimeError(f"{condition}: density or choice differs from round 1")

        x0, y0, row, col = crop_position(supplied)
        window = np.s_[y0:y0 + SIDE, x0:x0 + SIDE]
        rgb = defective[window][:, :, ::-1].copy()
        rgb[boundary[window]] = violet
        crops.append((condition, rgb, density, choice, x0, y0))
        crop_info = f"x=[{x0},{x0 + SIDE}), y=[{y0},{y0 + SIDE}); nearest (row, col)=({row}, {col})"
        windows.append(f"{condition}: {crop_info}.")

        reference = means[condition] if condition in means else real_refs[condition]
        table_value = f"{table_values[condition]:.5f}" if condition in table_values else "—"
        expected = choices[condition]
        if choice != expected:
            mismatches.append(condition)
        full_count, crop_count = int(true_mask.sum()), int(true_mask[window].sum())
        if not supplied[window].any() or not crop_count:
            raise RuntimeError(f"{condition}: crop has no mapped defect")
        unmapped_crop = np.count_nonzero(true_mask[window] & (supplied[window] == 0))
        check.append(f"{condition:16s} {density:.9f}  {reference:.9f}  {table_value:>7s}  "
                     f"{density/reference:7.4f}  {choice} / {expected}   "
                     f"{full_count:5d} / {int(supplied.sum()):5d}   "
                     f"{crop_count:4d} / {int(boundary[window].sum()):4d} / {unmapped_crop:4d}  {crop_info}")

    if mismatches:
        raise RuntimeError(f"Rule choices differ from the reference: {mismatches}")
    short_labels = {key: label.replace("Columns ", "Cols ").replace("Clusters ", "")
                    .replace(" (held-out)", "").replace(", 10% unmapped", "\n10% missing")
                    for key, label in labels.items()}
    fig = draw(image, crops, short_labels)
    notes = [
        __doc__,
        f"VisDrone2019-DET test-dev {path.name}, {w}×{h}, defect seed {SEED}.",
        f"Study JPEG decoder via OpenCV {cv2.__version__}; BGR converted to RGB for display.",
        "Nearest-neighbour crops. Only supplied-mask boundary pixels are coloured, using zero-padded 3×3 erosion.",
        f"{SIDE}×{SIDE} native-pixel windows centred on the supplied-mask defect pixel nearest the image centre. "
        "Ties use smallest row then column. Windows shift inward if needed. Coordinates are zero-based.",
        *windows,
    ]
    if scoring_unavailable:
        notes.append("COCO scoring is outside the data path; unavailable scoring entry points would raise on use.")
    report = [
        "CHECK PASS. Evaluation decoder, density, rule choice and mapped crop checks.",
        f"VisDrone test-dev: {path.name} ({w}×{h}), first matching size in sorted list "
        f"({inspected} JPEG headers inspected), defect seed {SEED}.",
        f"Crops: {SIDE}×{SIDE}. Windows are zero-based half-open intervals in native pixels.",
        "Centre: closest supplied-mask defect to the image midpoint by squared Euclidean distance, "
        "ties by row then column. Origin is (column − 32, row − 32), clamped to the image.",
        "Synthetic comparators: descriptor_values.csv means over 24 validation filenames at 1360×765; Table 1 rounds them.",
        "Real-map comparators are approximate PROTOCOL.md values; descriptor_values.csv has no real-map means.",
        "Ratio = image density / reference. Both mask-error images carry every generated defect.",
        "Border: figure treats outside the image as clean; descriptor CSV code uses OpenCV's default erosion border.",
        "Condition        Image ρ_b    Reference ρ_b  Table 1  Ratio    Rule/expected  "
        "Full true/supplied   Crop true/boundary/unmapped  Window and nearest mapped pixel",
        *check,
        f"Rule mismatches: {', '.join(mismatches) if mismatches else 'none'}.",
        f"All {len(crops)} crops contain mapped defects. All full-image boundary counts and choices match round 1.",
    ]
    report.append("Label changes: " + "; ".join(
        f"{labels[key]} → {label.replace(chr(10), ' / ')}"
        for key, label in short_labels.items() if label != labels[key]))
    save_checked(fig, "fig2_examples", __file__, report, [], notes)


if __name__ == "__main__":
    run("fig2_examples", main)
