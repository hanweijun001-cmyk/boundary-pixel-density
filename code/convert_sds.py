"""Build an Ultralytics dataset from labelled SeaDronesSee ODv2 COCO files.

Repeat --source for official JSON/image-directory pairs and --split for
train, val (development), or test. Lists contain one exact filename per line.
The target must be new, with an existing parent on the same volume as the
images. Images are hardlinked, never copied; do not edit them in place.
"""

import argparse
import json
import math
import os
from pathlib import Path


NAMES = dict(enumerate(("swimmer", "boat", "jetski", "life_saving_appliances", "buoy"), 1))
PROTECTED = (Path("F:/\u5171\u4eab\u8d44\u4ea7"), Path("F:/new project"))


def output_path(path):
    absolute = Path(os.path.abspath(path))
    resolved = absolute.resolve()
    for protected in PROTECTED:
        for candidate in (absolute, resolved):
            if any(root == candidate or root in candidate.parents
                   for root in (protected, protected.resolve())):
                raise ValueError(f"Output is inside a protected tree: {candidate}")
    if absolute.exists() or absolute.is_symlink() or resolved.exists():
        raise ValueError(f"Target must not exist: {absolute}")
    if not resolved.parent.is_dir():
        raise ValueError(f"Target parent must already exist: {resolved.parent}")
    return resolved


def load_sources(sources):
    records, image_ids, annotation_ids = {}, set(), set()
    for annotation_path, image_dir in sources:
        document = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
        categories = {row["id"]: row["name"] for row in document["categories"] if row["id"] != 0}
        if categories != NAMES:
            raise ValueError(f"Unexpected ODv2 categories in {annotation_path}")
        if not document["annotations"]:
            raise ValueError(f"No GT in {annotation_path}; do not use official test_nogt")
        by_id = {}
        for image in document["images"]:
            name, image_id = image["file_name"], image["id"]
            if (Path(name).name != name or any(char in name for char in "/\\:")
                    or Path(name).suffix.lower() not in (".jpg", ".jpeg", ".png")):
                raise ValueError(f"Expected a plain image filename: {name!r}")
            if name.casefold() in records or image_id in image_ids:
                raise ValueError(f"Duplicate image name or ID: {name}, {image_id}")
            entry = (image, Path(image_dir) / name, [])
            records[name.casefold()] = entry
            by_id[image_id] = entry
            image_ids.add(image_id)
        for annotation in document["annotations"]:
            annotation_id = annotation["id"]
            if annotation_id in annotation_ids or annotation["image_id"] not in by_id:
                raise ValueError(f"Duplicate annotation ID or unknown image: {annotation_id}")
            by_id[annotation["image_id"]][2].append(annotation)
            annotation_ids.add(annotation_id)
    return records


def convert_box(annotation, image):
    category = annotation["category_id"]
    if category not in NAMES or annotation.get("iscrowd", 0) or annotation.get("ignore", 0):
        raise ValueError(f"Unsupported category/crowd/ignore annotation: {annotation['id']}")
    left, top, width, height = annotation["bbox"]
    image_width, image_height = image["width"], image["height"]
    if (not all(math.isfinite(value) for value in (left, top, width, height))
            or not (0 <= left < left + width <= image_width
                    and 0 <= top < top + height <= image_height)):
        raise ValueError(f"Invalid bbox in {image['file_name']}: {annotation['id']}")
    area = annotation.get("area", width * height)
    if not math.isclose(area, width * height, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(f"Unexpected bbox area for annotation {annotation['id']}")
    values = ((left + width / 2) / image_width, (top + height / 2) / image_height,
              width / image_width, height / image_height)
    label = f"{category - 1} " + " ".join(f"{value:.12g}" for value in values)
    return label, {**annotation, "area": area, "iscrowd": 0}


def prepare_splits(split_specs, records, volume):
    prepared, seen = {}, set()
    for split, list_path in split_specs:
        if split not in ("train", "val", "test") or split in prepared:
            raise ValueError(f"Invalid or repeated split: {split!r}")
        names = Path(list_path).read_text(encoding="utf-8").splitlines()
        rows, stems = [], set()
        for name in (line.strip() for line in names if line.strip()):
            entry = records.get(name.casefold())
            if entry is None or entry[0]["file_name"] != name:
                raise ValueError(f"Unknown exact filename in {list_path}: {name!r}")
            image, source, annotations = entry
            stem = Path(name).stem.casefold()
            if name in seen or stem in stems:
                raise ValueError(f"Repeated image or label stem in split lists: {name}")
            if not source.is_file():
                raise ValueError(f"Missing source image: {source}")
            source = source.resolve()
            if source.stat().st_dev != volume:
                raise ValueError(f"Cannot hardlink across volumes: {source}")
            converted = [convert_box(annotation, image) for annotation in annotations]
            seen.add(name)
            stems.add(stem)
            rows.append((image, source, converted))
        if not rows:
            raise ValueError(f"Empty split list: {list_path}")
        prepared[split] = rows
    return prepared


def write_dataset(target, prepared):
    target.mkdir()
    (target / "gt").mkdir()
    categories = [{"id": key, "name": name} for key, name in NAMES.items()]
    for split, rows in prepared.items():
        images = target / "images" / split
        labels = target / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        gt = {"info": {"description": f"SeaDronesSee ODv2 {split}"},
              "images": [], "annotations": [], "categories": categories}
        for image, source, converted in rows:
            name = image["file_name"]
            os.link(source, images / name)
            (labels / Path(name).with_suffix(".txt")).write_text(
                "".join(f"{label}\n" for label, _annotation in converted), encoding="utf-8")
            gt["images"].append(image)
            gt["annotations"].extend(annotation for _label, annotation in converted)
        (target / "gt" / f"{split}.json").write_text(
            json.dumps(gt, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{split}: {len(rows)} images, {len(rows)} label files, "
              f"{len(gt['annotations'])} boxes, {sum(not row[2] for row in rows)} empty labels")
    if {"train", "val"} <= prepared.keys():
        lines = [f"path: {json.dumps(target.as_posix(), ensure_ascii=False)}"]
        lines.extend(f"{split}: images/{split}" for split in prepared)
        lines.append("names:")
        lines.extend(f"  {key - 1}: {name}" for key, name in NAMES.items())
        (target / "dataset.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--source", nargs=2, action="append", required=True,
                        metavar=("ANNOTATIONS", "IMAGE_DIR"))
    parser.add_argument("--split", nargs=2, action="append", required=True,
                        metavar=("NAME", "FILE_LIST"))
    args = parser.parse_args()
    try:
        target = output_path(args.target)
        records = load_sources(args.source)
        prepared = prepare_splits(args.split, records, target.parent.stat().st_dev)
        write_dataset(target, prepared)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Conversion failed: {error}\n"
                    "If writing had started, the new target may be incomplete.\n")


if __name__ == "__main__":
    main()
