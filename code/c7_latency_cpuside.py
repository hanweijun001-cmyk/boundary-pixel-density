"""Reconstruct the 2026-11-25 CPU-side C7 table on 2026-11-28.

The matching variant uses timing_v2b for YOLO dots_0.1 and dots_1,
timing_v2 for its other defects, and rtdetr_timing and sds_timing as stored.
It shares one default_rng(20261125) across studies in c7_latency.py order.

Run this script to print the matched table. Use --write-repro to create the
Markdown and JSON audit in results_multi/c7_latency.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from c7_latency import DEFECT, OUT, ROOT, STUDIES, cluster_ci, skip_set


SEED = 20261125
TIMES = {"yolo": "inference_nms_ms", "rtdetr": "inference_postprocess_no_nms_ms",
         "sds": "inference_nms_ms"}
HEADER = [
    "| study | P8 CPU-side ms | H4 CPU-side ms | diff ms [95% cluster CI] | change |",
    "|---|---|---|---|---|",
]


def timing_path(study, condition, handling, prefer_repeat=False):
    folder = STUDIES[study](condition)
    unit = Path("T1s42") / condition / "s401" / handling / "images.json"
    repeat = folder.with_name(folder.name + "_b") / unit
    return repeat if prefer_repeat and repeat.is_file() else folder / unit


def cpu_ms(study, record):
    return float(record["latency_ms"]) - float(record[TIMES[study]])


@lru_cache(maxsize=None)
def load(study, path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    records = {row["file_name"]: (row["group"], cpu_ms(study, row)) for row in rows}
    if not records or len(records) != len(rows):
        raise ValueError(f"Empty unit or duplicate image names in {path}")
    return records


def study_result(study, rng, prefer_repeat):
    skip = skip_set(study)
    groups, p8, h4, conditions = [], [], [], []
    for condition in DEFECT:
        chosen = "H0" if condition in skip else "H4"
        p8_path = timing_path(study, condition, chosen, prefer_repeat)
        h4_path = timing_path(study, condition, "H4", prefer_repeat)
        a, b = load(study, p8_path), load(study, h4_path)
        if a.keys() != b.keys() or any(a[name][0] != b[name][0] for name in b):
            raise ValueError(f"{study} {condition}: image names or groups differ")
        names = sorted(b)
        groups.extend(b[name][0] for name in names)
        p8.extend(a[name][1] for name in names)
        h4.extend(b[name][1] for name in names)
        conditions.append(dict(condition=condition, p8_handling=chosen, images=len(names),
                               p8_source=p8_path.relative_to(ROOT).as_posix(),
                               h4_source=h4_path.relative_to(ROOT).as_posix()))
    p8, h4 = np.array(p8), np.array(h4)
    diffs = p8 - h4
    return dict(study=study, images=len(diffs), p8_mean_ms=float(p8.mean()),
                h4_mean_ms=float(h4.mean()), diff_ms=float(diffs.mean()),
                diff_ci95=cluster_ci(groups, diffs, rng, n=2000),
                rel_change=float(diffs.mean() / h4.mean()), per_condition=conditions)


def evaluate(seed=SEED, prefer_repeat=False):
    rng = np.random.default_rng(seed)
    return [study_result(study, rng, prefer_repeat) for study in STUDIES]


def table_rows(results):
    rows = []
    for result in results:
        lo, hi = result["diff_ci95"]
        rows.append(f"| {result['study']} | {result['p8_mean_ms']:.2f} | "
                    f"{result['h4_mean_ms']:.2f} | {result['diff_ms']:.2f} "
                    f"[{lo:.2f}, {hi:.2f}] | {100 * result['rel_change']:.1f}% |")
    return rows


def write_repro(default):
    original = OUT / "c7_latency_cpuside.md"
    expected = [line for line in original.read_text(encoding="utf-8").splitlines()
                if any(line.startswith(f"| {study} |") for study in STUDIES)]
    if len(expected) != len(STUDIES):
        raise ValueError(f"Expected one original table row per study in {original}")

    notes = [
        "# C7 CPU-side latency reproduction, 2026-11-28",
        "",
        "CPU-side time is computed per image as latency minus inference/postprocessing time. "
        "YOLO and SDS store that time as `inference_nms_ms`. RT-DETR stores it as "
        "`inference_postprocess_no_nms_ms` (see `evaluate_multi_v2.py`). "
        "Pairs are sorted by filename within each of the 14 defects, with T1s42 and s401. "
        "One RNG is consumed across YOLO, RT-DETR and SDS in that order. The bootstrap uses "
        "2,000 resamples of the original sequence or video groups.",
        "",
        "The folders as stored are the exact view used by `c7_latency.py`, including any "
        "previously merged units. Its total-latency means from those paths agree with the "
        "archived total-latency table in all three studies. The script has no separate merge "
        "routine. A fresh repeat-over-base merge is equivalent to selecting the repeat file "
        "where present and falling back to the base file for all other units. Both views "
        "were tested without copying or changing input files. The early YOLO `timing` "
        "folder is outside the Amendment 7 selection used by the original script.",
        "",
        "## Original table (2026-11-25)",
        "",
        *HEADER, *expected,
    ]
    variants = []
    for prefer_repeat, folder_mode in ((False, "Folders as stored (c7_latency.py / stored merged view)"),
                                       (True, "Repeat replaces base (fresh merged view)")):
        for seed in (20261124, 20261125, 20261117):
            results = default if seed == SEED and not prefer_repeat else evaluate(seed, prefer_repeat)
            rows = table_rows(results)
            matching = [result["study"] for result, row, ref in zip(results, rows, expected, strict=True)
                        if row == ref]
            variants.append(dict(folders=folder_mode, seed=seed, matching_studies=matching,
                                 results=results))
            notes.extend(["", f"## {folder_mode}, seed {seed}", "",
                          f"Exact rows at printed precision — {', '.join(matching) or 'none'}.",
                          "", *HEADER, *rows])
    matched = table_rows(default) == expected
    conclusion = ("Exact match — folders as stored and seed 20261125."
                  if matched else "STOP — the default does not match the original table.")
    notes[2:2] = [conclusion, ""]
    report = OUT / "c7_latency_cpuside_repro"
    payload = dict(matched=matched, seed=SEED, resamples=2000, results=default, variants=variants)
    md_path, json_path = report.with_suffix(".md"), report.with_suffix(".json")
    if md_path.exists() or json_path.exists():
        raise FileExistsError("Reproduction report already exists")
    with md_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(notes) + "\n")
    with json_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, indent=2) + "\n")
    if not matched:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-repro", action="store_true", help="create the Markdown and JSON audit")
    args = parser.parse_args()
    results = evaluate()
    if args.write_repro:
        write_repro(results)
    else:
        print("\n".join([*HEADER, *table_rows(results)]))


if __name__ == "__main__":
    main()
