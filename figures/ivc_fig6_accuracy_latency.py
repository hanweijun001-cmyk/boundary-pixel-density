"""Plot CPU-side cost and AP_small for defect-trained detectors in three studies."""
from functools import lru_cache
from itertools import product
from math import isclose, isfinite
from random import Random
from statistics import mean
import sys

import figlib_ivc as fi
from ivc_fig3_descriptors import ADAMW, RESULTS, STUDIES, read_ap, read_json, run, save_checked, setup_figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator, StrMethodFormatter

sys.path.insert(0, str(fi.fl.ROOT / "code"))
from c7_latency_cpuside import DEFECT, TIMES, cpu_ms, timing_path


NAME = "fig6_accuracy_latency"
SEEDS = ("s401", "s502", "s603")
ACCURACY = {
    "yolo": ("test-dev", ("T1s42", "T1s43"), SEEDS),
    "rtdetr": (ADAMW[0], (ADAMW[1],), ("s401",)),
    "sds": ("sds_test", ("T1s42",), ("s401",)),
}
LABELS = fi.HANDLING_NAME


@lru_cache(maxsize=None)
def timing_rows(path):
    return read_json(path)


@lru_cache(maxsize=None)
def timing(study, path):
    records = timing_rows(path)
    values = [cpu_ms(study, row) for row in records]
    if not values or not all(map(isfinite, values)):
        raise ValueError(f"Invalid timing records in {path}")
    return len(values), mean(values)


read_ap = lru_cache(maxsize=None)(read_ap)


def read_study(study):
    policy_path = RESULTS / "camera_policy" / f"skip_{study}.json"
    policy = read_json(policy_path)
    skip = {row["condition"] for row in policy["entries"]
            if row["seed"] == int(SEEDS[0][1:]) and row["handling"] == "H0"}
    folder, models, seeds = ACCURACY[study]
    points, audit = {}, []
    used_timing, used_summaries = {}, set()
    for handling in LABELS:
        choices = {condition: ("H0" if condition in skip else "H4") if handling == "P8" else handling
                   for condition in DEFECT}
        paths = {condition: timing_path(study, condition, arm) for condition, arm in choices.items()}
        points_x, points_y, n_records, n_summaries = [], [], 0, 0
        for condition, arm in choices.items():
            path = paths[condition]
            count, cpu = timing(study, path)
            used_timing[path] = count
            points_x.append(cpu)
            n_records += count
            summaries = []
            for model, seed in product(models, seeds):
                source, ap = read_ap(folder, model, condition, seed, arm)
                used_summaries.add(source)
                summaries.append((source, ap))
            ap = mean(value for _, value in summaries)
            points_y.append(ap)
            n_summaries += len(summaries)
            audit.append((study, handling, condition, arm, path, count, cpu, summaries, ap))
        points[handling] = (mean(points_x), mean(points_y), n_records, n_summaries)
    totals = (sum(used_timing.values()), len(used_timing), len(used_summaries))
    return points, audit, totals


def marker_style(handling):
    color = fi.HANDLING_COLOR[handling]
    return dict(marker=fi.HANDLING_MARKER[handling], color=color, linestyle="none",
                markeredgecolor=color if handling == "H0" else "white",
                markersize=7 if handling == "P8" else 4.5)


def draw_panel(ax, study, points, percent):
    visible = {arm: point for arm, point in points.items() if arm != "H0"}
    for handling, (x, y, _, _) in visible.items():
        ax.plot(x, y, **marker_style(handling), zorder=3)
    h0_x, h0_y = points["H0"][:2]
    ax.update_datalim([(h0_x, min(p[1] for p in visible.values()))])
    xcoords = ax.get_xaxis_transform()
    ax.annotate("", (h0_x, 0.02), xytext=(h0_x, 0.15), xycoords=xcoords,
                arrowprops=dict(arrowstyle="-|>", color=fi.HANDLING_COLOR["H0"],
                                lw=0.9, mutation_scale=8), zorder=4)
    ax.annotate(f"H0 {h0_y:.2f}", (h0_x, 0.075), xycoords=xcoords, xytext=(4, 0),
                textcoords="offset points", ha="left", va="center",
                color=fi.INK["secondary"], fontsize=8)
    h4, p8 = points["H4"][:2], points["P8"][:2]
    ax.annotate("", p8, xytext=h4,
                arrowprops=dict(arrowstyle="->", color=fi.INK["muted"], lw=0.8,
                                connectionstyle="arc3,rad=0.20", shrinkA=3, shrinkB=4, mutation_scale=7), zorder=2)
    middle = tuple(mean(pair) for pair in zip(h4, p8, strict=True))
    ax.annotate(f"{percent:.0f}%".replace("-", "−"), middle, xytext=(12, 0),
                            textcoords="offset points", ha="left", va="center",
                            color=fi.INK["secondary"])
    titles = {"yolo": "YOLOv8s\nVisDrone", "rtdetr": "RT-DETR-l\nVisDrone",
              "sds": "YOLOv8s\nSeaDronesSee"}
    ax.set_title(titles[study], y=1.09, pad=0)
    low, high = min(p[1] for p in visible.values()), max(p[1] for p in visible.values())
    ax.set_ylim(low - 0.32 * (high - low), high + 0.20 * (high - low))
    ax.margins(x=0.10)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_locator(MultipleLocator(0.02 if study == "sds" else 0.01))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))


def spot_checks(audit):
    rng = Random(20261205)
    lines = []
    for study, handling, condition, arm, path, count, cpu, summaries, ap in rng.sample(audit, 2):
        rows = timing_rows(path)
        record = rng.choice(rows)
        key = TIMES[study]
        source, score = rng.choice(summaries)
        lines.extend([
            f"{study} {handling}, {condition}, source handling {arm}",
            f"  {path.relative_to(RESULTS)}, {record['file_name']}, group={record['group']!r}",
            f"  latency_ms={record['latency_ms']!r}; {key}={record[key]!r}; "
            f"CPU-side ms={cpu_ms(study, record):.12g}; condition mean={cpu:.12g} (n={count})",
            f"  {source.relative_to(RESULTS)}, AP_small={score!r}; "
            f"condition mean={ap:.12g} (n={len(summaries)})",
        ])
    return lines


def main():
    repro = read_json(RESULTS / "c7_latency" / "c7_latency_cpuside_repro.json")
    if not repro["matched"]:
        raise ValueError("Part A must reproduce the archived table before plotting")
    reference = {row["study"]: row for row in repro["results"]}
    fig = setup_figure(64)
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.134, right=0.98, bottom=0.30, top=0.745, wspace=0.43)
    fig.supxlabel("CPU-side latency per image (ms)", x=0.55, y=0.155, fontsize=9)
    fig.supylabel(r"Mean AP$_\mathrm{small}$ (points), 14 conditions",
                  x=0.019, y=0.52, fontsize=9)
    checks = [
        "Figure 6 — CPU-side latency and accuracy by handling for T1",
        "x averages the per-image CPU-side means across 14 defects. Accuracy averages the "
        "run summaries within each defect, then weights the 14 defects equally.",
        "P8 reuses H0/H4 files according to the camera policy. Per-panel totals count "
        "unique inputs. The arrows show the Part A change in CPU-side time, rounded to whole %.",
    ]
    audit = []
    for i, (study, ax) in enumerate(zip(STUDIES, axes, strict=True)):
        points, samples, (records, n_timing, n_summaries) = read_study(study)
        ref = reference[study]
        for arm, field in (("P8", "p8_mean_ms"), ("H4", "h4_mean_ms")):
            if not isclose(points[arm][0], ref[field], abs_tol=1e-10):
                raise ValueError(f"{study} {arm} x coordinate disagrees with Part A")
        audit.extend(samples)
        letter = chr(ord("a") + i)
        fi.panel_letter(ax, letter, dx=-0.035, dy=1.17)
        draw_panel(ax, study, points, 100 * ref["rel_change"])
        checks.extend(["", f"({letter}) {study}, {len(points)} points, {records} distinct timing "
                       f"records in {n_timing} files, {n_summaries} distinct summary files"])
        for handling, (x, y, count, runs) in points.items():
            checks.append(f"  {handling}: ({x:.9f} ms, {y:.9f} points), "
                          f"{count} timing records, {runs} summary files")
        checks.append(f"  CHECK PASS. Archived CPU timing reproduced. "
                      f"P8 change {100 * ref['rel_change']:+.3f}%; "
                      f"P8 minus H4 accuracy {points['P8'][1] - points['H4'][1]:+.6f} points.")

    plotted = [handling for handling in LABELS if handling != "H0"]
    fig.legend([Line2D([], [], **marker_style(handling)) for handling in plotted],
               [LABELS[handling] for handling in plotted],
               loc="lower center", bbox_to_anchor=(0.55, 0.068), ncols=4, frameon=False,
               columnspacing=1.15, handletextpad=0.35)
    fig.text(0.5, 0.027, "RT-DETR-l accuracy: AdamW pair; latency: SGD pair (weight-independent)",
             ha="center", fontsize=8, color=fi.INK["secondary"])
    save_checked(fig, NAME, __file__, checks, spot_checks(audit),
                 notes=["RT-DETR-l accuracy uses AdamW T1a s401; latency uses RT-DETR-l (SGD pair)."])


if __name__ == "__main__":
    run(NAME, main)
