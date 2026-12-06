"""Sweep the rule threshold for YOLOv8s and the AdamW RT-DETR-l pair."""

from collections import Counter
from math import isfinite
from random import Random
from statistics import mean

import figlib_ivc as fi
from fig4_descriptors import read_descriptor_values
from fig7_threshold_sweep import margin_ranges
from ivc_fig3_descriptors import (
    ADAMW, RESULTS, STUDIES, read_ap, read_json, run, save_checked, setup_figure,
)
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

NAME = "fig5_threshold_sweep"
SWEEP_PATH = RESULTS / "threshold_robustness" / "threshold_robustness.json"
SGD = ("rtdetr_test-dev", "T1s42")
SGD_SEEDS = ("s401", "s502", "s603")


def read_losses(model, seeds, conditions):
    changes, audit = {}, {}
    for condition in conditions:
        h0 = [read_ap(*model, condition, seed, "H0") for seed in seeds]
        h4 = [read_ap(*model, condition, seed, "H4") for seed in seeds]
        changes[condition] = mean(value for _, value in h0) - mean(value for _, value in h4)
        audit[condition] = "; ".join(f"{path}: AP_small={value!r}" for path, value in h0 + h4)
    return changes, audit


def sweep_values(rows, changes):
    return [mean(changes[c] if c in row["h0"] else 0 for c in changes) for row in rows]


def main():
    archive = read_json(SWEEP_PATH)
    rows = archive["sweep"]
    # Empty intervals are validated and exported, but have no width to draw.
    intervals = [row for row in rows if row["low"] < row["high"]]
    empty = [row["k"] for row in rows if row["low"] == row["high"]]
    for previous, current in zip(rows, rows[1:]):
        assert previous["high"] == current["low"], current
    for row in rows:
        assert row["low"] <= row["high"] and all(isfinite(row[s]) for s in STUDIES), row
    final = intervals[-1]
    right = final["high"]
    if not isfinite(right):
        right = final["low"] + (final["low"] - intervals[-2]["low"])
    loo = Counter(row["threshold"] for row in archive["loo"])
    assert all(0 <= threshold <= right for threshold in loo), loo
    descriptors = read_descriptor_values()
    assert [row["k"] for row in rows] == list(range(len(descriptors) + 1))
    previous = set()
    for row in rows[1:]:
        chosen = set(row["h0"])
        added, = chosen - previous
        assert previous <= chosen and len(chosen) == row["k"], row
        assert float(descriptors[added][0]["boundary_density"]) == row["low"], row
        previous = chosen
    assert previous == descriptors.keys()
    sgd, _ = read_losses(SGD, SGD_SEEDS, descriptors)
    sgd_values = sweep_values(rows, sgd)
    discrepancy = max(abs(value - row["rtdetr"])
                      for row, value in zip(rows, sgd_values, strict=True))
    assert discrepancy <= 1e-6, f"SGD sweep maximum absolute discrepancy {discrepancy!r}"
    adamw, audit = read_losses(ADAMW, ("s401",), descriptors)
    values = sweep_values(rows, adamw)
    assert tuple(round(v, 3) for v in values[1:]) == (
        0.003, -0.002, -0.008, -0.023, -0.018, -0.026, -0.043, -0.057,
        -0.096, -0.160, -0.233, -0.313, -0.408, -0.438,
    ), values
    intervals = [dict(row, rtdetr=values[row["k"]]) for row in intervals]
    ranges = margin_ranges(intervals)

    fig = setup_figure(55)
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=0.13, right=0.975, bottom=0.25, top=0.665, wspace=0.20)
    edges = [row["low"] for row in intervals] + [right]
    titles = ("YOLOv8s\nVisDrone", "RT-DETR-l (AdamW)\nVisDrone", "YOLOv8s\nSeaDronesSee")
    for index, (ax, study, title) in enumerate(zip(axes, STUDIES, titles, strict=True)):
        ax.set_xlim(-0.025 * right, right)
        ax.set_title(title, y=1.405, pad=0)
        fi.panel_letter(ax, "abc"[index], dx=-0.105 if index == 1 else -0.045, dy=1.52)
        for low, high in ranges:
            ax.axvspan(low, min(high, right), color=fi.INK["grid"], alpha=0.6, lw=0, zorder=0)
        fi.margin_line(ax, "h", label=False)
        if index == 1:
            ax.annotate(f"margin {fi.MARGIN:g}".replace("-", "−"), (0.36, fi.MARGIN),
                        xycoords=("axes fraction", "data"), xytext=(0, -3),
                        textcoords="offset points", va="top", color=fi.INK["secondary"])
        if index == 2 and ranges:
            lower, _ = ranges[0]
            center = (lower + fi.THRESHOLD_DENSITY) / 2
            ax.text(center, 0.11, "All\nwithin\nmargin", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", color=fi.INK["secondary"])
        fi.zero_line(ax)
        fi.threshold_line(ax, label="")
        if index == 0:
            ax.annotate(f"frozen {fi.THRESHOLD_DENSITY:g}", (fi.THRESHOLD_DENSITY, 0),
                        xycoords=("data", "axes fraction"), xytext=(2, 2),
                        textcoords="offset points", color=fi.INK["secondary"])
        y = [row[study] for row in intervals]
        ax.step(edges, [*y, y[-1]], where="post", color=fi.STUDY_COLOR[study], zorder=3)
        ax.plot(edges[:-1], y, fi.STUDY_MARKER[study], color=fi.STUDY_COLOR[study],
                linestyle="none", markersize=4, zorder=4)
        if study != "rtdetr":
            for rank, (threshold, count) in enumerate(sorted(loo.items())):
                ax.plot(threshold, 1.045, transform=ax.get_xaxis_transform(), clip_on=False,
                        marker="v", color=fi.STUDY_COLOR[study], linestyle="none")
                ax.annotate(f"×{count}", (threshold, 1.045), xycoords=ax.get_xaxis_transform(),
                            xytext=(0, 8 if rank == 1 else 3), textcoords="offset points",
                            ha="center", va="bottom", color=fi.INK["secondary"])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=2, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.tick_params(axis="y", left=index == 0)
        if index:
            ax.spines["left"].set_visible(False)
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[0].set_ylabel(r"Pooled AP$_\mathrm{small}$ difference" "\nP8 − always repair (points)", fontsize=9)
    fig.supxlabel("Boundary-pixel density threshold", x=0.56, y=0.064, fontsize=9)
    frozen, = [row for row in intervals if row["low"] <= fi.THRESHOLD_DENSITY < row["high"]]
    checks = [
        f"CHECK PASS. SGD validation max absolute discrepancy: {discrepancy:.12g} over {len(rows)} values.",
        "CHECK PASS. AdamW k=1..14: " + ", ".join(f"{v:+.3f}" for v in values[1:]),
        f"Shaded all-study range(s): " + ", ".join(f"[{low!r}, {high!r})" for low, high in ranges),
        f"Empty intervals (k): {empty}. Final open interval shown to {right:g}.",
        "Frozen threshold: " + ", ".join(f"{study}={frozen[study]!r}" for study in STUDIES),
        f"AdamW LOO thresholds unavailable; no LOO triangles in its panel. Archived LOO: {sorted(loo.items())}.",
    ]
    spots = []
    for row in Random(20261205).sample(rows[1:], 2):
        prior = rows[row["k"] - 1]
        condition, = set(row["h0"]) - set(prior["h0"])
        spots.append(f"{SWEEP_PATH}: {row!r}\n  Newly included {condition}: {audit[condition]}\n"
                     f"  AdamW d_c={adamw[condition]!r}; cumulative mean={values[row['k']]!r}")
    save_checked(fig, NAME, __file__, checks, spots)


if __name__ == "__main__":
    run(NAME, main)