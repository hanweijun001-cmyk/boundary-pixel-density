"""Rebuild the post hoc miss-rate panels from the archived object counts."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "code/results_multi/n5_error/miss_rates.csv"
CONDITIONS = {"dots_1", "col1_1", "clu3_1", "clu9_1", "mixed_1"}
SIZE_BINS = ("S1", "S2", "S3", "S4")
DISTANCE_GROUPS = (("D0",), ("D1", "D2"), ("D3",))


def read_counts():
    counts = defaultdict(lambda: [0, 0])
    with SOURCE.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] != "T0s42":
                continue
            condition, handling = row["condition"], row["handling"]
            if condition not in CONDITIONS and condition != "clean":
                continue
            run = "Clean" if condition == "clean" else handling
            key = run, row["size_bin"], row["distance_bin"]
            for index, column in enumerate(("n_gt", "n_found")):
                counts[key][index] += int(row[column])
    return counts


def miss_rate(counts, run, size, bins):
    n_gt, n_found = map(sum, zip(*(counts[run, size, bin_] for bin_ in bins)))
    return 100 * (n_gt - n_found) / n_gt


def panel_data():
    counts = read_counts()
    sizes = {run: [miss_rate(counts, run, size, ("all",)) for size in SIZE_BINS]
             for run in ("Clean", "H0", "H4")}
    distances = {run: [miss_rate(counts, run, "S2", bins) for bins in DISTANCE_GROUPS]
                 for run in ("H0", "H4")}
    quoted = (sizes["Clean"][1], sizes["H0"][1], sizes["H4"][1], sizes["Clean"][0],
              sizes["H0"][0], distances["H0"][0], distances["H0"][2])
    rounded = tuple(round(value, 1) for value in quoted)
    expected = (40.1, 52.8, 40.1, 73.2, 78.2, 58.5, 42.0)
    if rounded != expected:
        raise ValueError(f"Manuscript miss rates differ from source counts: {rounded} vs {expected}")
    return sizes, distances, rounded


def draw(sizes, distances):
    import matplotlib as mpl

    mpl.use("Agg")
    # Font discovery can read system fonts. Point its optional disk cache at
    # this regular file so Matplotlib cannot create a font cache in the workspace.
    with patch.object(mpl, "get_cachedir", return_value=str(Path(__file__))):
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

    font_manager.findfont("Arial", fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "legend.frameon": False,
    })

    fig, axes = plt.subplots(
        1, 2, figsize=(137 / 25.4, 57 / 25.4), gridspec_kw={"width_ratios": [1.37, 1]}
    )
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.285, top=0.77, wspace=0.29)
    colors = {"Clean": "#b8bec6", "H0": "#b94f36", "H4": "#2c6e9c"}
    panels = (
        (axes[0], sizes, ("<16²", "16²–32²", "32²–96²", "≥96²"),
         "Object area (px²)", "a   By object size"),
        (axes[1], distances, ("Overlap", "Near", "Far"),
         "Distance to nearest defect", "b   16²–32² px² objects"),
    )
    handles = {}
    for ax, series, labels, xlabel, title in panels:
        width = 0.23 if len(series) == 3 else 0.30
        for index, (run, values) in enumerate(series.items()):
            offset = width * (index - (len(series) - 1) / 2)
            bars = ax.bar([i + offset for i in range(len(labels))], values, width=width,
                          color=colors[run], edgecolor="#303030", linewidth=0.4, zorder=3)
            handles[run] = bars[0]
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylim(0, 85)
        ax.set_yticks(range(0, 81, 20))
        ax.tick_params(length=2.5, width=0.6, pad=2)
        ax.grid(axis="y", color="#dce0e3", linewidth=0.5)
        ax.set_xlabel(xlabel, labelpad=4)
        ax.set_title(title, loc="left", fontsize=8, fontweight="bold", pad=4)
    axes[0].set_ylabel("Miss rate (%)", labelpad=4)
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.989), borderaxespad=0.2)
    fig.savefig(HERE / "figS3.pdf")
    fig.savefig(HERE / "figS3.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true",
                        help="Check the manuscript values without importing Matplotlib.")
    args = parser.parse_args()
    sizes, distances, quoted = panel_data()
    if args.verify_only:
        print("Verified manuscript miss rates:", ", ".join(f"{rate:.1f}%" for rate in quoted))
    else:
        draw(sizes, distances)


if __name__ == "__main__":
    main()
