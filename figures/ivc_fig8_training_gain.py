"""Show paired defect-training gains under four repair outcomes."""

import json
from random import Random

import figlib_ivc as fi
from fig5_c7_forest import draw_interval
from fig8_realmaps import interval
from ivc_fig3_descriptors import RESULTS, run, save_checked, setup_figure
from ivc_fig4_c7_forest import read_table
from ivc_fig7_realmaps_raw import REALMAP, realmap_rows
from matplotlib.ticker import MaxNLocator, MultipleLocator, StrMethodFormatter

NAME = "fig8_training_gain"
ROWS = {
    "C4_clean": "Clean images",
    "C3b_dots_1": "Repaired, exact map (dots 1%)",
    "C3b_dots_1_maskerr": "Repaired, 10% unmapped (dots 1%)",
    "real_hayabusa": "Not repaired, Hayabusa2 map",
}
FOLDERS = {"yolo": "cstats_table", "rtdetr": "cstats_rtdetr_adamw"}
COMPARISON = "T1+H0 - T0+H0"


def main():
    *synthetic, camera = ROWS
    data, audit = {}, []
    for study in REALMAP:
        path = RESULTS / FOLDERS[study] / "cstats_table.csv"
        table = read_table(path, synthetic)
        data[study] = {}
        for key in synthetic:
            values, row, raw = table[key]
            assert row["A"].startswith("T1") and row["B"].startswith("T0"), (path, row)
            data[study][key] = values
            audit.append(f"{study}/{key}: {path}: {raw}")
        path, rows = realmap_rows(study, (COMPARISON,), (camera,))
        row = rows[COMPARISON, camera]
        data[study][camera] = interval(row)
        audit.append(f"{path}: {json.dumps(row, ensure_ascii=False)}")

    rounded = {study: [tuple(round(v, 2) for v in values) for values in rows.values()]
               for study, rows in data.items()}
    assert rounded["yolo"] == [(-0.10, -0.38, 0.15), (-0.08, -0.34, 0.15),
                               (0.45, 0.11, 0.94), (5.02, 4.33, 5.98)], rounded
    assert rounded["rtdetr"] == [(0.06, -0.36, 0.48), (0.05, -0.35, 0.47),
                                 (0.79, 0.24, 1.51), (4.86, 3.99, 5.83)], rounded

    fig = setup_figure(60)
    axes = fig.subplots(1, 2, sharey=True, width_ratios=(1.15, 1))
    fig.subplots_adjust(left=0.363, right=0.975, bottom=0.25, top=0.84, wspace=0.20)
    for index, (ax, title) in enumerate(zip(axes, ("Clean or repaired", "Unrepaired"), strict=True)):
        fi.panel_letter(ax, "ab"[index], dx=0, dy=1.045)
        ax.set_title(title, pad=7)
        fi.zero_line(ax, "v")
        ax.tick_params(axis="y", left=index == 0)
        ax.margins(x=0.08)
        ax.xaxis.set_major_locator(MultipleLocator(0.5) if index == 0 else MaxNLocator(nbins=4))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    handles = []
    for (study, rows), offset in zip(data.items(), (-0.14, 0.14), strict=True):
        for y, (key, values) in enumerate(rows.items()):
            ax = axes[int(key == camera)]
            handle = draw_interval(ax, y + offset, *values,
                                   fi.STUDY_COLOR[study], fi.STUDY_MARKER[study], 4.5)
        handles.append(handle)
    axes[0].set_yticks(range(len(ROWS)), list(ROWS.values()))
    axes[0].set_ylim(len(ROWS) - 0.55, -0.45)
    fig.supxlabel(r"T1 − T0 AP$_\mathrm{small}$ difference (points)", x=0.658, y=0.108, fontsize=9)
    fig.legend(handles, ["YOLOv8s", "RT-DETR-l (AdamW)"], loc="lower center",
               bbox_to_anchor=(0.64, 0.018), ncols=2)
    checks = ["CHECK PASS. T1 − T0 in AP_small points, 95% CI:",
              *(f"  {study}/{key}: {values!r}" for study, rows in data.items() for key, values in rows.items())]
    save_checked(fig, NAME, __file__, checks, Random(20261205).sample(audit, 2))


if __name__ == "__main__":
    run(NAME, main)