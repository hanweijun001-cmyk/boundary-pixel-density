"""Compare real-map and Bayer-domain effects against registered AP_small intervals."""

import json
import re
from random import Random

import figlib_ivc as fi
from fig4_descriptors import LABELS, read_descriptor_values
from fig5_c7_forest import CI_PATTERN, draw_interval
from fig8_realmaps import interval
from ivc_fig3_descriptors import RESULTS, read_json, run, save_checked, setup_figure
from ivc_fig4_c7_forest import draw_p8, repaired_label
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

NAME = "fig7_realmaps_raw"
REALMAP = {
    "yolo": (RESULTS / "realmap_ci" / "realmap_ci.json", "yolo"),
    "rtdetr": (RESULTS / "realmap_ci_rtdetr_adamw" / "realmap_ci.json", "rtdetr_adamw"),
}
CAMERAS = {
    "real_decam": "DECam",
    "real_hayabusa": "Hayabusa2",
    "real_decamctr": "DECam centre crop",
}
REGRET = "a_regret T1+P8 - T1+H4"
REPAIR = "T0: H4 - H0"
RAW_PATH = RESULTS / "raw_ci" / "raw_ci.json"


def realmap_rows(study, comparisons, cameras):
    path, key = REALMAP[study]
    rows = {}
    for row in read_json(path):
        index = row["comparison"], row["camera"]
        if row["study"] == key and index[0] in comparisons and index[1] in cameras:
            if index in rows:
                raise ValueError(f"Duplicate real-map row in {path}: {index!r}")
            rows[index] = row
    assert rows.keys() == {(comparison, camera) for comparison in comparisons for camera in cameras}, path
    return path, rows


def raw_pooled(study, data, markdown):
    if "R1_pooled_P8_minus_H4" in data:
        raw = data["R1_pooled_P8_minus_H4"][1]
        return interval({"AP_small": raw}), RAW_PATH, raw
    sections = re.split(r"^## (\w+)\s*$", markdown, flags=re.M)
    sections = dict(zip(sections[1::2], sections[2::2], strict=True))
    line, = [line for line in sections[study].splitlines() if line.startswith("R1 pooled ")]
    raw = line.split(": ", 1)[1].split(";", 1)[0]
    return tuple(map(float, CI_PATTERN.fullmatch(raw).groups())), RAW_PATH.with_suffix(".md"), line


def margin(ax):
    fi.zero_line(ax, "v")
    fi.margin_line(ax, "v", label=False)


def main():
    real, audit = {}, []
    for study in REALMAP:
        path, rows = realmap_rows(study, (REGRET, REPAIR), CAMERAS)
        real[study] = rows
        audit.extend(f"{path}: {json.dumps(row, ensure_ascii=False)}" for row in rows.values())

    raw = read_json(RAW_PATH)
    markdown = fi.read_input(RAW_PATH.with_suffix(".md")).read_text(encoding="utf-8")
    descriptors = read_descriptor_values()
    ordered = sorted(descriptors, key=lambda c: float(descriptors[c][0]["boundary_density"]))
    pooled, pooled_paths = {}, {}
    for study in REALMAP:
        pooled[study], pooled_paths[study], original = raw_pooled(study, raw[study], markdown)
        audit.append(f"{pooled_paths[study]}: {study}/pooled: {original!r}")
        audit.extend(f"{RAW_PATH}: {study}/{c}/P8_minus_H4/AP_small: {raw[study][c]['P8_minus_H4'][1]!r}"
                     for c in ordered)
    hayabusa = {study: interval(rows[REPAIR, "real_hayabusa"]) for study, rows in real.items()}
    crop = interval(real["rtdetr"][REGRET, "real_decamctr"])
    assert tuple(round(v, 2) for v in hayabusa["yolo"]) == (7.49, 6.71, 8.79), hayabusa
    assert tuple(round(v, 2) for v in hayabusa["rtdetr"]) == (6.78, 6.05, 8.01), hayabusa
    assert tuple(round(v, 2) for v in crop) == (-0.04, -0.09, 0.01), crop
    assert tuple(round(v, 3) for v in pooled["yolo"]) == (-0.034, -0.048, -0.021), pooled

    choices = {}
    for study, section in zip(REALMAP, re.split(r"^## \w+\s*$", markdown, flags=re.M)[1:], strict=True):
        choices[study] = dict(re.findall(r"^\| ([\w.]+) \| (H[04]) \|", section, flags=re.M))
        assert choices[study].keys() == descriptors.keys(), study
    assert choices["yolo"] == choices["rtdetr"]
    repaired = [c for c in ordered if choices["yolo"][c] == "H4"]
    skipped = [c for c in ordered if choices["yolo"][c] == "H0"]
    raw_values = {study: {c: interval({"AP_small": raw[study][c]["P8_minus_H4"][1]})
                          for c in ordered} for study in REALMAP}
    assert all(raw_values[study][c] == (0, 0, 0) for study in REALMAP for c in repaired)

    fig = setup_figure(108)
    map_a = fig.add_axes((0.228, 0.708, 0.335, 0.212))
    map_b = fig.add_axes((0.644, 0.708, 0.323, 0.212), sharey=map_a)
    raw_ax = fig.add_axes((0.275, 0.144, 0.69, 0.407))
    offsets = {"yolo": -0.18, "rtdetr": 0.18}
    map_handles = []
    for ax, comparison, title, letter in (
        (map_a, REGRET, "Real maps: P8 − always repair", "a"),
        (map_b, REPAIR, "Real maps: T0, H4 − H0", "b"),
    ):
        ax.set_title(title, pad=5)
        fi.panel_letter(ax, letter, dx=-0.075, dy=1.025)
        fi.zero_line(ax, "v")
        if comparison == REGRET:
            fi.margin_line(ax, "v", label=False)
            ax.text(fi.MARGIN, 0.99, f"margin {fi.MARGIN:g}".replace("-", "−"),
                    transform=ax.get_xaxis_transform(), va="top", ha="center",
                    fontsize=8, color=fi.INK["secondary"],
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
        for study, rows in real.items():
            for index, camera in enumerate(CAMERAS):
                y = index + offsets[study]
                row = rows[comparison, camera]
                values = interval(row)
                handle = draw_interval(ax, y, *values, fi.STUDY_COLOR[study],
                                       fi.STUDY_MARKER[study], 4.5)
                if comparison == REGRET:
                    choice = row["a"].split("+")[-1]
                    assert choice in {"H0", "H4"}, row
                    ax.text(0.85, y, choice, transform=ax.get_yaxis_transform(),
                            va="center", fontsize=8, color=fi.INK["secondary"])
            if comparison == REGRET:
                map_handles.append(handle)
        ax.tick_params(axis="y", left=False, labelleft=comparison == REGRET, pad=4)
        ax.spines["left"].set_visible(False)
        ax.margins(x=0.30 if comparison == REGRET else 0.10)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    map_a.set_yticks(range(len(CAMERAS)), list(CAMERAS.values()), fontsize=8)
    map_a.set_ylim(2.57, -0.64)
    fig.legend(map_handles, ["YOLOv8s", "RT-DETR-l (AdamW)"], ncols=2, loc="center",
               bbox_to_anchor=(0.58, 0.624), handletextpad=0.4)

    raw_ax.set_title("Bayer domain: P8 − always repair", pad=5)
    fi.panel_letter(raw_ax, "c", dx=-0.07, dy=1.025)
    margin(raw_ax)
    repair_y, pooled_y = len(skipped) + 0.15, len(skipped) + 1.45
    raw_handles = []
    for study in REALMAP:
        for y, c in enumerate(skipped):
            handle = draw_interval(raw_ax, y + offsets[study], *raw_values[study][c],
                                   fi.STUDY_COLOR[study], fi.STUDY_MARKER[study], 4.5)
        raw_handles.append(handle)
        draw_interval(raw_ax, pooled_y + offsets[study], *pooled[study],
                      fi.STUDY_COLOR[study], fi.STUDY_MARKER[study], 6)
    draw_p8(raw_ax, repair_y, raw_values["yolo"][repaired[0]], repaired=True)
    raw_ax.axhline(len(skipped) - 0.45, color=fi.INK["grid"], linewidth=0.4, zorder=0)
    raw_ax.set_yticks([*range(len(skipped)), repair_y, pooled_y],
                      [*(LABELS[c] for c in skipped), repaired_label(len(repaired)), "Pooled"],
                      fontsize=8)
    raw_ax.get_yticklabels()[-1].set_fontweight("bold")
    raw_ax.set_ylim(pooled_y + 0.62, -0.57)
    raw_ax.margins(x=0.10)
    raw_ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    raw_ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    raw_ax.set_xlabel(r"AP$_\mathrm{small}$ difference (points)")
    fig.legend(raw_handles, ["YOLOv8s", "RT-DETR-l (SGD pair)"], ncols=2, loc="center",
               bbox_to_anchor=(0.62, 0.020), handletextpad=0.4)
    checks = ["CHECK PASS. Hayabusa2 T0 H4 − H0:", *(f"  {s}: {v!r}" for s, v in hayabusa.items()),
              f"CHECK PASS. AdamW DECam centre crop regret: {crop!r}",
              f"CHECK PASS. YOLO RAW pooled: {pooled['yolo']!r}",
              f"RAW: {len(skipped)} skip rows, {len(repaired)} repair conditions collapsed to one, plus pooled.",
              *(f"RAW pooled {s}: {v!r}, source: {pooled_paths[s]}" for s, v in pooled.items())]
    save_checked(fig, NAME, __file__, checks, Random(20261205).sample(audit, 2),
                 notes=["Real-map RT-DETR-l uses AdamW. Bayer-domain RT-DETR-l uses the SGD pair."])


if __name__ == "__main__":
    run(NAME, main)