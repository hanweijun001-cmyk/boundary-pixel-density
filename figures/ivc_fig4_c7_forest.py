"""Forest plot of P8 against always repairing across the three main studies."""

import csv
from random import Random

import figlib_ivc as fi
from fig4_descriptors import LABELS, VALUES_FILE, read_descriptor_values
from fig5_c7_forest import CI_PATTERN, draw_interval
from ivc_fig3_descriptors import RESULTS, STUDIES, run, save_checked, setup_figure
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

NAME = "fig4_c7_forest"
FOLDERS = {"yolo": "cstats", "rtdetr": "cstats_rtdetr_adamw", "sds": "cstats_sds"}
POOLED = "pooled"


def read_table(path, names):
    lines = fi.read_input(path).read_text(encoding="utf-8").splitlines()
    reader = csv.DictReader(lines)
    rows = {}
    for row in reader:
        name = row["name"]
        if name in names:
            if name in rows:
                raise ValueError(f"Duplicate row in {path}: {name}")
            raw = lines[reader.line_num - 1]
            match = CI_PATTERN.fullmatch(row["AP_small diff [95% CI]"])
            if match is None:
                raise ValueError(f"Invalid confidence interval in {path}: {raw}")
            rows[name] = (tuple(map(float, match.groups())), row, raw)
    if rows.keys() != set(names):
        raise ValueError(f"Missing rows in {path}: {set(names) - rows.keys()}")
    return rows


def draw_p8(ax, y, interval, repaired=False, pooled=False, study=None):
    if repaired:
        assert interval == (0, 0, 0), interval
        return ax.plot(0, y, marker=fi.HANDLING_MARKER["H4"], linestyle="none",
                       markerfacecolor="none", markeredgecolor="#6f6e69",
                       markersize=4.5, zorder=3)[0]
    color = fi.STUDY_COLOR[study] if study else fi.HANDLING_COLOR["P8"]
    marker = fi.STUDY_MARKER[study] if study and not pooled else fi.HANDLING_MARKER["P8"]
    return draw_interval(ax, y, *interval, color, marker, 8 if pooled else 4.5)


def repaired_label(count):
    return f"{count} conditions where the rule\nrepairs (difference = 0)"


def main():
    descriptors = read_descriptor_values()
    density = {condition: float(row["boundary_density"])
               for condition, (row, _) in descriptors.items()}
    ordered = sorted(density, key=density.__getitem__)
    conditions = [*ordered, POOLED]

    data, audit = {}, []
    for study in STUDIES:
        source = RESULTS / FOLDERS[study] / "c7_table.csv"
        table = read_table(source, [f"C7_{c}" for c in conditions])
        data[study] = {}
        for condition in conditions:
            interval, row, raw = table[f"C7_{condition}"]
            choice = POOLED if condition == POOLED else row["A"].rsplit(" / ", 1)[-1]
            assert choice in {"H0", "H4", POOLED}, (source, raw)
            if choice == "H4":
                assert interval == (0, 0, 0), (source, raw)
            data[study][condition] = interval, choice
            audit.append(f"{study}/{condition}: {source}: {raw}")
    pooled = {study: data[study][POOLED][0] for study in STUDIES}
    assert tuple(round(v, 3) for v in pooled["rtdetr"]) == (-0.026, -0.061, -0.016), pooled
    assert tuple(round(v, 3) for v in pooled["yolo"]) == (-0.039, -0.053, -0.029), pooled
    assert tuple(round(v, 3) for v in pooled["sds"]) == (-0.037, -0.106, 0.032), pooled

    skipped = [c for c in ordered if data[STUDIES[0]][c][1] == "H0"]
    repaired = [c for c in ordered if c not in skipped]
    assert all([c for c in ordered if data[s][c][1] == "H4"] == repaired for s in STUDIES)
    repair_y, pooled_y = len(skipped) + 0.15, len(skipped) + 1.55
    fig = setup_figure(76)
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.278, right=0.978, top=0.83, bottom=0.195, wspace=0.20)
    titles = ("YOLOv8s\nVisDrone", "RT-DETR-l (AdamW)\nVisDrone", "YOLOv8s\nSeaDronesSee")
    for index, (ax, study, title) in enumerate(zip(axes, STUDIES, titles, strict=True)):
        fi.panel_letter(ax, "abc"[index], dx=-0.20 if index == 1 else -0.047, dy=1.112)
        ax.set_title(title, pad=6)
        fi.zero_line(ax, "v")
        fi.margin_line(ax, "v", label=False)
        if index == 0:
            ax.text(fi.MARGIN, 0.99, f"margin {fi.MARGIN:g}".replace("-", "−"),
                    transform=ax.get_xaxis_transform(), ha="center", va="top",
                    color=fi.INK["secondary"], fontsize=8,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
        ax.axhline(len(skipped) - 0.45, color=fi.INK["grid"], linewidth=0.4, zorder=0)
        for y, condition in enumerate(skipped):
            draw_p8(ax, y, data[study][condition][0], study=study)
        draw_p8(ax, repair_y, data[study][repaired[0]][0], repaired=True)
        draw_p8(ax, pooled_y, pooled[study], pooled=True, study=study)
        ax.tick_params(axis="y", left=index == 0)
        ax.margins(x=0.14)
    axes[0].set_yticks([*range(len(skipped)), repair_y, pooled_y],
                      [*(LABELS[c] for c in skipped), repaired_label(len(repaired)),
                       f"Pooled ({len(ordered)} conditions)"], fontsize=8)
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    axes[0].set_ylim(pooled_y + 0.60, -0.85)
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 3, 5, 10]))
    axes[0].xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    fig.supxlabel(r"AP$_\mathrm{small}$ difference, P8 − always repair (points)", x=0.62, y=0.064)
    fig.text(0.62, 0.022, "Bars show 95% confidence intervals", ha="center", fontsize=8)
    checks = [f"CHECK PASS. {len(skipped)} skip rows, {len(repaired)} repair conditions collapsed to one, "
              f"plus the pooled row per study. Density order from {VALUES_FILE}.",
              *(f"  {study}: {point:+.6f} [{low:+.6f}, {high:+.6f}]"
                for study, (point, low, high) in pooled.items())]
    save_checked(fig, NAME, __file__, checks, Random(20261205).sample(audit, 2))


if __name__ == "__main__":
    run(NAME, main)