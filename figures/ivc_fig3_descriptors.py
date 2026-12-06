"""Compare defect-map descriptors against the AP_small cost of skipping repair."""

import gzip
import json
import re
from itertools import groupby
from math import isfinite
from random import Random
from statistics import correlation

import figlib_ivc as fi
from fig4_descriptors import VALUES_FILE, read_descriptor_values
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator, StrMethodFormatter
from PIL import Image

RESULTS = fi.fl.RESULTS
STUDIES = ("yolo", "rtdetr", "sds")
ADAMW = ("rtdetr_adamw_test-dev", "T1a")
DESCRIPTORS = {
    "boundary_density": "Boundary-pixel density",
    "coverage": "Coverage",
    "diffuseness": "Diffuseness",
}
NAME = "fig3_descriptors"


def read_json(path):
    path = fi.read_input(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def read_ap(folder, model, condition, seed, handling):
    path = RESULTS / folder / model / condition / seed / handling / "summary.json"
    if not path.is_file():
        path = path.with_suffix(".json.gz")
    record = read_json(path)
    expected = (condition, handling, int(seed[1:]))
    actual = (record["condition"], record["handling"], record["seed"])
    if actual != expected or not isfinite(record["AP_small"]):
        raise ValueError(f"Invalid AP_small summary in {path}: {actual!r}")
    return path, record["AP_small"]


def setup_figure(height):
    fi.setup()
    fig = fi.plt.figure(figsize=(fi.WIDTH_TEXT, height * fi.MM))
    # Preserve the physical canvas size under fi.save's tight crop.
    x, y = 0.02 / fig.get_figwidth(), 0.02 / fig.get_figheight()
    fig.add_artist(Rectangle((x, y), 1 - 2*x, 1 - 2*y, transform=fig.transFigure,
                             fill=False, edgecolor="none", clip_on=False))
    return fig


def save_checked(fig, name, script, checks, spots, notes=None):
    fig.canvas.draw()
    texts = [artist for artist in fig.findobj(Text) if artist.get_visible() and artist.get_text()]
    min_size = min(artist.get_fontsize() for artist in texts)
    assert min_size >= 8, (name, min_size)
    assert all(artist.get_fontfamily() == ["Arial"] for artist in texts), name
    pdf, png = fi.save(fig, name, script, notes=notes)
    box = re.search(rb"/MediaBox \[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", pdf.read_bytes())
    width, height = (float(value) * 25.4 / 72 for value in box.groups())
    assert 136 <= width <= 138 and height <= 110, (name, width, height)
    fi.plt.close(fig)
    with Image.open(png) as image:
        image.load()
        size = image.size
    provenance = json.loads(pdf.with_suffix(".provenance.json").read_text(encoding="utf-8"))
    inputs = provenance["inputs"]
    assert len(inputs) == len({entry["path"] for entry in inputs})
    assert all(len(entry["sha256"]) == 64 for entry in inputs)
    lines = [name, f"PDF: {width:.2f} × {height:.2f} mm. Minimum Text fontsize: {min_size:g} pt.",
             f"Inputs read: {len(inputs)} distinct files with SHA-256", *checks]
    if spots:
        lines.extend(["Two random source spot checks (seed 20261205)", *spots])
    lines.append(f"PNG size: {size[0]} × {size[1]} px")
    append_check("\n".join(lines))


def append_check(message):
    fi.OUT.mkdir(parents=True, exist_ok=True)
    with (fi.OUT / "check_figs_137mm.txt").open("a", encoding="utf-8") as stream:
        stream.write(message + "\n\n")


def run(name, main):
    try:
        main()
    except Exception as exc:
        append_check(f"{name}\nInputs read: {len(fi.fl._INPUTS)}\nFAILED: {type(exc).__name__}: {exc}")
        raise


def average_ranks(values):
    ranks = {}
    start = 1
    for value, ties in groupby(sorted(values)):
        count = sum(1 for _ in ties)
        ranks[value] = start + (count - 1) / 2
        start += count
    return [ranks[value] for value in values]


def main():
    descriptors = read_descriptor_values()
    loss = {
        "yolo": [float(row["yolo_testdev"]) for row, _ in descriptors.values()],
        "sds": [float(row["sds_test"]) for row, _ in descriptors.values()],
        "rtdetr": [],
    }
    audit = []
    for index, (condition, (row, raw)) in enumerate(descriptors.items()):
        h0_path, h0 = read_ap(*ADAMW, condition, "s401", "H0")
        h4_path, h4 = read_ap(*ADAMW, condition, "s401", "H4")
        loss["rtdetr"].append(h4 - h0)
        audit.append(f"{condition}: {VALUES_FILE}: {raw}\n"
                     f"  {h0_path}: AP_small={h0!r}\n  {h4_path}: AP_small={h4!r}\n"
                     f"  losses: " + ", ".join(f"{s}={loss[s][index]!r}" for s in STUDIES))

    x = {key: [float(row[key]) for row, _ in descriptors.values()] for key in DESCRIPTORS}
    rho = {study: tuple(correlation(average_ranks(values), average_ranks(loss[study]))
                        for values in x.values()) for study in STUDIES}
    assert tuple(round(r, 2) for r in rho["rtdetr"]) == (0.89, 0.60, 0.42), rho
    assert tuple(round(r, 2) for r in rho["yolo"]) == (0.90, 0.72, 0.36), rho

    fig = setup_figure(60)
    axes = fig.subplots(1, 3, sharey=True, width_ratios=(1.14, 0.88, 1))
    fig.subplots_adjust(left=0.117, right=0.985, top=0.89, bottom=0.29, wspace=0.20)
    for index, (ax, (key, title)) in enumerate(zip(axes, DESCRIPTORS.items(), strict=True)):
        fi.panel_letter(ax, "abc"[index], dx=0)
        ax.set_xlabel(title)
        fi.zero_line(ax)
        if index == 0:
            fi.threshold_line(ax, label="")
            ax.annotate(f"threshold {fi.THRESHOLD_DENSITY:g}", (fi.THRESHOLD_DENSITY, 0),
                        xycoords=("data", "axes fraction"), xytext=(-4, 1), ha="right",
                        textcoords="offset points", fontsize=8, color=fi.INK["secondary"])
        if index < 2:
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator((0.0001, 0.001, 0.01) if index == 0 else (0.001, 0.01)))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.margins(x=0.10, y=0.14)
        for study in STUDIES:
            ax.plot(x[key], loss[study], fi.STUDY_MARKER[study], color=fi.STUDY_COLOR[study],
                    linestyle="none", markersize=4.5)
        handles = [ax.lines[-len(STUDIES) + i] for i in range(len(STUDIES))]
        ax.legend(handles, [f"{rho[study][index]:.2f}" for study in STUDIES],
                  title=r"$r_s$", title_fontsize=8, loc="upper right" if index == 2 else "upper left",
                  handlelength=0.7, handletextpad=0.35, borderpad=0.1, labelspacing=0.18)
        ax.tick_params(axis="y", left=index == 0)
        if index:
            ax.spines["left"].set_visible(False)
    bottom, top = axes[0].get_ylim()
    axes[0].set_ylim(bottom, top + 0.15 * (top - bottom))
    axes[0].set_ylabel(r"AP$_\mathrm{small}$ lost by skipping" "\nrepair (points)")
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.legend(axes[0].lines[-len(STUDIES):],
               ["YOLOv8s · VisDrone", "RT-DETR-l (AdamW)", "YOLOv8s · SeaDronesSee"],
               loc="lower center", bbox_to_anchor=(0.54, 0.012), ncols=3,
               columnspacing=0.9, handletextpad=0.3)

    checks = ["CHECK PASS. Spearman ρ (boundary, coverage, diffuseness), 14 conditions per study.",
              *(f"  {study}: " + ", ".join(f"{r:.2f}" for r in rho[study]) for study in STUDIES)]
    save_checked(fig, NAME, __file__, checks, Random(20261205).sample(audit, 2))


if __name__ == "__main__":
    run(NAME, main)