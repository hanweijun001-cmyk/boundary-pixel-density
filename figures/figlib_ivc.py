"""IVC (Elsevier) figure settings on top of figlib.py (Claude 2026-12-05).

Changes from figlib: output folder figures/out_ivc, Elsevier widths (90 mm single, 190 mm double),
fonts 8-10 pt, PNG 300 dpi, and one fixed colour per handling used in every figure.
Palette checked with the dataviz validator 2026-12-05: CVD and normal-vision separation PASS; H0 is a
deliberate neutral gray (no handling); every handling also has its own marker, so colour is never alone.
"""
import json
import platform
import time
from pathlib import Path

import figlib as fl
from figlib import plt, matplotlib  # noqa: F401  (re-export for scripts)

OUT = fl.ROOT / "figures" / "out_ivc"
MM = 1 / 25.4
# 2026-12-05 evening: the manuscript (elsarticle preprint 12pt) inserts every figure at \linewidth = 137 mm.
# Draw at final size: WIDTH_TEXT = 137 mm. WIDTH_DOUBLE kept as an alias so old scripts get 137 mm too.
WIDTH_TEXT = 137 * MM
WIDTH_DOUBLE = WIDTH_TEXT
WIDTH_SINGLE = 66 * MM

INK = fl.INK
ACCENT = fl.ACCENT
HANDLING_COLOR = {"H0": "#898781", "H1": "#2a78d6", "H3": "#1baf7a", "H4": "#eb6834", "P8": "#6250d6"}
HANDLING_MARKER = dict(fl.HANDLING_MARKER)  # H0 x, H1 o, H3 D, H4 s, P8 *
HANDLING_NAME = {"H0": "H0 no repair", "H1": "H1 mean fill", "H3": "H3 Telea",
                 "H4": "H4 selector", "P8": "P8 rule"}
# Studies: colour + marker (2026-12-05 evening). Palette checked with the dataviz validator: all checks PASS
# (CVD worst dE 14.8, normal-vision 17.2, contrast >= 3:1). Studies and handlings never share a figure's colour key.
STUDY_MARKER = {"yolo": "o", "rtdetr": "s", "sds": "^"}
STUDY_COLOR = {"yolo": "#1d5aa8", "rtdetr": "#008f8f", "sds": "#b5651d"}
STUDY_INK = STUDY_COLOR  # alias used by older scripts
STUDY_NAME = {"yolo": "YOLOv8s · VisDrone", "rtdetr": "RT-DETR-l (AdamW) · VisDrone",
              "rtdetr_sgd": "RT-DETR-l (SGD pair) · VisDrone", "sds": "YOLOv8s · SeaDronesSee"}

THRESHOLD_DENSITY = fl.THRESHOLD_DENSITY
MARGIN = fl.MARGIN
read_input = fl.read_input
zero_line = fl.zero_line
margin_line = fl.margin_line
threshold_line = fl.threshold_line
ygrid = fl.ygrid


def setup():
    fl.setup()
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "savefig.dpi": 300, "lines.markersize": 4.5, "lines.linewidth": 1.0, "axes.linewidth": 0.8,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
    })


def panel_letter(ax, letter, dx=-0.16, dy=1.04):
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold",
            color=INK["primary"], ha="left", va="bottom")


def save(fig, name, script, notes=None):
    """Save vector PDF + 300 dpi PNG + provenance json in figures/out_ivc."""
    OUT.mkdir(parents=True, exist_ok=True)
    pdf, png = OUT / f"{name}.pdf", OUT / f"{name}.png"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    fig.savefig(png, bbox_inches="tight", pad_inches=0.02, dpi=300)
    prov = {
        "figure": name, "script": str(Path(script).resolve()), "script_sha256": fl.sha256(script),
        "inputs": fl._INPUTS, "outputs": {str(pdf): fl.sha256(pdf), str(png): fl.sha256(png)},
        "notes": notes or [],
        "python": platform.python_version(), "matplotlib": matplotlib.__version__,
        "made": time.strftime("%Y-%m-%d %H:%M:%S"),
        "integrity": "drawn by code from result files only; no generative or AI image editing",
    }
    (OUT / f"{name}.provenance.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")
    return pdf, png
