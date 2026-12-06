"""Fig. 1. One calibration map, one decision per camera."""
import figlib_ivc as fi
from ivc_fig3_descriptors import run, save_checked, setup_figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def main():
    width, height = 137, 35
    fig = setup_figure(height)
    inset = 0.02 / fi.MM
    ax = fig.add_axes([inset / width, inset / height,
                       1 - 2 * inset / width, 1 - 2 * inset / height])
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()
    ink = fi.INK["secondary"]
    colors = fi.HANDLING_COLOR

    def box(x, y, w, h, label, edge=ink, fill="white"):
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.8",
            edgecolor=edge, facecolor=fill, linewidth=0.8,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9)

    def line(xs, ys):
        ax.plot(xs, ys, color=ink, linewidth=0.8, zorder=1)

    def arrow(x0, y, x1):
        ax.add_patch(FancyArrowPatch(
            (x0, y), (x1, y), arrowstyle="-|>", mutation_scale=7,
            color=ink, linewidth=0.8, shrinkA=0, shrinkB=0, zorder=1,
        ))

    box(0.6, 12.5, 25.5, 17, "Calibration map\nDark/flat frames\nOnce per camera")
    box(29.5, 10.5, 33.5, 21, "Boundary-pixel density\nDefect pixels removed\nby 3×3 erosion, divided\nby image pixels\nOffline, once")
    box(66.5, 16.5, 20.1, 9, rf"$\rho_b \leq {fi.THRESHOLD_DENSITY:.4f}$ ?", colors["P8"], "#f4f1fd")
    box(94.5, 24, 24.3, 9.5, "Raw frames\n(H0)", colors["H0"])
    box(94.5, 8, 24.3, 14.5, "Repair (H4)\nMean fill; Telea\nif defects are\n≥ 5 px thick", colors["H4"])
    box(123, 16.5, 13.6, 9, "Detector")
    ax.text(107, 1.15, "Defect-aware training: only for incomplete\n"
            "maps or no-repair platforms", ha="center", va="bottom", fontsize=8, color=ink)

    arrow(26.1, 21, 29.5)
    arrow(63, 21, 66.5)
    line([86.6, 89, 89], [21, 21, 28.75])
    line([89, 89], [21, 15.25])
    arrow(89, 28.75, 94.5)
    arrow(89, 15.25, 94.5)
    ax.text(91, 29.6, "Yes", ha="center", va="bottom", color=ink)
    ax.text(91, 14.4, "No", ha="center", va="top", color=ink)
    line([118.8, 121, 121], [28.75, 28.75, 15.25])
    line([118.8, 121], [15.25, 15.25])
    arrow(121, 21, 123)

    save_checked(fig, "fig1_schematic", __file__,
                 ["Procedural schematic. No empirical values or prior data CHECKs."], [], [__doc__])


if __name__ == "__main__":
    run("fig1_schematic", main)
