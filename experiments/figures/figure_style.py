"""Shared figure style for PACE analysis figures.

One palette (blue-black, max four colors), three canvas classes, one font
stack. Every figure script imports from here so class-mates stay identical.

Colors
------
INK    #1A2332  text, axes, outlines, negative fills (lightened)
BLUE   #2E5EAA  primary method / primary series (the winner)
SLATE  #7A8BA3  baselines, secondary series, reference layers
ACCENT #6FB1E0  highlights, positive classes, "worth browsing"

Heatmaps use a single-hue blue ramp (same family, not extra colors).
Semantic mapping is fixed across ALL figures: winner=BLUE, baseline=SLATE,
defect/empty=INK-tint, positive=ACCENT.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, BLUE, SLATE, ACCENT = "#1A2332", "#2E5EAA", "#7A8BA3", "#6FB1E0"
INK_TINT = "#E8EAEE"          # very light ink fill (defects / empty)
HEAT_MIN, HEAT_MAX = "#F4F8FC", "#16233A"   # single-hue blue ramp ends
GREY = "#9AA3AF"              # captions only

FONT = ["-apple-system", "PingFang SC", "Microsoft YaHei", "Noto Sans SC", "sans-serif"]
DPI = 300

# canvas classes: single-column, double-column
SINGLE = (7.0, 5.5)
DOUBLE = (11.0, 5.0)


def new_figure(size, title=None):
    """Create a canvas of a given class with the shared look."""
    fig, ax = plt.subplots(figsize=size)
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=INK, labelsize=10, width=1.0)
    if title:
        ax.set_title(title, fontsize=13, color=INK, fontweight="bold", loc="left", pad=12)
    return fig, ax


def apply_fonts():
    plt.rcParams.update({
        "font.family": FONT,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": INK, "figure.facecolor": "white",
        "axes.unicode_minus": False,
    })


def caption(fig, text):
    fig.text(0.01, 0.01, text, fontsize=9, color=GREY, ha="left", va="bottom")


def save(fig, name, out_dir=None):
    """Save PNG (300dpi) + SVG with identical names."""
    from pathlib import Path
    out = Path(out_dir) if out_dir else Path("docs/figures")
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=DPI, bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)
    print(f"saved {out / name}.png/.svg")


def ramp(n=256):
    """Single-hue blue colormap for heat layers."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "pace_blue", [HEAT_MIN, "#9DC3E6", HEAT_MAX], N=n)
