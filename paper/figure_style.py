"""Shared style for the vector figures of the paper.

Each figure is drawn at the width it fills in the PDF (the CoRL text width is 5.5 inches),
so one point in Matplotlib is one point on the page. Text stays text (TrueType, fonttype 42).
save() writes no creation date, so a rebuild with the same inputs gives the same bytes.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
EVIDENCE = ROOT / "evidence"
TEXT_WIDTH = 5.5  # inches

INK = "#172b35"
MUTED = "#5b6b70"
RULE = "#b8c4c6"
CORRECT = "#087969"
WRONG = "#a94125"
UNKNOWN = "#c9d1d3"
HIGHLIGHT = "#ffdf5a"

# The settled system names of the paper.
NAMES = {
    "homography": "Homography baseline",
    "dense": "Dense geometry (VGGT)",
    "qwen": "Zero-shot Qwen",
    "still": "Fine-tuned Qwen (STILL)",
    "pair": "VGGT gate + STILL",
}

plt.rcParams.update({
    "font.family": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def save(fig, name):
    """Save one figure as PDF without a creation date and close it."""
    path = FIGURES / name
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)
    print(path)
    return path
