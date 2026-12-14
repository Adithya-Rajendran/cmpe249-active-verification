"""Draw the verifier pipeline diagram (figures/pipeline.pdf).

Run from the paper folder: python3 draw_pipeline.py
The top row shows the shared structure. Each lower row names the gate and the reader of one system.
The details come from manuscript.tex (Section 3) and appendix.tex (verifier settings).
"""

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt

from figure_style import CORRECT, INK, MUTED, RULE, TEXT_WIDTH, WRONG, save

HEIGHT = 3.0
SIZE = 8  # no text below 8 pt at printed size; the figure is drawn at the text width
COLUMNS = {"system": (0.0, 1.12), "gate": (1.20, 1.32), "reader": (2.84, 1.52), "answer": (4.46, 1.04)}
THREE = "present, removed\nor unknown"
TWO = "removed or\nno deletion"
ROWS = [
    ("Homography\nbaseline", "Planar warp fitted\nto image edges", "DINOv2 similarity\nand obstruction rule", THREE),
    ("Dense geometry\n(VGGT)", "VGGT pose\nand depth", "The same\nDINOv2 rule", THREE),
    ("Zero-shot Qwen", "The VGGT gate", "Qwen3.5-9B reads\nviews and crops", THREE),
    ("Fine-tuned Qwen\n(STILL)", "Pi3 box\nprojection", "Rounded STILL score\nat least 0.00071", TWO),
    ("VGGT gate\n+ STILL", "The VGGT gate", "STILL on Pi3 crops,\nsame threshold", TWO),
]


def box(ax, x, y, w, h, text, face="white", edge=RULE, weight="normal", size=SIZE, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor=face, edgecolor=edge, linewidth=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight=weight, color=color, linespacing=1.15)


def arrow(ax, start, end, color=INK, text=None, text_xy=None, ha="center"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, color=color,
                                 linewidth=0.9, shrinkA=0, shrinkB=0))
    if text:
        ax.text(*text_xy, text, fontsize=SIZE, color=color, ha=ha, va="center", style="italic")


def main():
    fig = plt.figure(figsize=(TEXT_WIDTH, HEIGHT))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, TEXT_WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.set_axis_off()

    # Shared structure.
    top, h = 2.30, 0.58
    sx, sw = COLUMNS["system"]
    gx, gw = COLUMNS["gate"]
    rx, rw = COLUMNS["reader"]
    ax_, aw = COLUMNS["answer"]
    box(ax, sx, top + 0.30, sw, 0.32, "Earlier image\n+ box", face="#f3f6f6")
    box(ax, sx, top - 0.06, sw, 0.32, "One revisit\nimage", face="#f3f6f6")
    box(ax, gx, top, gw, h, "Registration gate:\nfind the remembered\nplace in the revisit", weight="bold")
    box(ax, rx, top, rw, h, "Reader:\nis the object\nstill there?", weight="bold")
    box(ax, ax_, top, aw, h, "", weight="bold")
    for i, (label, color) in enumerate((("present", CORRECT), ("removed", WRONG), ("unknown", MUTED))):
        ax.text(ax_ + aw / 2, top + h - 0.12 - 0.17 * i, label, fontsize=SIZE, color=color, ha="center",
                va="center", fontweight="bold")
    arrow(ax, (sx + sw + 0.01, top + 0.47), (gx - 0.02, top + 0.37))
    arrow(ax, (sx + sw + 0.01, top + 0.10), (gx - 0.02, top + 0.21))
    arrow(ax, (gx + gw, top + h / 2), (rx - 0.02, top + h / 2), text="pass",
          text_xy=((gx + gw + rx) / 2, top + h / 2 + 0.11))
    arrow(ax, (rx + rw, top + h / 2), (ax_ - 0.02, top + h / 2))
    fail_y = top - 0.24
    arrow(ax, (gx + gw / 2, top - 0.01), (gx + gw / 2, fail_y + 0.06), color=MUTED)
    ax.text(gx + gw / 2 + 0.06, top - 0.11, "fail", fontsize=SIZE, color=MUTED, style="italic", va="center")
    ax.text(gx + gw / 2 - 0.25, fail_y, "Keep the memory. The target state is unresolved.", fontsize=SIZE,
            ha="left", va="top", color=INK)

    # One row per system.
    header_y = 1.76
    ax.plot([0, TEXT_WIDTH], [header_y, header_y], color=RULE, lw=0.6)
    row_h, gap = 0.30, 0.035
    for i, (system, gate, reader, answer) in enumerate(ROWS):
        y = header_y - 0.05 - (i + 1) * row_h - i * gap
        if i == len(ROWS) - 1:
            y -= 0.06
            ax.plot([0, TEXT_WIDTH], [y + row_h + 0.045, y + row_h + 0.045], color=RULE, lw=0.6, ls=(0, (3, 2)))
        ax.text(sx, y + row_h / 2, system, fontsize=SIZE, fontweight="bold", va="center", ha="left",
                linespacing=1.05)
        box(ax, gx, y, gw, row_h, gate, face="#f3f6f6")
        box(ax, rx, y, rw, row_h, reader, face="#f3f6f6")
        arrow(ax, (gx + gw, y + row_h / 2), (rx - 0.02, y + row_h / 2), color=MUTED)
        ax.text(ax_ + aw / 2, y + row_h / 2, answer, fontsize=SIZE, ha="center", va="center", color=INK,
                linespacing=1.05)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    sizes = {round(t.get_fontsize(), 2) for t in ax.texts}
    assert min(sizes) >= 8, sizes
    for t in ax.texts:  # every label stays inside the figure
        bb = t.get_window_extent(renderer)
        assert bb.x0 >= 0 and bb.x1 <= fig.bbox.x1 and bb.y0 >= 0 and bb.y1 <= fig.bbox.y1, t.get_text()
    save(fig, "pipeline.pdf")


if __name__ == "__main__":
    main()
