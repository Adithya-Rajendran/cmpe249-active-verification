"""Draw removals found against false deletions on the main panel (figures/tradeoff.pdf).

Run from the paper folder: python3 draw_tradeoff.py
Values come from evidence/still-comparison-counts.csv (subset full, both simulators).
Filled markers are the four verifiers. Hollow markers are STILL at the two other operating points.
"""

import csv

import matplotlib.pyplot as plt

from figure_style import EVIDENCE, INK, MUTED, NAMES, RULE, TEXT_WIDTH, WRONG, CORRECT, save

POINTS = [  # method, label, filled, label offset in points, horizontal alignment
    ("homography", NAMES["homography"], True, (3, -27), "left"),
    ("dense", NAMES["dense"], True, (8, -7), "left"),
    ("registered_qwen", NAMES["qwen"], True, (12, -6), "left"),
    ("still_place", NAMES["still"], True, (4, 12), "left"),
    ("still_place_conservative", "STILL, conservative threshold", False, (7, 0), "left"),
    ("still_fused", "STILL, scene plus crop", False, (-7, 0), "right"),
]


def main():
    with (EVIDENCE / "still-comparison-counts.csv").open(newline="", encoding="utf-8") as stream:
        rows = {r["method"]: r for r in csv.DictReader(stream) if (r["subset"], r["engine"]) == ("full", "both")}
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.4))
    fig.subplots_adjust(left=0.10, right=0.985, top=0.97, bottom=0.17)
    for method, label, filled, offset, ha in POINTS:
        r = rows[method]
        assert (r["removed"], r["retained"]) == ("640", "640"), method
        x, y = int(r["false_deletions"]), int(r["detected_removals"])
        color = (CORRECT if x <= 3 else WRONG) if filled else MUTED
        ax.scatter([x], [y], s=34 if filled else 26, marker="o",
                   facecolor=color if filled else "white", edgecolor=color, linewidth=1.1, zorder=5)
        ax.annotate(f"{label}\n{y} found, {x} false", (x, y), xytext=offset, textcoords="offset points",
                    ha=ha, va="center", fontsize=7.5,
                    color=INK if filled else MUTED, fontweight="bold" if filled else "normal", linespacing=1.1,
                    bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"), zorder=4,
                    # a leader line ties the homography label to the lower of the two close markers
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=0, shrinkB=3.5, relpos=(0.0, 1.0))
                    if method == "homography" else None)
    ax.set_xlim(-6, 175)
    ax.set_ylim(170, 640)
    ax.set_xlabel("False deletions, of 640 kept objects")
    ax.set_ylabel("Removals found, of 640")
    ax.set_yticks([200, 300, 400, 500, 600])
    ax.grid(color=RULE, lw=0.4, alpha=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(fig, "tradeoff.pdf")


if __name__ == "__main__":
    main()
