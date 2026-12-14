"""Draw primary resolution by environment and target from each delivered query."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from figure_style import NAMES, TEXT_WIDTH, save

ROOT = Path(__file__).resolve().parent
SPECS = [
    ("homography", NAMES["homography"], "#354852", "o", -0.10),
    ("dense", NAMES["dense"], "#008378", "s", 0.10),
]


def main():
    with (ROOT / "evidence/queries.csv").open(newline="") as f:
        all_rows = list(csv.DictReader(f))
    rows = [r for r in all_rows if r["level"] == "D6" and r["state"] == "clear_removed"]
    envs = ("shelf", "tabletop")
    objects = ("gelatin_box", "large_marker")
    factors = [(env, obj) for env in envs for obj in objects]
    labels = [
        "Shelf · gelatin box",
        "Shelf · marker",
        "Table · gelatin box",
        "Table · marker",
    ]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(TEXT_WIDTH, 2.3))
    fig.subplots_adjust(left=0.205, right=0.975, top=0.88, bottom=0.30, wspace=0.18)
    for ax, engine, name in zip(axes, ("isaac", "mujoco"), ("Isaac Sim", "MuJoCo")):
        ax.set_title(name, loc="left", fontweight="bold", fontsize=8.5)
        for y, (env, obj) in enumerate(factors):
            group = [
                r
                for r in rows
                if (r["engine"], r["environment"], r["target"]) == (engine, env, obj)
            ]
            if len(group) != 20:
                raise ValueError(
                    f"Expected twenty queries in {engine}, {env}, {obj}; found {len(group)}"
                )
            values = [
                sum(r[method] == "REMOVED" for r in group) for method, *_ in SPECS
            ]
            ax.plot(
                [min(values), max(values)], [y, y], lw=1.2, color="#aab7b8", zorder=1
            )
            for x, (_, _, color, shape, offset) in zip(values, SPECS):
                ax.scatter(
                    x,
                    y + offset,
                    s=28,
                    marker=shape,
                    linewidth=0.9,
                    edgecolor=color,
                    facecolor="white" if shape == "o" else color,
                    zorder=3,
                )
        ax.set_yticks(range(4), labels)
        ax.set_xlim(-0.5, 20.5)
        ax.set_xticks(range(0, 21, 5))
        ax.set_ylim(3.45, -0.48)
        ax.tick_params(axis="both", length=0, labelsize=7.5)
        ax.grid(axis="x", color="#dfe5e6", linewidth=0.65, zorder=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles = [
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker=shape,
            markeredgecolor=color,
            markerfacecolor="white" if shape == "o" else color,
            markersize=5.2,
            label=name,
        )
        for _, name, color, shape, _ in SPECS
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.59, 0.0),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        handletextpad=0.2,
        columnspacing=1.4,
    )
    fig.text(0.59, 0.125, "Clear removals found after the camera moved, of 20 per group", ha="center", fontsize=7.5)
    save(fig, "primary-by-target.pdf")


if __name__ == "__main__":
    main()
