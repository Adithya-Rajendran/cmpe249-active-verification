"""Count decisions by the retained twin's visibility and draw the false deletions by visibility.

Run from the paper folder: python3 draw_visibility.py
It rewrites evidence/answers-by-visibility.csv (the three original verifiers, unchanged since 23 November),
writes evidence/false-deletions-by-visibility.csv (the four verifiers, kept objects only) and draws
figures/answers-by-visibility.pdf. The STILL decisions come from main-decisions.csv inside the tracked
comparison package notes/figures/2026-11-20-still-verifier/trained-still-comparison.zip.
"""

import csv
import io
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from figure_style import INK, MUTED, NAMES, TEXT_WIDTH, save

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
STILL_PACKAGE = ROOT.parent / "notes/figures/2026-11-20-still-verifier/trained-still-comparison.zip"
CLASSES = (("full", "Fully visible"), ("partial", "Partly visible"), ("hidden", "Fully hidden"))
CLASS_COLORS = {"full": "#d08c2f", "partial": "#8fb3b8", "hidden": "#2f4b57"}
FOUR = (("homography", "homography", NAMES["homography"]), ("dense", "dense", NAMES["dense"]),
        ("registered", "registered_qwen", NAMES["qwen"]), (None, "still_place", NAMES["still"]))
BANDS = ("0%", "(0%, 10%)", "[10%, 50%)", "[50%, 90%)", "[90%, 99.95%)", "≥99.95%")
METHODS = {"homography": "Homography", "dense": "Dense geometry", "registered": "Qwen (diagnostic)"}
STATES = ("PRESENT", "REMOVED")


def band_for(retained):
    visible = int(retained["visible_isolated_overlap_pixels"])
    isolated = int(retained["isolated_pixels"])
    if isolated <= 0 or not 0 <= visible <= isolated:
        raise ValueError(f"Invalid native silhouette for {retained['id']}")
    if visible == 0:
        return BANDS[0]
    for name, limit in zip(BANDS[1:-1], (1000, 5000, 9000, 9995)):
        if visible * 10000 < limit * isolated:
            return name
    return BANDS[-1]


def count_answers():
    with (EVIDENCE / "queries.csv").open(newline="") as src:
        queries = list(csv.DictReader(src))
    by_id = {row["id"]: row for row in queries}
    if len(by_id) != len(queries):
        raise ValueError("Duplicate query identifier")
    counts = defaultdict(Counter)
    layouts = defaultdict(set)
    used = set()
    with (EVIDENCE / "pairs.csv").open(newline="") as src:
        for pair in csv.DictReader(src):
            band = band_for(by_id[pair["present_id"]])
            for field, truth in zip(("present_id", "removed_id"), STATES):
                row = by_id[pair[field]]
                if row["id"] in used or row["truth"] != truth or row["engine"] != pair["engine"]:
                    raise ValueError(f"Inconsistent pair member {row['id']}")
                used.add(row["id"])
                for engine in (pair["engine"], "pooled"):
                    layouts[engine, band].add(row["arrangement"])
                    for method in METHODS:
                        decision = row[method]
                        if decision not in (*STATES, "UNKNOWN"):
                            raise ValueError(f"Unexpected decision {decision}")
                        counts[engine, band, truth, method][decision] += 1
    if used != by_id.keys():
        raise ValueError("Some queries have no matched twin")
    result = []
    for engine in ("isaac", "mujoco", "pooled"):
        for band in BANDS:
            for truth in STATES:
                for method in METHODS:
                    answers = counts[engine, band, truth, method]
                    result.append(dict(engine=engine, visible_percent_band=band, truth=truth,
                                       verifier=method, queries=sum(answers.values()),
                                       layouts=len(layouts[engine, band]), present=answers["PRESENT"],
                                       removed=answers["REMOVED"], unknown=answers["UNKNOWN"]))
    return result


def visibility_class(band):
    """Fully hidden is 0%. Fully visible is the top band (at least 99.95% of the silhouette)."""
    return "hidden" if band == BANDS[0] else "full" if band == BANDS[-1] else "partial"


def false_deletions_by_visibility():
    """False deletions of kept objects by visibility class and blocker state, for the four verifiers."""
    with (EVIDENCE / "queries.csv").open(newline="") as src:
        queries = [r for r in csv.DictReader(src) if r["truth"] == "PRESENT"]
    with zipfile.ZipFile(STILL_PACKAGE) as package:
        with package.open("main-decisions.csv") as raw:
            still = {r["id"]: r for r in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"))}
    counts = Counter()
    kept = Counter()
    for row in queries:
        decisions = still[row["id"]]
        if decisions["truth"] != "PRESENT":
            raise ValueError(f"Truth differs for {row['id']}")
        for column, method, _ in FOUR:
            if column is not None and decisions[method] != row[column]:
                raise ValueError(f"Saved decision differs for {row['id']} {method}")
        cls = visibility_class(band_for(row))
        blocker = "parked" if row["state"] == "clear_present" else "in_place"
        kept[cls, blocker] += 1
        for _, method, _ in FOUR:
            counts[method, cls, blocker] += decisions[method] == "REMOVED"
    result = []
    for _, method, _ in FOUR:
        for cls, _ in CLASSES:
            for blocker in ("parked", "in_place"):
                result.append(dict(verifier=method, visibility=cls, blocker=blocker,
                                   kept_objects=kept[cls, blocker],
                                   false_deletions=counts[method, cls, blocker]))
    return result


def draw(rows):
    total = Counter()
    kept = Counter()
    for r in rows:
        total[r["verifier"], r["visibility"]] += r["false_deletions"]
        if r["verifier"] == "homography":
            kept[r["visibility"]] += r["kept_objects"]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 1.75))
    fig.subplots_adjust(left=0.235, right=0.985, top=0.80, bottom=0.21)
    for y, (_, method, label) in enumerate(FOUR):
        left = 0
        for cls, _ in CLASSES:
            value = total[method, cls]
            if value:
                ax.barh(y, value, left=left, height=0.62, color=CLASS_COLORS[cls], linewidth=0)
                text_color = "white" if cls == "hidden" else INK
                if value >= 3:
                    ax.text(left + value / 2, y, str(value), ha="center", va="center", fontsize=7.5,
                            color=text_color, fontweight="bold")
            left += value
        ax.text(left + 0.8, y, f"total {left}", ha="left", va="center", fontsize=7.5, color=MUTED)
    ax.set_yticks(range(len(FOUR)), [label for _, _, label in FOUR])
    ax.set_ylim(len(FOUR) - 0.5, -0.5)
    ax.set_xlim(0, 62)
    ax.set_xlabel("False deletions of kept objects, of 640")
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[c]) for c, _ in CLASSES]
    labels = [f"{name} ({kept[c]} kept)" for c, name in CLASSES]
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7.5,
               handlelength=1.2, columnspacing=1.2, bbox_to_anchor=(0.61, 1.0))
    save(fig, "answers-by-visibility.pdf")


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    write_csv(EVIDENCE / "answers-by-visibility.csv", count_answers())
    fd_rows = false_deletions_by_visibility()
    write_csv(EVIDENCE / "false-deletions-by-visibility.csv", fd_rows)
    draw(fd_rows)
