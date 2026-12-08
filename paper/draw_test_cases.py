"""Draw the four test cases of the audit (figures/test-cases.pdf).

Run from the paper folder: python3 draw_test_cases.py /path/to/delivered-rgb.zip
Ported from progress/presentations/2026-11-30/draw_test_cases_figure.py (the same four cells and crops).
Each column is one test case. The top row keeps the target and the bottom row removes it.
Every image is an archived main-panel revisit. No image is retouched. The yellow outline is the
remembered box, drawn as a vector rectangle. Query ids, boxes and visible fractions are checked
against evidence/queries.csv.
"""

import argparse
import csv
import hashlib
import io
import json
import zipfile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from figure_style import EVIDENCE, HIGHLIGHT, INK, RULE, TEXT_WIDTH, save

# label, engine, layout, stop, camera level, kept state, removed state, kept visible fraction, crop
COLUMNS = [
    ("Clear view", "isaac", "PAM10", "P5", "D0", "clear_present", "clear_removed", 1.00, (545, 75, 945, 342)),
    ("Partly visible", "mujoco", "PAM03", "P2", "D0", "placed_present", "placed_removed", 0.69,
     (430, 430, 610, 550)),
    ("Fully hidden", "mujoco", "PAM03", "P3", "D0", "placed_present", "placed_removed", 0.00,
     (430, 430, 610, 550)),
    ("Camera 6 cm and 3° off", "isaac", "PAM10", "P5", "D6", "clear_present", "clear_removed", None,
     (545, 75, 945, 342)),
]


def load_queries():
    with (EVIDENCE / "queries.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    index = {}
    for r in rows:
        key = (r["engine"], r["arrangement"], r["stop"], r["level"], r["state"])
        if key in index:
            raise ValueError(f"Duplicate design cell {key}")
        index[key] = r
    return index


def main(archive):
    index = load_queries()
    fig, axes = plt.subplots(2, 4, figsize=(TEXT_WIDTH, 2.05))
    fig.subplots_adjust(left=0.105, right=0.998, top=0.90, bottom=0.01, wspace=0.04, hspace=0.05)
    with zipfile.ZipFile(archive) as z:
        def image(digest):
            raw = z.read(f"rgb/{digest}.png")
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Digest mismatch")
            with Image.open(io.BytesIO(raw)) as source:
                return np.asarray(source.convert("RGB"))

        for col, (label, engine, layout, stop, level, kept, gone, fraction, crop) in enumerate(COLUMNS):
            rk = index[engine, layout, stop, level, kept]
            rr = index[engine, layout, stop, level, gone]
            assert rk["reference_file_sha256"] == rr["reference_file_sha256"], label
            assert rk["box"] == rr["box"], label
            assert (rk["truth"], rr["truth"]) == ("PRESENT", "REMOVED"), label
            assert int(rr["visible_pixels"]) == 0, label
            share = int(rk["visible_pixels"]) / int(rk["isolated_pixels"])
            if fraction is not None:
                assert round(share, 2) == fraction, (label, share)
            box = json.loads(rk["box"])
            x0, y0, x1, y1 = crop
            assert x0 <= box[0] and box[2] <= x1 and y0 <= box[1] and box[3] <= y1, label
            tiles = []
            for row, record in enumerate((rk, rr)):
                tile = image(record["query_file_sha256"])[y0:y1, x0:x1]
                tiles.append(tile)
                ax = axes[row, col]
                ax.imshow(tile, interpolation="none", extent=(x0, x1, y1, y0))
                ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False,
                                       edgecolor=INK, lw=1.9))
                ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False,
                                       edgecolor=HIGHLIGHT, lw=1.0))
                ax.set_xlim(x0, x1)
                ax.set_ylim(y1, y0)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color(RULE)
                    spine.set_linewidth(0.5)
                print(f"{label}: {'kept' if row == 0 else 'removed'} id {record['id']} visible "
                      f"{record['visible_pixels']}/{record['isolated_pixels']}")
            title = label if fraction is None or label != "Partly visible" else f"{label} ({share:.0%})"
            axes[0, col].set_title(title, fontsize=8, pad=3)
            same = bool(np.array_equal(tiles[0], tiles[1]))
            print(f"{label}: kept and removed crops identical = {same}")
    for row, text in enumerate(("Object\nkept", "Object\nremoved")):
        axes[row, 0].set_ylabel(text, fontsize=8, rotation=0, ha="right", va="center", labelpad=4)
    save(fig, "test-cases.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image_archive")
    main(parser.parse_args().image_archive)
