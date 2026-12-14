"""Draw the two STILL crops of the one identical pair above the conservative threshold (figures/still-registered-pair.pdf).

Run from the paper folder: python3 draw_still_crops.py
This is draw_example.py of the tracked comparison package
(notes/figures/2026-11-20-still-verifier/trained-still-comparison.zip), changed only to read the
package directly, to save a PDF and to drop the layout codes from the figure. The selection rule is unchanged.
"""

import csv
import io
import json
import zipfile

import matplotlib.pyplot as plt
from PIL import Image

from figure_style import EVIDENCE, ROOT, TEXT_WIDTH, save

PACKAGE = ROOT.parent / "notes/figures/2026-11-20-still-verifier/trained-still-comparison.zip"


def main():
    with zipfile.ZipFile(PACKAGE) as package:
        def data(name):
            return json.loads(package.read(name))

        aliases = data("aliases-main.json")
        probabilities = data("probabilities-main-place.json")["rows"]
        strict_cut = data("thresholds.json")["place_conservative"]["threshold"]
        candidates = []
        with (EVIDENCE / "pairs.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["exact"] != "1":
                    continue
                uid = aliases[row["present_id"]]
                assert uid == aliases[row["removed_id"]]
                score = probabilities.get(uid)
                if score is not None and round(score["p"][1], 5) >= strict_cut:
                    candidates.append((row, uid, score["p"][1]))
        (pair, uid, score), = candidates
        crops = []
        for suffix in ("object", "place"):
            with Image.open(io.BytesIO(package.read(f"{uid}-{suffix}.jpg"))) as image:
                crops.append(image.convert("RGB"))
    print(pair["engine"], pair["environment"], pair["arrangement"], pair["level"], pair["stop"], f"{score:.5f}")
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.1))
    fig.subplots_adjust(left=.02, right=.98, top=.86, bottom=.14, wspace=.07)
    for ax, crop, title in zip(axes, crops, ("Earlier image: the remembered object",
                                             "Revisit: the same crop in both states")):
        ax.imshow(crop, interpolation="none")
        ax.set_anchor("N")
        ax.set_axis_off()
        ax.set_title(title, fontsize=8.5, pad=5)
    fig.text(.5, .04, f"STILL change score {score:.5f} in both states", ha="center", fontsize=8)
    save(fig, "still-registered-pair.pdf")


if __name__ == "__main__":
    main()
