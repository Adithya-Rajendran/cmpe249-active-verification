"""Print the median seconds per query of the three original verifiers from evidence/queries.csv.

Run from the paper folder: python3 latency.py > evidence/latency.txt
The seconds columns were recorded on the GB10 workstation during scoring.
"Qwen ran" means that the VGGT gate accepted the query (registered_gate == accepted),
so the zero-shot reader returned a reply (registered_raw is not empty).
"""

import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COLUMNS = ("homography_seconds", "dense_seconds", "registered_seconds")


def main():
    with (ROOT / "evidence" / "queries.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ran = [r for r in rows if r["registered_gate"] == "accepted"]
    if any(not r["registered_raw"] for r in ran) or any(r["registered_raw"] for r in rows if r not in ran):
        raise SystemExit("registered_gate and registered_raw disagree")
    print("Median seconds per query, evidence/queries.csv")
    for label, subset in (("all queries", rows), ("queries where Qwen ran", ran)):
        cells = []
        for column in COLUMNS:
            values = [float(r[column]) for r in subset]
            cells.append(f"{column}={statistics.median(values):.3f}")
        print(f"{label} (n={len(subset)}): " + " ".join(cells))


if __name__ == "__main__":
    main()
