"""Rebuild the counts of one declared re-test from its exported scores and compare them with the saved files.

Usage, from the repository root:
    python3 paper/rebuild_retest.py corridor-workshop
    python3 paper/rebuild_retest.py level-shelf

The script runs the archived evaluator of the re-test without a change. It reads the exported
Pi3 boxes, STILL place scores, alias maps and manifests under paper/evidence/retests/, the
locked settings and threshold of 20 November under paper/evidence/retests/locked-rule/, and the
tracked decision and pair tables under notes/figures/. It writes into a new temporary folder and
compares each output file byte for byte with the saved file. It needs only the standard library.
"""

import argparse
import filecmp
import importlib.util
import sys
import tempfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent
REPO = PAPER.parent
RETESTS = PAPER / "evidence" / "retests"
RULE = RETESTS / "locked-rule"
TABLES = {
    "corridor-workshop": {
        "corridor": "notes/figures/2026-11-18-corridor-transfer",
        "workshop": "notes/figures/2026-11-18-workshop-clearance",
    },
    "level-shelf": {
        "shelf": "notes/figures/2026-11-18-level-shelf",
    },
}
OUTPUT_FILES = ("counts.csv", "summary.json", "pair-decisions.csv", "identical-pairs.csv")


def load_evaluator(folder):
    spec = importlib.util.spec_from_file_location(f"evaluate_pair_{folder.name}", folder / "evaluate_pair.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("retest", choices=sorted(TABLES))
    args = parser.parse_args()

    folder = RETESTS / args.retest
    evaluator = load_evaluator(folder)
    panels = {}
    for name, spec in evaluator.REAL_PANELS.items():
        table_dir = REPO / TABLES[args.retest][name]
        panels[name] = dict(spec, decisions=table_dir / "decisions.csv", pairs=table_dir / "pairs.csv")
    outputs = dict(
        aliases={p: folder / "manifests" / f"aliases-{p}.json" for p in panels},
        items={p: folder / "manifests" / f"items_cmpe_{p}.jsonl" for p in panels},
        anchors={p: folder / "outputs" / f"pi3_anchor_cmpe_{p}.json" for p in panels},
        probabilities={p: folder / "outputs" / f"probabilities-{p}-place.json" for p in panels},
    )
    with tempfile.TemporaryDirectory() as work:
        out = Path(work) / "rebuilt"
        evaluator.evaluate(panels, outputs, RULE / "settings.json", RULE / "thresholds.json",
                           folder / "PROTOCOL.md", out)
        failures = 0
        for name in OUTPUT_FILES:
            same = filecmp.cmp(out / name, folder / name, shallow=False)
            failures += not same
            print(f"{'identical' if same else 'DIFFERENT'}: {args.retest}/{name}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
