"""Run README checks A through H on a CPU, then verify the generated LaTeX table rows.

Use a repository checkout with NumPy and Pillow. No simulator, network or GPU is needed.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from build import table_source
from check_report_numbers import EV, PACKAGE, PAPER, REPO


def run(*args, cwd=REPO):
    result = subprocess.run([sys.executable, *args], cwd=cwd, stdout=subprocess.PIPE)
    if result.returncode:
        sys.stderr.buffer.write(result.stdout)
        raise SystemExit(f"Failed to run {args[0]} (exit {result.returncode})")
    return result.stdout


def compare(actual, expected):
    if actual != expected.read_bytes():
        raise SystemExit(f"Mismatch with {expected.relative_to(REPO)}")


def check_still():
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(PACKAGE) as archive:
        work = Path(folder)
        archive.extractall(work)
        run("evaluate.py", "calibrate", ".", EV / "exploratory-decisions.csv", cwd=work)
        run("evaluate.py", "evaluate", ".", EV / "queries.csv", EV / "pairs.csv", cwd=work)
        run("raw_recount.py", ".", EV, cwd=work)
        for line in (work / "SHA256SUMS.txt").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            if hashlib.sha256((work / name).read_bytes()).hexdigest() != digest:
                raise SystemExit(f"STILL checksum mismatch for {name}")
        compare((work / "counts.csv").read_bytes(), EV / "still-comparison-counts.csv")
        compare((work / "exact-pairs.csv").read_bytes(), EV / "still-exact-pairs.csv")


def main():
    compare(run("paper/recount.py"), EV / "summary.json")
    compare(run("paper/recount.py", "--removals"), EV / "reader-comparison.json")
    print("A  Main estimates and removal counts match.")
    result = run("development/paper_audit/compare_exports.py", EV, EV / "independent-evaluator",
                 "--homography", "baseline_200", "--dense", "geometry", "--registered", "vggt_qwen")
    print("B ", json.loads(result)["result"])
    check_still()
    print("C  STILL calibration, checksums and comparison tables match.")
    compare(run("paper/archived_stop_replay.py"), EV / "archived-stop-replay.txt")
    print("D  Archived stop replay matches.")
    controls = json.loads(run("paper/reader_controls.py"))
    print(f"E  Zero-shot Qwen erased {controls['false_deletions']} kept objects, "
          f"including {controls['fully_exposed_errors']} in full view.")
    for name in ("corridor-workshop", "level-shelf"):
        run("paper/rebuild_retest.py", name)
        print(f"F  All four saved outputs match for {name}.")
    compare(run("paper/latency.py"), EV / "latency.txt")
    print("G  Latency summary matches.")
    report = run("paper/check_report_numbers.py").decode().splitlines()
    print("H ", report[-1])
    compare(table_source().encode(), PAPER / "result-tables.tex")
    print("The generated LaTeX rows match the report source.")


if __name__ == "__main__":
    main()
