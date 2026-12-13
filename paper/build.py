"""Build the CoRL preprint and a standalone archive of its editable LaTeX source."""

import csv
import json
import os
import statistics
import subprocess
import tempfile
import zipfile
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEM = "Rajendran-counterfactual-scene-memory"
TABLE_INPUTS = (
    "evidence/summary.json",
    "evidence/still-comparison-counts.csv",
    "evidence/still-exact-pairs.csv",
    "evidence/queries.csv",
    "evidence/retests/corridor-workshop/counts.csv",
    "evidence/retests/level-shelf/counts.csv",
    "evidence/gpu-memory/runs-and-memory.csv",
    "evidence/gpu-memory/samples-still.csv",
    "evidence/gpu-memory/still-pass-boundary.txt",
)
ENGINES = {"isaac": "Isaac Sim", "mujoco": "MuJoCo"}
ORIGINAL = {"homography": "Homography baseline", "dense": "Dense geometry (VGGT)", "registered": "Zero-shot Qwen"}
DELETION = {
    "homography": "Homography baseline",
    "dense": "Dense geometry (VGGT)",
    "registered_qwen": "Zero-shot Qwen",
    "still_place": "Fine-tuned Qwen (STILL)",
    "still_place_conservative": "STILL, conservative threshold",
    "still_fused": "STILL, scene plus crop",
}
# Main table: method in the STILL comparison files, label, seconds column of queries.csv.
MAIN = (
    ("homography", "Homography baseline", "homography_seconds"),
    ("dense", "Dense geometry (VGGT)", "dense_seconds"),
    ("registered_qwen", "Zero-shot Qwen", "registered_seconds"),
    ("still_place", "Fine-tuned Qwen (STILL)", None),
)
# Peak GPU memory in the re-run of 11 December 2026: run name in runs-and-memory.csv, name in the caption.
MEMORY = (
    ("homography", "homography baseline"),
    ("dense", "dense geometry"),
    ("registered", "zero-shot Qwen"),
    ("still (Pi3 + infer.py main)", "STILL"),
)
# Gate and reader ablation: label, main-panel (subset, method), system name in both re-test count files.
ABLATION = (
    ("Zero-shot Qwen, VGGT gate", ("full", "registered_qwen"), "vggt_qwen"),
    ("STILL, no VGGT gate", ("full", "still_place"), "still_place_no_gate"),
    ("VGGT gate + STILL", ("old_registration_pass", "still_place"), "pair"),
    ("Homography baseline", ("full", "homography"), "baseline_200"),
    ("Dense geometry (VGGT)", ("full", "dense"), "geometry"),
)


def signed_points(number):
    rounded = Decimal(str(number)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return "$" + f"{rounded:+.1f}" + "$"


def read_csv(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def count_and_rate(count, total, precision):
    rate = (Decimal(count) * 100 / Decimal(total)).quantize(Decimal(precision), rounding=ROUND_HALF_UP)
    return f"{count} ({rate}\\%)"


def table_source():
    engines = json.loads((ROOT / TABLE_INPUTS[0]).read_text())["engines"]
    rows = {"PrimaryRows": [], "CoverageRows": [], "ExactRows": [], "DeletionRows": []}
    for engine, label in ENGINES.items():
        all_queries = engines[engine]["environments"]["all"]
        primary = all_queries["primary"]
        low, high = map(signed_points, primary["delta_interval_pp"])
        rows["PrimaryRows"].append((
            label, f"{primary['homography_correct']}/{primary['n']}",
            f"{primary['dense_correct']}/{primary['n']}",
            f"{signed_points(primary['delta_pp'])} ({low} to {high})",
        ))
        overall = all_queries["overall"]
        for method, title in ORIGINAL.items():
            counts = [
                overall[f"{method}_{stat}"]
                for stat in ("correct", "definite", "false_removal", "false_presence")
            ]
            rows["CoverageRows"].append((label if method == "homography" else "", title, *counts))
        cert = engines[engine]["certificates"]
        exact = cert["exact"]
        commitments = [f"{cert[method]['commit']}/{exact}" if exact else "---" for method in ORIGINAL]
        rows["ExactRows"].append((label, f"{exact}/{cert['pairs']}", cert["layouts"], *commitments))

    comparison = {
        (row["subset"], row["method"]): row for row in read_csv(TABLE_INPUTS[1]) if row["engine"] == "both"
    }
    full = {method: row for (subset, method), row in comparison.items() if subset == "full"}
    exact_pairs = {r["method"]: r for r in read_csv(TABLE_INPUTS[2])}
    for method, label in DELETION.items():
        r = full[method]
        rows["DeletionRows"].append((
            label,
            count_and_rate(r["detected_removals"], r["removed"], "0.1"),
            count_and_rate(r["false_deletions"], r["retained"], "0.01"),
            exact_pairs[method]["delete_both"],
        ))

    queries = read_csv(TABLE_INPUTS[3])
    rows["MainRows"] = []
    for method, label, seconds in MAIN:
        r = full[method]
        assert (r["removed"], r["retained"]) == ("640", "640"), method
        median = f"{statistics.median(float(q[seconds]) for q in queries):.2f}" if seconds else "---$^{a}$"
        rows["MainRows"].append((label, r["detected_removals"], r["false_deletions"],
                                 exact_pairs[method]["delete_both"], median))

    retest_one = {r["system"]: r for r in read_csv(TABLE_INPUTS[4]) if r["group_type"] == "pooled"}
    retest_two = {(r["set"], r["system"]): r for r in read_csv(TABLE_INPUTS[5]) if r["group_type"] == "pooled"}
    for r in retest_one.values():
        assert (r["removed"], r["retained"]) == ("256", "256")
    rows["AblationRows"] = []
    for label, key, system in ABLATION:
        main = comparison[key]
        one = retest_one[system]
        two = retest_two["primary", system]
        assert (two["removed"], two["retained"]) == ("96", "96")
        mark = "$^{b}$" if key[0] == "old_registration_pass" else ""
        rows["AblationRows"].append((
            label, main["detected_removals"] + mark, main["false_deletions"] + mark,
            one["detected_removals"], one["false_deletions"],
            two["detected_removals"], two["false_deletions"]))

    by_panel = {(r["group"], r["system"]): r for r in read_csv(TABLE_INPUTS[4]) if r["group_type"] == "panel"}
    rows["RetestOneRows"] = []
    rows["RetestTwoRows"] = []
    for label, _, system in ABLATION:
        cells = [label]
        for panel in ("corridor", "workshop"):
            r = by_panel[panel, system]
            cells += [r["detected_removals"], r["false_deletions"]]
        cells += [retest_one[system]["detected_removals"], retest_one[system]["false_deletions"]]
        rows["RetestOneRows"].append(cells)
        cells = [label]
        for subset in ("primary", "replication"):
            r = retest_two[subset, system]
            cells += [r["detected_removals"], r["false_deletions"]]
        rows["RetestTwoRows"].append(cells)

    lines = ["% Generated from archived evidence. Run build.py to regenerate these rows."]
    for command, records in rows.items():
        lines.append(f"\\newcommand{{\\{command}}}{{%")
        for cells in records:
            lines.append("  " + " & ".join(map(str, cells)) + r" \\")
        lines.append("}")
    memory = {r["run"]: int(r["peak_gpu_app_used_memory_mib"]) for r in read_csv(TABLE_INPUTS[6])}
    peaks = [f"{label} {memory[run]:,}\\,MiB" for run, label in MEMORY]
    lines.append(f"\\newcommand{{\\PeakMemory}}{{{', '.join(peaks[:-1])} and {peaks[-1]}}}")
    # Largest sample of the STILL reader process before its whole-scene pass began.
    start = (ROOT / TABLE_INPUTS[8]).read_text().split("scene_pass_start_utc=")[1].strip()
    samples = [line.split(", ") for line in (ROOT / TABLE_INPUTS[7]).read_text().splitlines() if line.strip()]
    reader = samples[-1][1]
    crop_pass = max(int(v.removesuffix(" MiB")) for t, pid, v in samples if pid == reader and t < start)
    lines.append(f"\\newcommand{{\\PeakMemoryCropPass}}{{{crop_pass:,}\\,MiB}}")
    return "\n".join(lines) + "\n"


def package_source(output):
    files = [
        "manuscript.tex", "appendix.tex", "result-tables.tex", "references.bib",
        "corl_2026.sty", "corlabbrvnat.bst", "build.py", *TABLE_INPUTS,
        "hidden_pair_pixels.py", "draw_hidden_patch.py", "evidence/hidden-pair-pixels.txt",
        "evidence/arrangements.csv", "evidence/isaac-input-pairs.csv",
        "latency.py", "evidence/latency.txt", "evidence/still-inference-timing.txt",
    ]
    files.extend(p.relative_to(ROOT).as_posix() for p in (ROOT / "figures").glob("*.pdf"))
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, (2026, 12, 7, 12, 0, 0))
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (ROOT / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)


def main():
    tables = ROOT / "result-tables.tex"
    generated = table_source()
    if not tables.exists() or tables.read_text() != generated:
        tables.write_text(generated, encoding="utf-8")

    env = os.environ.copy()
    env.setdefault("SOURCE_DATE_EPOCH", "1796644800")  # 7 December 2026, 12:00 UTC
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        staging = Path(folder)
        subprocess.run(
            ["tectonic", "--outdir", str(staging), "manuscript.tex"],
            cwd=ROOT, env=env, check=True,
        )
        archive = staging / f"{STEM}-latex.zip"
        package_source(archive)
        (staging / "manuscript.pdf").replace(ROOT / f"{STEM}.pdf")
        archive.replace(ROOT / archive.name)
    print(ROOT / f"{STEM}.pdf")
    print(ROOT / f"{STEM}-latex.zip")


if __name__ == "__main__":
    main()
