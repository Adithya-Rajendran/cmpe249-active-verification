"""Check the reported results of the final edition against the saved evidence.

Run from the repository root: python3 paper/check_report_numbers.py
It uses only the standard library. It reads the files under paper/evidence/, the tracked STILL
comparison package and the tracked decision tables under notes/figures/, and the 6 and 12 November notes.
Each check prints one line. The script exits with an error at the first value that differs.
"""

import csv
import io
import json
import re
import statistics
import zipfile
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

PAPER = Path(__file__).resolve().parent
REPO = PAPER.parent
EV = PAPER / "evidence"
RT1 = EV / "retests" / "corridor-workshop"
RT2 = EV / "retests" / "level-shelf"
PACKAGE = REPO / "notes/figures/2026-11-20-still-verifier/trained-still-comparison.zip"
SHELF_TABLE = REPO / "notes/figures/2026-11-18-level-shelf/decisions.csv"
CHECKS = 0


def check(label, got, want):
    global CHECKS
    if got != want:
        raise SystemExit(f"FAIL {label}: file gives {got!r}, report states {want!r}")
    CHECKS += 1
    print(f"ok  {label}: {got}")


def rows(path, **filters):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return [r for r in csv.DictReader(stream) if all(r[k] == v for k, v in filters.items())]


def half_up(value):
    """Round to one decimal as build.py does (half up)."""
    return float(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def half_up_2(value):
    """Round to two decimals, half up."""
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def counts(row):
    return int(row["detected_removals"]), int(row["false_deletions"])


def main_panel():
    q = rows(EV / "queries.csv")
    check("decisions", len(q), 1280)
    check("removed / kept", Counter(r["truth"] for r in q), Counter(REMOVED=640, PRESENT=640))
    layouts = {(r["environment"], r["arrangement"]) for r in q}
    check("layouts", len({a for _, a in layouts}), 16)
    check("shelf / tabletop layouts", Counter(e for e, _ in sorted(layouts)), Counter(shelf=8, tabletop=8))
    check("simulators, stops, poses, states", [len({r[k] for r in q}) for k in ("engine", "stop", "level", "state")],
          [2, 5, 2, 4])
    full = {r["method"]: r for r in rows(EV / "still-comparison-counts.csv", subset="full", engine="both")}
    want = {"homography": (378, 1), "dense": (399, 2), "registered_qwen": (419, 51), "still_place": (462, 36),
            "still_place_conservative": (213, 3), "still_fused": (579, 160)}
    for method, pair in want.items():
        check(f"main panel found / false, {method}", counts(full[method]), pair)
    exact = {r["method"]: r for r in rows(EV / "still-exact-pairs.csv")}
    check("identical pairs, both deleted",
          {m: int(exact[m]["delete_both"]) for m in want},
          {"homography": 0, "dense": 1, "registered_qwen": 4, "still_place": 11, "still_place_conservative": 1,
           "still_fused": 79})
    found = {m: counts(full[m])[0] for m in want}
    false = {m: counts(full[m])[1] for m in want}
    vl, geo = ("registered_qwen", "still_place"), ("homography", "dense")
    check("vision-language verifiers found more removals than both geometric ones",
          min(found[m] for m in vl) > max(found[m] for m in geo), True)
    check("vision-language false deletions / geometric false deletions",
          ([false[m] for m in vl], [false[m] for m in geo]), ([51, 36], [1, 2]))
    check("STILL found more than zero-shot Qwen with fewer false deletions",
          (found["still_place"] > found["registered_qwen"], false["still_place"] < false["registered_qwen"]), (True, True))
    four = sorted(("homography", "dense", "registered_qwen", "still_place"), key=lambda m: found[m])
    both = [int(exact[m]["delete_both"]) for m in four]
    check("among the four verifiers, more removals found goes with more pairs deleted in both states",
          all(a < b for a, b in zip(both, both[1:])), True)
    check("conservative threshold: about half as many removals as STILL; whole-scene rule: a quarter of kept erased",
          (round(found["still_place_conservative"] / found["still_place"], 2), false["still_fused"] / 640), (0.46, 0.25))
    check("STILL on identical pairs: no crop / below threshold",
          (int(exact["still_place"]["unknown_both"]), int(exact["still_place"]["other_non_delete_both"])), (72, 5))
    summary = json.loads((EV / "summary.json").read_text())
    cert = summary["engines"]["mujoco"]["certificates"]
    check("MuJoCo identical pairs / Qwen gate passed", (cert["exact"], cert["registered"]["commit"]), (88, 4))
    check("Isaac Sim identical pairs", summary["engines"]["isaac"]["certificates"]["exact"], 0)
    for engine, want_primary in (("isaac", (67, 76, 11.3, 6.3, 16.3)), ("mujoco", (63, 78, 18.8, 10.0, 27.5))):
        p = summary["engines"][engine]["environments"]["all"]["primary"]
        got = (p["homography_correct"], p["dense_correct"], half_up(p["delta_pp"]),
               half_up(p["delta_interval_pp"][0]), half_up(p["delta_interval_pp"][1]))
        check(f"pre-specified comparison {engine} (of {p['n']})", got, want_primary)
    gated = {r["method"]: r for r in rows(EV / "still-comparison-counts.csv", subset="old_registration_pass",
                                          engine="both")}
    check("834 queries: removed / kept", (int(gated["still_place"]["removed"]), int(gated["still_place"]["retained"])),
          (419, 415))
    check("834 queries: Qwen found / false", counts(gated["registered_qwen"]), (419, 51))
    check("834 queries: STILL found / false", counts(gated["still_place"]), (405, 1))
    check("STILL outside the gate: found / false",
          (462 - counts(gated["still_place"])[0], 36 - counts(gated["still_place"])[1]), (57, 35))
    fd = rows(EV / "false-deletions-by-visibility.csv")
    agg = Counter()
    for r in fd:
        agg[r["verifier"], r["visibility"]] += int(r["false_deletions"])
        agg[r["verifier"], r["blocker"]] += int(r["false_deletions"])
    check("Qwen full / partial / hidden / parked",
          [agg["registered_qwen", k] for k in ("full", "partial", "hidden", "parked")], [47, 0, 4, 22])
    check("STILL full / partial / hidden / parked",
          [agg["still_place", k] for k in ("full", "partial", "hidden", "parked")], [0, 8, 28, 0])
    kept = Counter()
    for r in fd:
        if r["verifier"] == "homography":
            kept[r["visibility"]] += int(r["kept_objects"])
    check("kept objects by visibility class", [kept[k] for k in ("full", "partial", "hidden")], [406, 58, 176])
    band = {(r["truth"], r["verifier"]): r for r in rows(EV / "answers-by-visibility.csv", engine="pooled",
                                                          visible_percent_band="[50%, 90%)")}
    check("50-90% band: pairs, homography kept / false / found",
          (int(band["PRESENT", "homography"]["queries"]), int(band["PRESENT", "homography"]["present"]),
           int(band["PRESENT", "homography"]["removed"]), int(band["REMOVED", "homography"]["removed"])), (28, 19, 1, 12))
    check("50-90% band: dense kept / found",
          (int(band["PRESENT", "dense"]["present"]), int(band["REMOVED", "dense"]["removed"])), (1, 3))
    medians = {c: statistics.median(float(r[c]) for r in q) for c in ("homography_seconds", "dense_seconds",
                                                                     "registered_seconds")}
    check("median seconds, all queries", [round(v, 3) for v in medians.values()], [0.098, 0.511, 1.322])
    ran = [float(r["registered_seconds"]) for r in q if r["registered_gate"] == "accepted"]
    check("median seconds where Qwen ran", (len(ran), round(statistics.median(ran), 2)), (834, 1.40))
    latency = (EV / "latency.txt").read_text()
    check("latency.txt lines", ("homography_seconds=0.098 dense_seconds=0.511 registered_seconds=1.322" in latency,
                                "(n=834)" in latency and "registered_seconds=1.398" in latency), (True, True))
    timing = (EV / "still-inference-timing.txt").read_text()
    check("STILL reader timing line", "main place 958/958 cases, 210.3s" in timing, True)
    check("STILL reader seconds per crop (210.3 / 958)", half_up_2(210.3 / 958), 0.22)
    pixels = (EV / "hidden-pair-pixels.txt").read_text()
    check("Isaac hidden-pair median MAD 0.293", "Native mean absolute RGB channel difference: 0.096575 0.292572" in pixels,
          True)
    check("Isaac unchanged-view median MAD 0.309", "(80 pairs): 0.104982 0.309210" in pixels, True)
    hidden = rows(EV / "hidden-matched-repeats.csv")
    by_engine = {e: [r for r in hidden if r["engine"] == e] for e in ("isaac", "mujoco")}
    check("calibration pairs with zero visible target pixels, Isaac Sim / MuJoCo",
          [len(by_engine[e]) for e in ("isaac", "mujoco")], [5, 5])
    check("Isaac Sim median whole-image difference, across states / same-state repeats",
          [round(statistics.median(float(r[c]) for r in by_engine["isaac"]), 3) for c in ("state_change", "mean_repeat")],
          [0.321, 0.326])
    check("MuJoCo median whole-image difference, across states / same-state repeats",
          [statistics.median(float(r[c]) for r in by_engine["mujoco"]) for c in ("state_change", "mean_repeat")],
          [0.0, 0.0])
    placed = {(r["engine"], r["arrangement"], r["stop"]): r
              for r in json.loads((EV / "calibration.json").read_text())["rows"] if r["placement"] == "placed"}
    check("calibration.json gives zero visible target pixels for the same ten pairs",
          sorted(k for k, r in placed.items() if r["visibility"]["visible_pixels"] == 0),
          sorted((r["engine"], r["arrangement"], r["stop"]) for r in hidden))

    def second_repeat(r, state):
        negatives = placed[r["engine"], r["arrangement"], r["stop"]]["negatives"]
        return next(n["whole_image_mean_abs_rgb"] for n in negatives
                    if n["meaning"] == "independent same-state repeat" and n["state"] == state)

    check("same-state repeat differences equal the values in calibration.json",
          all(float(r["retained_second_repeat"]) == second_repeat(r, "placed_present")
              and float(r["removed_second_repeat"]) == second_repeat(r, "placed_removed") for r in hidden), True)
    qwen_fd = [r for r in q if r["truth"] == "PRESENT" and r["registered"] == "REMOVED"]
    check("Qwen false deletions by camera pose", Counter(r["level"] for r in qwen_fd), Counter(D0=29, D6=22))
    misses = [r for r in q if r["truth"] == "REMOVED" and r["registered"] != "REMOVED"]
    check("Qwen missed removals by pose, answer and reason",
          Counter((r["level"], r["registered"], r["registered_gate"]) for r in misses),
          Counter({("D0", "UNKNOWN", "registration_gate"): 112, ("D6", "UNKNOWN", "registration_gate"): 109}))
    dense_new = [r for r in q if r["truth"] == "PRESENT" and r["dense"] == "REMOVED" and r["homography"] != "REMOVED"]
    check("dense new false deletions (simulator, surface, target)",
          sorted((r["engine"], r["environment"], r["target"]) for r in dense_new),
          [("mujoco", "shelf", "large_marker")] * 2)
    check("dense new false deletions on different layouts", len({r["arrangement"] for r in dense_new}), 2)
    with zipfile.ZipFile(PACKAGE) as package:
        decisions = list(csv.DictReader(io.TextIOWrapper(package.open("main-decisions.csv"), encoding="utf-8")))
    check("STILL misses from missing crops",
          sum(r["truth"] == "REMOVED" and r["still_place"] == "UNKNOWN" for r in decisions), 153)
    same = [r for r in q if r["engine"] == "mujoco" and r["truth"] == "PRESENT"
            and r["reference_pixels_sha256"] == r["query_pixels_sha256"]]
    check("clear-view control: queries / Qwen deletions", (len(same), sum(r["registered"] == "REMOVED" for r in same)),
          (80, 7))
    replay = (EV / "archived-stop-replay.txt").read_text()
    for token in ("none       correct  196.0 ( 30.6%)", "random     correct  268.5 ( 42.0%)",
                  "visibility correct  292.0 ( 45.6%)", "oracle     correct  319.0 ( 49.8%)"):
        check(f"stop replay line '{token.split()[0]}'", token in replay, True)


def retest_one():
    c = {r["system"]: r for r in rows(RT1 / "counts.csv", group_type="pooled")}
    want = {"pair": (120, 0), "still_place_no_gate": (122, 0), "baseline_200": (126, 5), "geometry": (120, 9),
            "vggt_qwen": (133, 16)}
    for system, pair in want.items():
        check(f"re-test 1 found / false, {system}", counts(c[system]), pair)
    check("re-test 1 removed / kept", (int(c["pair"]["removed"]), int(c["pair"]["retained"])), (256, 256))
    panel = {(r["group"], r["system"]): r for r in rows(RT1 / "counts.csv", group_type="panel")}
    check("re-test 1 Qwen false deletions corridor / workshop",
          (int(panel["corridor", "vggt_qwen"]["false_deletions"]), int(panel["workshop", "vggt_qwen"]["false_deletions"])),
          (10, 6))
    s = json.loads((RT1 / "summary.json").read_text())
    b = s["bootstrap"]
    check("re-test 1 bootstrap", (b["point_estimate"], b["p2_5"], round(b["p97_5"])), (-16, -25.0, -8))
    check("re-test 1 reading", s["reading_band"], "partly_repeats")
    check("re-test 1 identical pairs / pair / STILL alone",
          (s["identical_pairs"]["total"], s["identical_pairs"]["with_removed_answer_on_any_twin"],
           s["identical_pairs"]["still_place_removed_on_any_twin"]), (64, 0, 0))
    check("re-test 1 gate passed / crop withheld", (s["gate_passed_queries"], s["pi3_crop_withheld_queries"]), (235, 261))
    pd = rows(RT1 / "pair-decisions.csv")
    closed = [r for r in pd if r["state"].startswith("placed")]
    check("re-test 1 door-closed views / with a crop", (len(closed), sum(r["crop_withheld"] == "False" for r in closed)),
          (256, 0))
    check("re-test 1 protocol hash", s["protocol_sha256"][:8], "14f574b5")


def retest_two():
    c = {r["system"]: r for r in rows(RT2 / "counts.csv", set="primary", group_type="pooled")}
    want = {"pair": (51, 0), "still_place_no_gate": (66, 12), "baseline_200": (53, 0), "geometry": (52, 3),
            "vggt_qwen": (56, 8)}
    for system, pair in want.items():
        check(f"re-test 2 primary found / false, {system}", counts(c[system]), pair)
    check("re-test 2 primary removed / kept", (int(c["pair"]["removed"]), int(c["pair"]["retained"])), (96, 96))
    r = {r["system"]: r for r in rows(RT2 / "counts.csv", set="replication", group_type="pooled")}
    check("re-test 2 replication pair / homography", (counts(r["pair"]), counts(r["baseline_200"])), ((35, 2), (37, 1)))
    s = json.loads((RT2 / "summary.json").read_text())
    p = s["primary"]
    check("re-test 2 identical pairs / pair / STILL alone",
          (p["identical_pairs"]["total"], p["identical_pairs"]["pair_removed_on_any_twin"],
           p["identical_pairs"]["reader_alone_removed_on_any_twin"]), (15, 0, 3))
    check("re-test 2 blocked kept views: n / crop / STILL alone / pair / gate passed",
          [p["hidden_view"][k] for k in ("n", "with_pi3_crop", "reader_removed_no_gate", "pair_removed", "gate_passed")],
          [48, 26, 12, 0, 5])
    check("re-test 2 highest kept score inside the gate", p["highest_retained_score_seen_by_pair"]["highest"], 0.00055)
    rep = s["replication"]
    check("re-test 2 replication erasures at the threshold",
          sorted(x["place_score"] for x in rep["pair_false_deletions"]), [0.00071, 0.00071])
    check("re-test 2 replication identical pairs: pair both / Qwen both",
          (rep["identical_pairs"]["pair_removed_on_both_twins"], rep["identical_pairs"]["vggt_qwen_removed_on_both_twins"]),
          (1, 4))
    probs = json.loads((RT2 / "outputs/probabilities-shelf-place.json").read_text())["rows"]
    raw = sorted(round(probs[x["representative"] if "representative" in x else x["id"]]["p"][1], 7)
                 for x in rep["pair_false_deletions"])
    check("re-test 2 raw scores of the two erasures", raw, [0.0007096, 0.0007097])
    b = s["bootstrap_primary"]
    check("re-test 2 bootstrap", (b["point_estimate"], b["p2_5"], b["p97_5"]), (-8, -14.0, -3.0))
    check("re-test 2 reading", s["reading_band"], "partly_repeats")
    check("re-test 2 protocol hash", s["protocol_sha256"][:8], "5b371be7")
    table = {x["id"]: x for x in rows(SHELF_TABLE, method="vggt_qwen")}
    pd = [x for x in rows(RT2 / "pair-decisions.csv", set="primary", truth="PRESENT", state="placed_present")]

    def cls(x):
        v = float(table[x["id"]]["visible_fraction"])
        return "hidden" if v == 0 else "full" if v >= 0.9995 else "partial"
    check("re-test 2 blocked kept views by visibility", Counter(cls(x) for x in pd), Counter(hidden=30, partial=10, full=8))
    errs = [x for x in pd if x["still_place"] == "REMOVED"]
    check("re-test 2 STILL-alone errors by visibility / gate passed",
          (Counter(cls(x) for x in errs), sum(x["gate_pass"] == "True" for x in errs)),
          (Counter(hidden=8, partial=4), 0))
    passed = [x for x in pd if x["gate_pass"] == "True"]
    check("re-test 2 gate passes on blocked kept views by visibility",
          sorted(round(float(table[x["id"]]["visible_fraction"]), 2) for x in passed), [0.65, 1.0, 1.0, 1.0, 1.0])
    compare = json.loads((RT2 / "recount/compare.json").read_text())
    check("re-test 2 independent recount", (compare["cells_compared"], compare["n_differences"]), (11258, 0))


def selection_test():
    review = (REPO / "notes/2026-11-12-posthoc-review.md").read_text()
    check("6 November: 326 / 329 / 336 / 336",
          "Fix resolves 329 of 400 removed episodes over the four cells, A and Dir 336, and G 326" in review, True)
    cells = {}
    for line in review.splitlines():
        for name in ("Shelf, no cap", "Tabletop, no cap"):
            if line.startswith(f"| {name} |"):
                last = line.strip().strip("|").split("|")[-1]
                cells[name] = [int(v) for v in last.split("/")]
    check("6 November: hindsight best, no cap, shelf and tabletop L1 / L2",
          (cells["Shelf, no cap"], cells["Tabletop, no cap"]), ([86, 86], [89, 82]))
    check("6 November: hindsight best of 400", sum(cells["Shelf, no cap"] + cells["Tabletop, no cap"]), 343)
    check("6 November: hindsight best equals all five views",
          "With no cap the hindsight best equals FULL (all five views)." in review, True)
    check("6 November: 1 of 800 kept episodes with one clear miss, none with two",
          "1 of 800 present episodes has one clear miss" in review and "and none has two" in review, True)
    results = (REPO / "notes/2026-11-06-test-results.md").read_text()
    check("6 November: 100 test arrangements per environment", results.count("100 test arrangements"), 1)
    check("6 November: 300 episodes per environment and lighting",
          "Each environment × lighting has 100 arrangements and 300 episodes" in results, True)
    check("6 November: no false removal by a k = 2 policy",
          "no multi-view k = 2 policy, and not FULL, made a false removal (0 / 200)" in results, True)


def room_tests():
    corridor = rows(REPO / "notes/figures/2026-11-18-corridor-transfer/pairs.csv", complete_input_equal="True")
    both = Counter((r["stop"], r["method"]) for r in corridor
                   if r["present_answer"] == "REMOVED" and r["removed_answer"] == "REMOVED")
    pairs = Counter((r["stop"], r["method"]) for r in corridor)
    check("corridor identical MuJoCo pairs per view and method", set(pairs.values()), {8})
    check("corridor oblique view (P1): both twins deleted, Qwen / homography",
          (both["P1", "vggt_qwen"], both["P1", "baseline_200"]), (0, 1))
    check("corridor frontal view (P3): both twins deleted by Qwen", both["P3", "vggt_qwen"], 7)
    workshop = rows(REPO / "notes/figures/2026-11-18-workshop-clearance/pairs.csv", exact="True")
    check("workshop identical pairs at the declared frontal view / double removals",
          (sum(r["view"] == "P3" and r["method"] == "vggt_qwen" for r in workshop),
           sum(r["double_removed"] == "True" for r in workshop)), (8, 0))


def gpu_memory():
    gm = EV / "gpu-memory"
    peaks = {r["run"]: int(r["peak_gpu_app_used_memory_mib"]) for r in rows(gm / "runs-and-memory.csv")}
    want = {"homography": ("homography", "homography baseline", 1165), "dense": ("dense", "dense geometry", 7723),
            "registered": ("registered", "zero-shot Qwen", 25317),
            "still": ("still (Pi3 + infer.py main)", "STILL", 19607)}
    samples = {}
    for name, (run, _, mib) in want.items():
        lines = [line.split(", ") for line in (gm / f"samples-{name}.csv").read_text().splitlines() if line.strip()]
        samples[name] = [(t, pid, int(value.removesuffix(" MiB"))) for t, pid, value in lines]
        check(f"peak GPU memory (MiB), {name}: largest sample / runs-and-memory.csv",
              [max(v for _, _, v in samples[name]), peaks[run]], [mib, mib])
    still = samples["still"]
    pids = list(dict.fromkeys(pid for _, pid, _ in still))
    last_first = max(t for t, pid, _ in still if pid == pids[0]) < min(t for t, pid, _ in still if pid == pids[1])
    check("STILL samples: Pi3 process, then reader process, no overlap", (len(pids), last_first), (2, True))
    boundary = (gm / "still-pass-boundary.txt").read_text()
    start = boundary.split("scene_pass_start_utc=")[1].strip()
    crop_pass = max(v for t, pid, v in still if pid == pids[1] and t < start)
    check("STILL reader: largest sample before the whole-scene pass (MiB)", (start, crop_pass),
          ("2026-12-12T00:35:38Z", 18419))
    tables = (PAPER / "result-tables.tex").read_text()
    check("crop-pass value printed in Appendix I equals the samples",
          (re.search(r"\\newcommand\{\\PeakMemoryCropPass\}\{([\d,]+)\\,MiB\}", tables).group(1).replace(",", ""),
           "\\PeakMemoryCropPass" in (PAPER / "appendix.tex").read_text()), (str(crop_pass), True))
    printed = re.search(r"\\newcommand\{\\PeakMemory\}\{(.*)\}", tables).group(1)
    report = {label: int(value.replace(",", "")) for label, value in re.findall(r"(?:, | and |^)([a-zA-Z -]+?) ([\d,]+)\\,MiB", printed)}
    check("peak GPU memory printed in Table 1 caption equals runs-and-memory.csv",
          report, {label: peaks[run] for run, label, _ in want.values()})
    check("Table 1 caption uses the generated peak GPU memory", "\\PeakMemory" in (PAPER / "manuscript.tex").read_text(), True)
    summary = json.loads((gm / "rerun-comparison-summary.json").read_text())
    check("re-run of 11 December 2026: equal / different, per verifier",
          {v: (summary[v]["equal"], summary[v]["different"]) for v in ("homography", "dense", "registered", "still")},
          {v: (1280, 0) for v in ("homography", "dense", "registered", "still")})


def abstract_words():
    tex = (PAPER / "manuscript.tex").read_text()
    text = tex[tex.index("\\begin{abstract}") + 16:tex.index("\\end{abstract}")]
    words = re.sub(r"\\emph\{([^}]*)\}", r"\1", text).replace("~", " ").split()
    check("abstract words in 150 to 250", 150 <= len(words) <= 250, True)
    print(f"    abstract word count: {len(words)}")


if __name__ == "__main__":
    main_panel()
    retest_one()
    retest_two()
    selection_test()
    room_tests()
    gpu_memory()
    abstract_words()
    print(f"All {CHECKS} checks passed.")
