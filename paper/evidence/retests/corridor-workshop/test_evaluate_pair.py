"""Test evaluate_pair.py on made-up probability and anchor files.

No STILL or Pi3 output of the real panels is read. The reference-count test reads only the saved decision tables.
Run: python3 test_evaluate_pair.py
"""
import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_pair as ev  # noqa: E402

PROTOCOL = ev.HERE / "PROTOCOL.md"
SETTINGS = ev.REPO / "runs/2026-11-20-still-verifier/settings.json"
THRESHOLDS = ev.REPO / "runs/2026-11-20-still-verifier/thresholds.json"


def prob(changed):
    return {"p": [1.0 - changed - 0.0001, changed, 0.0001], "answer_token_mass": 0.99}


class World:
    """Two tiny panels. Each query is (id, truth, gate_failure, anchor, changed_prob_or_None, saved answers)."""

    def __init__(self, root):
        self.root = Path(root)
        self.panel_spec = {}
        self.outputs = {"aliases": {}, "anchors": {}, "probabilities": {}, "items": {}}
        settings_sha = ev.digest(SETTINGS)

        crop = [1, [100, 100, 200, 200], 1.0]
        none = [None, None, 0.0]
        # corridor: (id, truth, failure, anchor, P(changed), baseline_200, geometry, vggt_qwen, representative)
        corridor = [
            ("a1", "REMOVED", "", crop, 0.5, "REMOVED", "REMOVED", "REMOVED", "a1"),       # gate pass, reader REMOVED
            ("a2", "PRESENT", "", crop, 0.00001, "PRESENT", "PRESENT", "PRESENT", "a2"),   # gate pass, reader NO_DELETE
            ("a3", "PRESENT", "registration_gate", crop, 0.9, "PRESENT", "REMOVED", "UNKNOWN", "a3"),  # gate fail, reader REMOVED
            ("a4", "REMOVED", "", none, None, "UNKNOWN", "UNKNOWN", "REMOVED", "a4"),     # crop withheld
            ("a5", "PRESENT", "", crop, 0.00071, "PRESENT", "PRESENT", "REMOVED", "a5"),   # exactly at the threshold
            ("a6", "PRESENT", "", crop, 0.000705, "PRESENT", "PRESENT", "PRESENT", "a6"),  # rounds to 0.00071
            ("a7", "PRESENT", "", crop, 0.000704, "PRESENT", "PRESENT", "PRESENT", "a7"),  # rounds to 0.0007
            ("a8", "REMOVED", "", [1, [10, 10, 50, 50], 0.29], None, "UNKNOWN", "UNKNOWN", "UNKNOWN", "a8"),  # share 0.29
            ("a9", "REMOVED", "", [1, [10, 10, 50, 50], 0.3], 0.2, "REMOVED", "UNKNOWN", "REMOVED", "a9"),    # share 0.3
            # identical pair: two ids with one input, REMOVED on both twins
            ("p1", "PRESENT", "", crop, 0.5, "UNKNOWN", "UNKNOWN", "REMOVED", "p1"),
            ("p2", "REMOVED", "", crop, 0.5, "UNKNOWN", "UNKNOWN", "REMOVED", "p1"),
        ]
        workshop = [
            ("w1", "REMOVED", "", crop, 0.3, "REMOVED", "PRESENT", "REMOVED", "w1"),
            ("w2", "PRESENT", "registration_gate", crop, 0.3, "PRESENT", "PRESENT", "UNKNOWN", "w2"),
            # identical pair with a different gate on each twin
            ("q1", "PRESENT", "registration_gate", crop, 0.4, "PRESENT", "PRESENT", "UNKNOWN", "q1"),
            ("q2", "REMOVED", "", crop, 0.4, "PRESENT", "PRESENT", "REMOVED", "q1"),
        ]
        self.make("corridor", corridor, "arrangement", "stop", "complete_input_equal", [("p1", "p2")], settings_sha)
        self.make("workshop", workshop, "layout", "view", "exact", [("q1", "q2")], settings_sha)

    def make(self, name, queries, layout_col, view_col, flag, identical, settings_sha):
        d = self.root / name
        d.mkdir()
        decisions = []
        layouts = ["L1", "L2", "L3"]
        for i, (uid, truth, failure, anchor, changed, base, geo, vq, rep) in enumerate(queries):
            for method, answer in (("baseline_200", base), ("geometry", geo), ("vggt_qwen", vq)):
                decisions.append({"engine": "mujoco" if uid[0] in "pq" else "isaac", layout_col: layouts[i % 3],
                                  view_col: "P1", "state": "clear_present", "id": uid, "method": method,
                                  "truth": truth, "answer": answer,
                                  "failure": failure if method == "vggt_qwen" else "False",
                                  "valid_fraction": "0.9" if method == "vggt_qwen" else ""})
        with (d / "decisions.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(decisions[0]))
            w.writeheader()
            w.writerows(decisions)
        with (d / "pairs.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["engine", "present_id", "removed_id", "method", flag])
            w.writeheader()
            for present, removed in identical:
                for method in ev.SAVED:       # three rows per pair, as in the real files
                    w.writerow({"engine": "mujoco", "present_id": present, "removed_id": removed,
                                "method": method, flag: "True"})
            w.writerow({"engine": "isaac", "present_id": "zz1", "removed_id": "zz2", "method": "geometry",
                        flag: "False"})
        aliases = {q[0]: q[8] for q in queries}
        anchors = {q[0]: q[3] for q in queries if q[8] == q[0]}
        place = {q[0]: prob(q[4]) for q in queries if q[8] == q[0] and q[4] is not None}
        (d / "aliases.json").write_text(json.dumps(aliases))
        (d / "anchors.json").write_text(json.dumps(anchors))
        (d / "items.jsonl").write_text("made-up\n")
        binding = dict(mode="place", split=name, settings_sha256=settings_sha, count=len(place),
                       anchor_sha256=ev.digest(d / "anchors.json"), items_sha256=ev.digest(d / "items.jsonl"))
        (d / "probabilities.json").write_text(json.dumps({"binding": binding, "rows": place}))
        self.panel_spec[name] = dict(decisions=d / "decisions.csv", pairs=d / "pairs.csv", pair_flag=flag,
                                     layout_col=layout_col, view_col=view_col)
        self.outputs["aliases"][name] = d / "aliases.json"
        self.outputs["anchors"][name] = d / "anchors.json"
        self.outputs["probabilities"][name] = d / "probabilities.json"
        self.outputs["items"][name] = d / "items.jsonl"


class RuleTests(unittest.TestCase):
    def test_threshold_and_rounding(self):
        self.assertEqual(ev.THRESHOLD, 0.00071)
        self.assertEqual(ev.place_score(prob(0.00071)), 0.00071)
        self.assertEqual(ev.place_score(prob(0.000705)), 0.00071)   # rounds up to the threshold
        self.assertEqual(ev.place_score(prob(0.000704)), 0.0007)
        self.assertEqual(ev.still_place_answer(0.00071), "REMOVED")
        self.assertEqual(ev.still_place_answer(ev.place_score(prob(0.000705))), "REMOVED")
        self.assertEqual(ev.still_place_answer(ev.place_score(prob(0.000704))), "NO_DELETE")
        self.assertEqual(ev.still_place_answer(None), "UNKNOWN")
        self.assertEqual(ev.still_place_answer(0.0), "NO_DELETE")

    def test_pair_truth_table(self):
        self.assertEqual(ev.pair_answer(True, "REMOVED"), "REMOVED")
        self.assertEqual(ev.pair_answer(True, "NO_DELETE"), "NO_DELETE")
        self.assertEqual(ev.pair_answer(True, "UNKNOWN"), "NO_DELETE")
        self.assertEqual(ev.pair_answer(False, "REMOVED"), "NO_DELETE")
        self.assertEqual(ev.pair_answer(False, "UNKNOWN"), "NO_DELETE")

    def test_crop_rule(self):
        self.assertTrue(ev.crop_expected([1, [1, 1, 5, 5], 0.3]))
        self.assertFalse(ev.crop_expected([1, [1, 1, 5, 5], 0.2999]))
        self.assertFalse(ev.crop_expected([None, None, 0.0]))
        self.assertFalse(ev.crop_expected([1, [5, 1, 5, 5], 0.9]))

    def test_bands(self):
        def pooled(fd, det):
            return dict(false_deletions=fd, detected_removals=det)
        self.assertEqual(ev.reading_band(pooled(1, 126), 0, 1, 0), "repeats")
        self.assertEqual(ev.reading_band(pooled(0, 200), 0, 0, 0), "repeats")
        self.assertEqual(ev.reading_band(pooled(2, 200), 1, 1, 0), "partly_repeats")
        self.assertEqual(ev.reading_band(pooled(1, 125), 0, 1, 0), "partly_repeats")
        self.assertEqual(ev.reading_band(pooled(1, 200), 0, 1, 1), "partly_repeats")
        self.assertEqual(ev.reading_band(pooled(10, 200), 10, 0, 0), "does_not_repeat")
        self.assertEqual(ev.reading_band(pooled(6, 200), 0, 6, 0), "does_not_repeat")
        self.assertEqual(ev.reading_band(pooled(14, 200), 9, 5, 0), "partly_repeats")

    def test_bootstrap(self):
        rows = []
        for layout in ("A", "B", "C", "D", "E", "F", "G", "H"):
            rows.append(dict(layout=layout, truth="PRESENT", pair="REMOVED", vggt_qwen="PRESENT"))
            rows.append(dict(layout=layout, truth="PRESENT", pair="NO_DELETE", vggt_qwen="PRESENT"))
            rows.append(dict(layout=layout, truth="REMOVED", pair="REMOVED", vggt_qwen="REMOVED"))
        b = ev.layout_bootstrap(rows, draws=200)
        self.assertEqual((b["point_estimate"], b["p2_5"], b["p97_5"], b["seed"], b["label"]),
                         (8, 8.0, 8.0, 20261202, "descriptive"))
        self.assertEqual(ev.layout_bootstrap(rows, draws=500), ev.layout_bootstrap(rows, draws=500))
        rows[0]["pair"] = "NO_DELETE"        # layouts now differ: layout A has diff 0, others 1
        b = ev.layout_bootstrap(rows)
        self.assertEqual(b["point_estimate"], 7)
        self.assertEqual(b["draws"], 10000)
        self.assertLessEqual(b["p2_5"], 7)
        self.assertGreaterEqual(b["p97_5"], 7)
        self.assertGreater(b["p97_5"], b["p2_5"])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.world = World(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_eval(self, out="out", **kw):
        return ev.evaluate(self.world.panel_spec, self.world.outputs, SETTINGS, THRESHOLDS, PROTOCOL,
                           Path(self.tmp) / out, strict=False, **kw)

    def test_decisions(self):
        rows, counts, ident, summary = self.run_eval()
        by = {r["id"]: r for r in rows}
        expect = {  # id: (place score, still_place, gate_pass, pair)
            "a1": (0.5, "REMOVED", True, "REMOVED"),                  # gate pass, reader REMOVED
            "a2": (0.00001, "NO_DELETE", True, "NO_DELETE"),          # gate pass, reader NO_DELETE
            "a3": (0.9, "REMOVED", False, "NO_DELETE"),               # gate fail, reader REMOVED
            "a4": (None, "UNKNOWN", True, "NO_DELETE"),               # crop withheld
            "a5": (0.00071, "REMOVED", True, "REMOVED"),              # exactly the threshold
            "a6": (0.00071, "REMOVED", True, "REMOVED"),              # 0.000705 rounds to 0.00071
            "a7": (0.0007, "NO_DELETE", True, "NO_DELETE"),           # 0.000704 rounds to 0.0007
            "a8": (None, "UNKNOWN", True, "NO_DELETE"),               # visible share 0.29, no crop
            "a9": (0.2, "REMOVED", True, "REMOVED"),                  # visible share 0.3, crop kept
            "p1": (0.5, "REMOVED", True, "REMOVED"),                  # identical pair, both twins
            "p2": (0.5, "REMOVED", True, "REMOVED"),
            "w1": (0.3, "REMOVED", True, "REMOVED"),
            "w2": (0.3, "REMOVED", False, "NO_DELETE"),
            "q1": (0.4, "REMOVED", False, "NO_DELETE"),               # twin with failed gate
            "q2": (0.4, "REMOVED", True, "REMOVED"),                  # twin with passing gate
        }
        self.assertEqual(set(by), set(expect))
        for uid, (score, sp, gate, pair) in expect.items():
            got = (by[uid]["place_score"], by[uid]["still_place"], by[uid]["gate_pass"], by[uid]["pair"])
            self.assertEqual(got, (score, sp, gate, pair), uid)
        self.assertTrue(by["a4"]["crop_withheld"] and by["a8"]["crop_withheld"])
        self.assertFalse(by["a9"]["crop_withheld"])
        self.assertEqual(by["p2"]["representative"], "p1")     # aliasing of two ids to one input
        self.assertTrue(by["p1"]["identical_pair"] and by["q2"]["identical_pair"] and not by["a1"]["identical_pair"])

    def test_counts_and_summary(self):
        rows, counts, ident, s = self.run_eval()
        # pair REMOVED: a1 a5 a6 a9 p1 p2 w1 q2. Truth REMOVED: a1 a9 p2 w1 q2. Truth PRESENT: a5 a6 p1.
        pooled = s["pooled_pair"]
        self.assertEqual((pooled["n"], pooled["removed"], pooled["retained"]), (15, 7, 8))
        self.assertEqual((pooled["detected_removals"], pooled["false_deletions"]), (5, 3))
        self.assertEqual(pooled["non_deleting_answers"], 7)
        self.assertEqual(s["per_panel_pair"]["corridor"]["false_deletions"], 3)
        self.assertEqual(s["per_panel_pair"]["workshop"]["false_deletions"], 0)
        self.assertEqual(s["per_panel_pair"]["workshop"]["detected_removals"], 2)
        # still_place without the gate adds a3 (PRESENT), w2 (PRESENT) and q1 (PRESENT) as false deletions
        g = s["still_place_no_gate"]
        self.assertEqual((g["detected_removals"], g["false_deletions"]), (5, 6))
        self.assertEqual(g["unknown_answers"], 2)
        self.assertEqual((s["saved_systems"]["vggt_qwen"]["detected_removals"],
                          s["saved_systems"]["vggt_qwen"]["false_deletions"]), (6, 2))
        # identical pairs: both twins REMOVED in corridor, only the q2 twin in workshop
        self.assertEqual(s["identical_pairs"]["total"], 2)
        self.assertEqual(s["identical_pairs"]["with_removed_answer_on_any_twin"], 2)
        self.assertEqual(s["identical_pairs"]["with_removed_answer_on_both_twins"], 1)
        by = {(i["panel"]): i for i in ident}
        self.assertEqual((by["corridor"]["pair_present_twin"], by["corridor"]["pair_removed_twin"]), ("REMOVED", "REMOVED"))
        self.assertEqual((by["workshop"]["pair_present_twin"], by["workshop"]["pair_removed_twin"]), ("NO_DELETE", "REMOVED"))
        # crops withheld: a4, a8. Gate-passed without a crop: a4, a8
        self.assertEqual((s["pi3_crop_withheld_queries"], s["gate_passed_without_crop"]), (2, 2))
        self.assertEqual(s["gate_passed_queries"], 12)
        # band: 3 false deletions, so the first band fails. The made-up panel does not reach the counts of the second.
        self.assertEqual(s["reading_band"], "partly_repeats")
        self.assertEqual(s["bootstrap"]["label"], "descriptive")
        self.assertEqual(s["bootstrap"]["seed"], 20261202)
        self.assertEqual(s["bootstrap"]["draws"], 10000)
        self.assertEqual(len(s["pair_false_deletions"]), 3)
        self.assertEqual({d["id"] for d in s["pair_false_deletions"]}, {"a5", "a6", "p1"})
        # count table has every group type and every system
        types = {c["group_type"] for c in counts}
        self.assertEqual(types, {"pooled", "panel", "simulator", "layout", "panel_x_simulator"})
        pooled_rows = [c for c in counts if c["group_type"] == "pooled"]
        self.assertEqual({c["system"] for c in pooled_rows}, set(ev.SYSTEMS))
        row = next(c for c in counts if c["group_type"] == "pooled" and c["system"] == "pair")
        self.assertEqual((row["detected_removals"], row["false_deletions"], row["non_deleting_answers"]), (5, 3, 7))

    def test_outputs_written_and_not_overwritten(self):
        self.run_eval(out="o1")
        out = Path(self.tmp) / "o1"
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["counts.csv", "identical-pairs.csv", "pair-decisions.csv", "summary.json"])
        with (out / "pair-decisions.csv").open() as f:
            header = next(csv.reader(f))
        for column in ("panel", "engine", "layout", "view", "state", "truth", "id", "gate_pass", "valid_fraction",
                       "pi3_visible_share", "place_score", "still_place", "pair", "baseline_200", "geometry",
                       "vggt_qwen"):
            self.assertIn(column, header)
        with self.assertRaises(FileExistsError):
            self.run_eval(out="o1")

    def test_inconsistent_inputs_fail(self):
        # alias group not in the identical-pair file
        path = self.world.outputs["aliases"]["corridor"]
        aliases = json.loads(path.read_text())
        aliases["a2"] = "a1"
        path.write_text(json.dumps(aliases))
        with self.assertRaises(ValueError):
            self.run_eval(out="bad")

    def test_wrong_protocol_fails(self):
        copy = Path(self.tmp) / "PROTOCOL.md"
        copy.write_text(PROTOCOL.read_text() + " ")
        with self.assertRaises(ValueError):
            ev.evaluate(self.world.panel_spec, self.world.outputs, SETTINGS, THRESHOLDS, copy,
                        Path(self.tmp) / "x", strict=False)


class ReferenceTests(unittest.TestCase):
    def test_saved_reference_counts(self):
        """Counts of the saved systems from the real decision tables (no STILL or Pi3 score is read)."""
        rows = []
        for name, spec in ev.REAL_PANELS.items():
            self.assertEqual(ev.digest(spec["decisions"])[:16], spec["decisions_sha256_prefix"])
            by = {}
            for r in ev.read_csv(spec["decisions"]):
                by.setdefault(r["id"], {})[r["method"]] = r
            for uid, m in by.items():
                rows.append(dict(panel=name, truth=m["vggt_qwen"]["truth"], gate_pass=m["vggt_qwen"]["failure"] == "",
                                 baseline_200=m["baseline_200"]["answer"], geometry=m["geometry"]["answer"],
                                 vggt_qwen=m["vggt_qwen"]["answer"]))
        self.assertEqual(len(rows), 512)
        ev.check_reference(rows)
        for system, ref in ev.REFERENCE.items():
            c = ev.count_group(rows, system)
            self.assertEqual((c["detected_removals"], c["false_deletions"]), (ref["detected"], ref["false"]))
        gate = [r for r in rows if r["gate_pass"]]
        self.assertEqual((len(gate), sum(r["truth"] == "REMOVED" for r in gate)), (235, 133))
        with self.assertRaises(AssertionError):
            bad = [dict(r) for r in rows]
            bad[0]["gate_pass"] = not bad[0]["gate_pass"]
            ev.check_reference(bad)

    def test_identical_pair_files(self):
        for name, spec in ev.REAL_PANELS.items():
            pairs = {(r["present_id"], r["removed_id"]): r for r in ev.read_csv(spec["pairs"])
                     if r[spec["pair_flag"]] == "True"}
            self.assertEqual(len(pairs), spec["identical"])
            self.assertEqual({r["engine"] for r in pairs.values()}, {"mujoco"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
