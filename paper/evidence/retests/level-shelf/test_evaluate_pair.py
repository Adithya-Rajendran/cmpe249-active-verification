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
    """One tiny shelf panel. Query: (id, stop, state, truth, gate_failure, anchor, P(changed), baseline_200,
    geometry, vggt_qwen, representative)."""

    def __init__(self, root):
        self.root = Path(root)
        self.panel_spec = {}
        self.outputs = {"aliases": {}, "anchors": {}, "probabilities": {}, "items": {}}
        settings_sha = ev.digest(SETTINGS)
        crop = [1, [100, 100, 200, 200], 1.0]
        none = [None, None, 0.0]
        queries = [
            # primary set (stops P2, P3, P5)
            ("a1", "P2", "clear_removed", "REMOVED", "", crop, 0.5, "REMOVED", "REMOVED", "REMOVED", "a1"),
            ("a2", "P2", "clear_present", "PRESENT", "", crop, 0.00001, "PRESENT", "PRESENT", "PRESENT", "a2"),
            ("a3", "P5", "placed_present", "PRESENT", "registration_gate", crop, 0.9, "PRESENT", "REMOVED", "UNKNOWN", "a3"),
            ("a4", "P3", "placed_present", "PRESENT", "", none, None, "UNKNOWN", "UNKNOWN", "REMOVED", "a4"),
            ("a5", "P5", "placed_present", "PRESENT", "", crop, 0.00071, "PRESENT", "PRESENT", "REMOVED", "a5"),
            ("a6", "P3", "clear_present", "PRESENT", "", crop, 0.000705, "PRESENT", "PRESENT", "PRESENT", "a6"),
            ("a7", "P2", "placed_present", "PRESENT", "", crop, 0.000704, "PRESENT", "PRESENT", "PRESENT", "a7"),
            ("a8", "P3", "placed_removed", "REMOVED", "", [1, [10, 10, 50, 50], 0.29], None, "UNKNOWN", "UNKNOWN", "UNKNOWN", "a8"),
            ("a9", "P5", "clear_removed", "REMOVED", "", [1, [10, 10, 50, 50], 0.3], 0.2, "REMOVED", "UNKNOWN", "REMOVED", "a9"),
            ("p1", "P2", "clear_present", "PRESENT", "", crop, 0.5, "UNKNOWN", "UNKNOWN", "REMOVED", "p1"),
            ("p2", "P2", "clear_removed", "REMOVED", "", crop, 0.5, "UNKNOWN", "UNKNOWN", "REMOVED", "p1"),
            # replication set (oblique stops P1, P4)
            ("r1", "P1", "clear_removed", "REMOVED", "", crop, 0.3, "REMOVED", "PRESENT", "REMOVED", "r1"),
            ("r2", "P4", "placed_present", "PRESENT", "registration_gate", crop, 0.3, "PRESENT", "PRESENT", "UNKNOWN", "r2"),
            ("q1", "P4", "placed_present", "PRESENT", "registration_gate", crop, 0.4, "PRESENT", "PRESENT", "UNKNOWN", "q1"),
            ("q2", "P4", "placed_removed", "REMOVED", "", crop, 0.4, "PRESENT", "PRESENT", "REMOVED", "q1"),
        ]
        self.make("shelf", queries, "arrangement", "stop", "complete_input_equal",
                  [("p1", "p2"), ("q1", "q2")], settings_sha)

    def make(self, name, queries, layout_col, view_col, flag, identical, settings_sha):
        d = self.root / name
        d.mkdir()
        decisions = []
        layouts = ["L1", "L2", "L3"]
        for i, (uid, stop, state, truth, failure, anchor, changed, base, geo, vq, rep) in enumerate(queries):
            for method, answer in (("baseline_200", base), ("geometry", geo), ("vggt_qwen", vq)):
                decisions.append({"engine": "mujoco" if uid[0] in "pq" else "isaac", layout_col: layouts[i % 3],
                                  view_col: stop, "state": state, "id": uid, "method": method,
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
        aliases = {q[0]: q[10] for q in queries}
        anchors = {q[0]: q[5] for q in queries if q[10] == q[0]}
        place = {q[0]: prob(q[6]) for q in queries if q[10] == q[0] and q[6] is not None}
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
        self.assertEqual(ev.reading_band(pooled(1, 53), 0), "repeats")
        self.assertEqual(ev.reading_band(pooled(0, 96), 0), "repeats")
        self.assertEqual(ev.reading_band(pooled(1, 52), 0), "partly_repeats")
        self.assertEqual(ev.reading_band(pooled(2, 96), 0), "partly_repeats")
        self.assertEqual(ev.reading_band(pooled(1, 96), 1), "partly_repeats")
        self.assertEqual(ev.reading_band(pooled(7, 96), 0), "partly_repeats")
        self.assertEqual(ev.reading_band(pooled(8, 96), 0), "does_not_repeat")
        self.assertEqual(ev.reading_band(pooled(20, 10), 3), "does_not_repeat")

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
        expect = {  # id: (place score, still_place, gate_pass, pair, treatment, set)
            "a1": (0.5, "REMOVED", True, "REMOVED", "leveled", "primary"),      # gate pass, reader REMOVED
            "a2": (0.00001, "NO_DELETE", True, "NO_DELETE", "leveled", "primary"),  # gate pass, reader NO_DELETE
            "a3": (0.9, "REMOVED", False, "NO_DELETE", "leveled", "primary"),   # gate fail, reader REMOVED
            "a4": (None, "UNKNOWN", True, "NO_DELETE", "frontal", "primary"),   # crop withheld
            "a5": (0.00071, "REMOVED", True, "REMOVED", "leveled", "primary"),  # exactly the threshold
            "a6": (0.00071, "REMOVED", True, "REMOVED", "frontal", "primary"),  # 0.000705 rounds to 0.00071
            "a7": (0.0007, "NO_DELETE", True, "NO_DELETE", "leveled", "primary"),  # 0.000704 rounds to 0.0007
            "a8": (None, "UNKNOWN", True, "NO_DELETE", "frontal", "primary"),   # visible share 0.29, no crop
            "a9": (0.2, "REMOVED", True, "REMOVED", "leveled", "primary"),      # visible share 0.3, crop kept
            "p1": (0.5, "REMOVED", True, "REMOVED", "leveled", "primary"),      # identical pair, both twins
            "p2": (0.5, "REMOVED", True, "REMOVED", "leveled", "primary"),
            "r1": (0.3, "REMOVED", True, "REMOVED", "oblique", "replication"),
            "r2": (0.3, "REMOVED", False, "NO_DELETE", "oblique", "replication"),
            "q1": (0.4, "REMOVED", False, "NO_DELETE", "oblique", "replication"),  # twin with failed gate
            "q2": (0.4, "REMOVED", True, "REMOVED", "oblique", "replication"),     # twin with passing gate
        }
        self.assertEqual(set(by), {k for k in expect if k in by} | set())
        self.assertEqual(len(by), 15)
        for uid, (score, sp, gate, pair, treatment, set_name) in expect.items():
            if uid not in by:
                continue
            got = (by[uid]["place_score"], by[uid]["still_place"], by[uid]["gate_pass"], by[uid]["pair"],
                   by[uid]["treatment"], by[uid]["set"])
            self.assertEqual(got, (score, sp, gate, pair, treatment, set_name), uid)
        self.assertTrue(by["a4"]["crop_withheld"] and by["a8"]["crop_withheld"])
        self.assertFalse(by["a9"]["crop_withheld"])
        self.assertEqual(by["p2"]["representative"], "p1")     # aliasing of two ids to one input
        self.assertTrue(by["p1"]["identical_pair"] and by["q2"]["identical_pair"] and not by["a1"]["identical_pair"])
        self.assertEqual(ev.TREATMENT, {"P1": "oblique", "P4": "oblique", "P2": "leveled", "P5": "leveled",
                                        "P3": "frontal"})

    def test_counts_and_summary(self):
        rows, counts, ident, s = self.run_eval()
        p, r = s["primary"], s["replication"]
        # primary: 11 queries. truth REMOVED a1 a8 a9 p2. truth PRESENT a2 a3 a4 a5 a6 a7 p1.
        # pair REMOVED: a1 a5 a6 a9 p1 p2
        self.assertEqual((p["queries"], p["pair"]["removed"], p["pair"]["retained"]), (11, 4, 7))
        self.assertEqual((p["pair"]["detected_removals"], p["pair"]["false_deletions"]), (3, 3))
        self.assertEqual(p["pair"]["non_deleting_answers"], 5)
        # reader with no gate adds a3 (PRESENT) as a false deletion
        self.assertEqual((p["reader_no_gate"]["detected_removals"], p["reader_no_gate"]["false_deletions"]), (3, 4))
        self.assertEqual(p["reader_no_gate"]["unknown_answers"], 2)
        self.assertEqual((p["saved_systems"]["vggt_qwen"]["detected_removals"],
                          p["saved_systems"]["vggt_qwen"]["false_deletions"]), (3, 3))
        # treatments and simulators
        self.assertEqual(p["pair_by_treatment"]["leveled"]["false_deletions"], 2)    # a5, p1
        self.assertEqual(p["pair_by_treatment"]["frontal"]["false_deletions"], 1)    # a6
        self.assertEqual(p["pair_by_simulator"]["mujoco"]["false_deletions"], 1)     # p1
        self.assertEqual(p["pair_by_simulator"]["isaac"]["false_deletions"], 2)
        self.assertEqual(set(p["pair_by_treatment"]), {"leveled", "frontal"})
        # hidden view: retained, blocker in place: a3 (leveled) a4 (frontal) a5 (leveled) a7 (leveled)
        self.assertEqual(p["hidden_view"], dict(n=4, with_pi3_crop=3, reader_removed_no_gate=2, pair_removed=1,
                                                gate_passed=3))
        self.assertEqual(p["hidden_view_by_treatment"]["leveled"],
                         dict(n=3, with_pi3_crop=3, reader_removed_no_gate=2, pair_removed=1, gate_passed=2))
        self.assertEqual(p["hidden_view_by_treatment"]["frontal"],
                         dict(n=1, with_pi3_crop=0, reader_removed_no_gate=0, pair_removed=0, gate_passed=1))
        # identical pairs
        self.assertEqual(p["identical_pairs"]["total"], 1)
        self.assertEqual(p["identical_pairs"]["pair_removed_on_any_twin"], 1)
        self.assertEqual(p["identical_pairs"]["pair_removed_on_both_twins"], 1)
        self.assertEqual(p["identical_pairs"]["reader_alone_removed_on_any_twin"], 1)
        # crops withheld a4 a8. Gate passed 10 (all but a3). Gate passed without crop 2.
        self.assertEqual((p["pi3_crop_withheld_queries"], p["gate_passed_queries"], p["gate_passed_without_crop"]),
                         (2, 10, 2))
        # highest retained score the pair saw: p1 with 0.5
        self.assertEqual(p["highest_retained_score_seen_by_pair"]["highest"], 0.5)
        self.assertEqual(p["highest_retained_score_seen_by_pair"]["example"]["id"], "p1")
        self.assertEqual(p["highest_retained_score_seen_by_pair"]["objects"], 5)
        self.assertEqual({d["id"] for d in p["pair_false_deletions"]}, {"a5", "a6", "p1"})
        # replication set: r1 r2 q1 q2
        self.assertEqual((r["queries"], r["pair"]["detected_removals"], r["pair"]["false_deletions"]), (4, 2, 0))
        self.assertEqual((r["reader_no_gate"]["detected_removals"], r["reader_no_gate"]["false_deletions"]), (2, 2))
        self.assertEqual(r["identical_pairs"]["total"], 1)
        self.assertEqual(r["identical_pairs"]["pair_removed_on_any_twin"], 1)
        self.assertEqual(r["identical_pairs"]["pair_removed_on_both_twins"], 0)
        self.assertEqual(r["identical_pairs"]["vggt_qwen_removed_on_both_twins"], 0)
        self.assertIsNone(r["highest_retained_score_seen_by_pair"]["highest"])
        # band: 3 false deletions in the primary set
        self.assertEqual(s["reading_band"], "partly_repeats")
        self.assertEqual(s["bootstrap_primary"]["label"], "descriptive")
        self.assertEqual((s["bootstrap_primary"]["seed"], s["bootstrap_primary"]["draws"]), (20261202, 10000))
        self.assertEqual(s["layouts_with_pair_false_deletion_primary"], len(s["layouts_listed"]))
        # count table: both sets, hidden-view rows, every system
        self.assertEqual({c["set"] for c in counts}, {"primary", "replication", "all"})
        types = {c["group_type"] for c in counts if c["set"] == "primary"}
        self.assertEqual(types, {"pooled", "treatment", "simulator", "layout", "treatment_x_simulator",
                                 "hidden_view_pooled", "hidden_view_treatment", "hidden_view_simulator",
                                 "hidden_view_layout", "hidden_view_treatment_x_simulator"})
        row = next(c for c in counts if c["set"] == "primary" and c["group_type"] == "pooled" and c["system"] == "pair")
        self.assertEqual((row["detected_removals"], row["false_deletions"], row["non_deleting_answers"]), (3, 3, 5))
        row = next(c for c in counts if c["set"] == "primary" and c["group_type"] == "hidden_view_pooled"
                   and c["system"] == "still_place_no_gate")
        self.assertEqual((row["n"], row["false_deletions"], row["with_crop"]), (4, 2, 3))
        row = next(c for c in counts if c["set"] == "all" and c["group_type"] == "pooled" and c["system"] == "pair")
        self.assertEqual((row["n"], row["detected_removals"], row["false_deletions"]), (15, 5, 3))
        # twins in the identical-pair table
        by = {i["treatment"]: i for i in ident}
        self.assertEqual((by["leveled"]["pair_present_twin"], by["leveled"]["pair_removed_twin"]), ("REMOVED", "REMOVED"))
        self.assertEqual((by["oblique"]["pair_present_twin"], by["oblique"]["pair_removed_twin"]),
                         ("NO_DELETE", "REMOVED"))

    def test_outputs_written_and_not_overwritten(self):
        self.run_eval(out="o1")
        out = Path(self.tmp) / "o1"
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["counts.csv", "identical-pairs.csv", "pair-decisions.csv", "summary.json"])
        with (out / "pair-decisions.csv").open() as f:
            header = next(csv.reader(f))
        for column in ("panel", "engine", "layout", "view", "treatment", "set", "state", "truth", "id", "gate_pass",
                       "valid_fraction", "pi3_visible_share", "place_score", "still_place", "pair", "baseline_200",
                       "geometry", "vggt_qwen"):
            self.assertIn(column, header)
        with self.assertRaises(FileExistsError):
            self.run_eval(out="o1")

    def test_inconsistent_inputs_fail(self):
        # alias group not in the identical-pair file
        path = self.world.outputs["aliases"]["shelf"]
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
        self.assertEqual(ev.digest(PROTOCOL), ev.PROTOCOL_SHA256)


class ReferenceTests(unittest.TestCase):
    @staticmethod
    def real_rows():
        rows = []
        for name, spec in ev.REAL_PANELS.items():
            assert ev.digest(spec["decisions"])[:16] == spec["decisions_sha256_prefix"]
            by = {}
            for r in ev.read_csv(spec["decisions"]):
                by.setdefault(r["id"], {})[r["method"]] = r
            for uid, m in by.items():
                g = m["vggt_qwen"]
                t = ev.TREATMENT[g["stop"]]
                rows.append(dict(panel=name, id=uid, treatment=t, set=ev.SET_OF[t], state=g["state"], truth=g["truth"],
                                 engine=g["engine"], layout=g["arrangement"], gate_pass=g["failure"] == "",
                                 crop_withheld=False, baseline_200=m["baseline_200"]["answer"],
                                 geometry=m["geometry"]["answer"], vggt_qwen=g["answer"]))
        return rows

    def test_saved_reference_counts(self):
        """Counts of the saved systems from the real decision table (no STILL or Pi3 score is read)."""
        rows = self.real_rows()
        self.assertEqual(len(rows), 320)
        ev.check_reference(rows)
        prim = [r for r in rows if r["set"] == "primary"]
        self.assertEqual(len(prim), 192)
        for system, ref in ev.REFERENCE["primary"].items():
            c = ev.count_group(prim, system)
            self.assertEqual((c["detected_removals"], c["false_deletions"]), (ref["detected"], ref["false"]))
        self.assertEqual(sum(r["gate_pass"] for r in prim), 107)
        self.assertEqual(sum(ev.is_hidden(r) and r["gate_pass"] for r in prim), 5)
        self.assertEqual(sum(ev.is_hidden(r) for r in prim), 48)
        with self.assertRaises(AssertionError):
            bad = [dict(r) for r in rows]
            first = next(r for r in bad if r["set"] == "primary" and r["gate_pass"])
            first["gate_pass"] = False
            ev.check_reference(bad)

    def test_identical_pair_files(self):
        for name, spec in ev.REAL_PANELS.items():
            pairs = {(r["present_id"], r["removed_id"]): r for r in ev.read_csv(spec["pairs"])
                     if r[spec["pair_flag"]] == "True"}
            self.assertEqual(len(pairs), spec["identical"])
            self.assertEqual({r["engine"] for r in pairs.values()}, {"mujoco"})
            stops = [r["stop"] for r in pairs.values()]
            self.assertEqual(sorted(ev.TREATMENT[x] for x in stops).count("leveled"), 7)
            self.assertEqual(sorted(ev.TREATMENT[x] for x in stops).count("frontal"), 8)
            self.assertEqual(sorted(ev.TREATMENT[x] for x in stops).count("oblique"), 7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
