"""Compare recount.json / recount-queries.csv with the builder's evaluator outputs, cell by cell."""
import csv
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
mine = json.loads((RUN / "recount/recount.json").read_text())
myq = {r["id"]: r for r in csv.DictReader((RUN / "recount/recount-queries.csv").open())}
diffs = []


def d(where, a, b):
    if str(a) != str(b):
        diffs.append(f"{where}: mine={a} theirs={b}")


# Unknown counts per system from my per-query table
def unknown(rows, system):
    if system == "pair":
        return 0
    if system == "still_place_no_gate":
        return sum(r["crop"] == "False" for r in rows)
    return sum(r[system] == "UNKNOWN" for r in rows)


sysmap = {"still_place_no_gate": "still_place_nogate"}
for row in csv.DictReader((RUN / "counts.csv").open()):
    gt, g, s = row["group_type"], row["group"], row["system"]
    key = {"pooled": "pooled", "panel": g, "simulator": g, "layout": f"layout/{g}",
           "panel_x_simulator": g.replace("_", "/")}[gt]
    c = mine["counts"][key]
    ms = c[sysmap.get(s, s)]
    where = f"counts.csv {gt}/{g}/{s}"
    d(where + " n", c["n"], row["n"])
    d(where + " removed", c["removed"], row["removed"])
    d(where + " retained", c["retained"], row["retained"])
    d(where + " detected", ms["detected"], row["detected_removals"])
    d(where + " missed", c["removed"] - ms["detected"], row["missed_removals"])
    d(where + " false_deletions", ms["false_deletions"], row["false_deletions"])
    d(where + " non_deleting", c["n"] - ms["detected"] - ms["false_deletions"], row["non_deleting_answers"])
    sel = [r for r in myq.values() if
           gt == "pooled" or (gt == "panel" and r["panel"] == g) or (gt == "simulator" and r["engine"] == g)
           or (gt == "layout" and r["layout"] == g)
           or (gt == "panel_x_simulator" and f"{r['panel']}_{r['engine']}" == g)]
    d(where + " unknown", unknown(sel, s), row["unknown_answers"])

# Per-query decisions
seen = set()
for row in csv.DictReader((RUN / "pair-decisions.csv").open()):
    q = myq.get(row["id"])
    seen.add(row["id"])
    if q is None:
        diffs.append(f"pair-decisions.csv: id {row['id']} not in my table")
        continue
    w = f"pair-decisions.csv {row['id']}"
    for mk, tk in (("panel", "panel"), ("engine", "engine"), ("layout", "layout"), ("view", "view"),
                   ("state", "state"), ("truth", "truth"), ("rep", "representative"), ("gate", "gate_pass"),
                   ("gate_failure", "gate_failure"), ("still_place", "still_place"), ("pair", "pair"),
                   ("baseline_200", "baseline_200"), ("geometry", "geometry"), ("vggt_qwen", "vggt_qwen")):
        d(f"{w} {tk}", q[mk], row[tk])
    d(f"{w} crop_withheld", q["crop"] == "False", row["crop_withheld"] == "True")
    d(f"{w} visible", float(q["visible"]), float(row["pi3_visible_share"]))
    ms = q["score"]
    ts = row["place_score"]
    if (ms == "") != (ts == "") or (ms and abs(float(ms) - float(ts)) > 0):
        diffs.append(f"{w} place_score mine={ms} theirs={ts}")
missing = set(myq) - seen
if missing:
    diffs.append(f"pair-decisions.csv missing ids: {sorted(missing)}")

# Identical pairs
mine_id = {(p["present_id"], p["removed_id"]): p for p in mine["identical_pairs"]}
their_id = {}
for row in csv.DictReader((RUN / "identical-pairs.csv").open()):
    their_id[(row["present_id"], row["removed_id"])] = row
if set(mine_id) != set(their_id):
    diffs.append(f"identical-pairs.csv: pair set differs, only mine={set(mine_id)-set(their_id)}, "
                 f"only theirs={set(their_id)-set(mine_id)}")
for k in set(mine_id) & set(their_id):
    m, t = mine_id[k], their_id[k]
    w = f"identical-pairs.csv {k}"
    d(w + " panel", m["panel"], t["panel"])
    d(w + " any", m["any_removed"], t["pair_any_twin_removed"])
    d(w + " pair_present", m["present_pair"], t["pair_present_twin"])
    d(w + " pair_removed", m["removed_pair"], t["pair_removed_twin"])
    d(w + " still_present", m["present_still"], t["still_place_present_twin"])
    d(w + " still_removed", m["removed_still"], t["still_place_removed_twin"])
    d(w + " gate_present", m["present_gate"], t["gate_pass_present_twin"])
    d(w + " gate_removed", m["removed_gate"], t["gate_pass_removed_twin"])
    d(w + " still_any", m["any_still_removed"], t["still_place_any_twin_removed"])

# Summary
s = json.loads((RUN / "summary.json").read_text())
c = mine["counts"]
d("summary band", mine["band"].replace(" ", "_"), s["reading_band"])
d("summary withheld queries", c["pooled"]["no_crop_queries"], s["pi3_crop_withheld_queries"])
d("summary withheld distinct", c["pooled"]["no_crop_distinct_inputs"], s["pi3_crop_withheld_distinct_inputs"])
d("summary gate passed", c["pooled"]["gate_pass"]["removed"] + c["pooled"]["gate_pass"]["retained"],
  s["gate_passed_queries"])
d("summary gate passed no crop", c["pooled"]["gate_pass_no_crop"], s["gate_passed_without_crop"])
d("summary identical total", c["pooled"]["identical_pairs"], s["identical_pairs"]["total"])
d("summary identical any", c["pooled"]["identical_pairs_any_pair_removed"],
  s["identical_pairs"]["with_removed_answer_on_any_twin"])
d("summary identical still any", c["pooled"]["identical_pairs_any_still_removed"],
  s["identical_pairs"]["still_place_removed_on_any_twin"])
for p in ("corridor", "workshop"):
    d(f"summary identical {p}", c[p]["identical_pairs"], s["identical_pairs"]["per_panel"][p]["total"])
d("summary bootstrap point", mine["bootstrap"]["point"], s["bootstrap"]["point_estimate"])
d("summary bootstrap per_layout", mine["bootstrap"]["per_layout"], s["bootstrap"]["per_layout"])
d("summary bootstrap p2_5", mine["bootstrap"]["p2_5"], s["bootstrap"]["p2_5"])
d("summary bootstrap p97_5", mine["bootstrap"]["p97_5"], s["bootstrap"]["p97_5"])
d("summary pair fd list", mine["pair_false_deletions"], s["pair_false_deletions"])
for k, v in mine["input_sha256"].items():
    pass
out = dict(differences=diffs, n=len(diffs))
(RUN / "recount/compare.json").write_text(json.dumps(out, indent=1) + "\n")
print(len(diffs))
print("\n".join(diffs))
