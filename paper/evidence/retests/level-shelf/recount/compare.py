"""Compare my recount with the builder's outputs, cell by cell. Writes recount/compare.json."""
import csv
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
mine = json.loads((RUN / "recount/recount.json").read_text())
Q = list(csv.DictReader((RUN / "recount/recount-queries.csv").open()))
QI = {q["id"]: q for q in Q}
diffs, cells = [], 0


def d(where, a, b):
    global cells
    cells += 1
    if str(a) != str(b):
        diffs.append(f"{where}: mine={a} theirs={b}")


ANS = {"pair": lambda q: q["pair"], "still_place_no_gate": lambda q: q["reader"],
       "baseline_200": lambda q: q["baseline_200"], "geometry": lambda q: q["geometry"],
       "vggt_qwen": lambda q: q["vggt_qwen"]}


def select(setname, gt, g):
    s = [q for q in Q if setname == "all" or q["set"] == setname]
    if gt.startswith("hidden_view"):
        s = [q for q in s if q["truth"] == "PRESENT" and q["blocker"] == "True"]
        gt = gt[len("hidden_view_"):]
    if gt == "pooled":
        return s
    if gt == "simulator":
        return [q for q in s if q["engine"] == g]
    if gt == "treatment":
        return [q for q in s if q["treatment"] == g]
    if gt == "layout":
        return [q for q in s if q["layout"] == g]
    if gt == "treatment_x_simulator":
        t, e = g.split("_")
        return [q for q in s if q["treatment"] == t and q["engine"] == e]
    raise ValueError(gt)


for row in csv.DictReader((RUN / "counts.csv").open()):
    s = select(row["set"], row["group_type"], row["group"])
    a = ANS[row["system"]]
    rem = [q for q in s if q["truth"] == "REMOVED"]
    ret = [q for q in s if q["truth"] == "PRESENT"]
    w = f"counts.csv {row['set']}/{row['group_type']}/{row['group']}/{row['system']}"
    det = sum(a(q) == "REMOVED" for q in rem)
    fd = sum(a(q) == "REMOVED" for q in ret)
    for k, v in (("n", len(s)), ("removed", len(rem)), ("retained", len(ret)), ("detected_removals", det),
                 ("missed_removals", len(rem) - det), ("false_deletions", fd),
                 ("non_deleting_answers", len(s) - det - fd), ("unknown_answers", sum(a(q) == "UNKNOWN" for q in s)),
                 ("with_crop", sum(q["crop"] == "True" for q in s)), ("gate_passed", sum(q["gate"] == "True" for q in s))):
        d(f"{w} {k}", v, row[k])

seen = set()
for row in csv.DictReader((RUN / "pair-decisions.csv").open()):
    q = QI[row["id"]]
    seen.add(row["id"])
    w = f"pair-decisions {row['id']}"
    for mk, tk in (("engine", "engine"), ("layout", "layout"), ("stop", "view"), ("treatment", "treatment"),
                   ("set", "set"), ("state", "state"), ("truth", "truth"), ("rep", "representative"),
                   ("gate", "gate_pass"), ("valid_fraction", "valid_fraction"), ("reader", "still_place"),
                   ("pair", "pair"), ("baseline_200", "baseline_200"), ("geometry", "geometry"),
                   ("vggt_qwen", "vggt_qwen")):
        d(f"{w} {tk}", q[mk], row[tk])
    d(f"{w} crop_withheld", q["crop"] == "False", row["crop_withheld"] == "True")
    d(f"{w} visible", float(q["pi3_visible"]), float(row["pi3_visible_share"]))
    d(f"{w} place_score", q["score"], row["place_score"])
d("pair-decisions id set", sorted(QI), sorted(seen))

their_ip = {(r["present_id"], r["removed_id"]): r for r in csv.DictReader((RUN / "identical-pairs.csv").open())}
mine_ip = {(p["present_id"], p["removed_id"]): p for p in mine["identical_pairs"]}
d("identical pair set", sorted(mine_ip), sorted(their_ip))
for k in set(mine_ip) & set(their_ip):
    m, t = mine_ip[k], their_ip[k]
    w = f"identical {k[0]}"
    d(w + " set", m["set"], t["set"])
    d(w + " treatment", m["treatment"], t["treatment"])
    d(w + " pair_any", m["pair_any"], t["pair_any_twin_removed"])
    d(w + " reader_any", m["reader_any"], t["still_place_any_twin_removed"])
    d(w + " qwen_both", m["qwen_both"], t["vggt_qwen_both_twins_removed"])
    d(w + " score", m["score"] if m["score"] is not None else "", t["place_score"])

s = json.loads((RUN / "summary.json").read_text())
d("band", mine["band"], s["reading_band"])
b = s["bootstrap_primary"]
d("bootstrap point", mine["bootstrap"]["point"], b["point_estimate"])
d("bootstrap per layout", mine["bootstrap"]["per_layout"], b["per_layout"])
d("bootstrap p2.5 (mine nearest-rank, seed 7)", float(mine["bootstrap"]["p2_5_nearest"]), b["p2_5"])
d("bootstrap p97.5 (mine nearest-rank, seed 7)", float(mine["bootstrap"]["p97_5_nearest"]), b["p97_5"])
d("all_320 highest retained seen by pair", mine["max_retained_score_pair_saw"]["replication"],
  s["all_320"]["highest_retained_score_seen_by_pair"]["highest"])

p = json.loads((RUN / "plumbing-check.json").read_text())
mp = {r["id"]: r for r in mine["plumbing_rows"]}
d("plumbing n", len(mp), p["queries"])
d("plumbing with_crop", mine["plumbing"]["with_crop"], p["with_crop"])
for r in p["rows"]:
    m = mp.get(r["id"])
    if m is None:
        diffs.append(f"plumbing id {r['id']} not in mine")
        continue
    d(f"plumbing {r['id']} original_id", m["original_id"], r["original_id"])
    d(f"plumbing {r['id']} new", m["new_score"], r["new_score"])
    d(f"plumbing {r['id']} saved", m["old_score"], r["saved_score"])
    d(f"plumbing {r['id']} raw", m["new_raw"], r["new_raw"])

out = dict(cells_compared=cells, differences=diffs, n_differences=len(diffs))
(RUN / "recount/compare.json").write_text(json.dumps(out, indent=1) + "\n")
print(cells, len(diffs))
print("\n".join(diffs[:50]))
