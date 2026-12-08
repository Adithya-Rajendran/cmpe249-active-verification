"""Independent recount of the level-shelf gated STILL check (2026-12-02) from raw files only.

Written without reading evaluate_pair.py, summary.json, counts.csv, pair-decisions.csv,
identical-pairs.csv or plumbing-check.json. Run: python3 -I <this file>
"""
import csv
import hashlib
import json
import random
import struct
from collections import Counter, defaultdict
from pathlib import Path

R = Path(__file__).resolve().parents[3]
RUN = R / "runs/2026-12-02-gated-still-level-shelf"
NOV = R / "runs/2026-11-20-still-verifier"
PACKET = R / "runs/2026-11-18-level-shelf-v1/scoring/fresh-packet"
FIG = R / "notes/figures/2026-11-18-level-shelf"
THRESH = json.loads((NOV / "thresholds.json").read_text())["place"]["threshold"]
PI3_MIN = 0.3
TREAT = {"P1": "oblique", "P4": "oblique", "P2": "leveled", "P5": "leveled", "P3": "frontal"}

checks = []


def check(name, ok, detail=""):
    checks.append(dict(check=name, ok=bool(ok), detail=str(detail)))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


assert THRESH == 0.00071
check("PROTOCOL sha256", sha(RUN / "PROTOCOL.md") == "5b371be72c05064196c15363c6e0a772179cd720924c644887857964d5548d3f")
check("cases.json prefix", sha(PACKET / "cases.json").startswith("899f166dd7941feb"))
check("decisions.csv prefix", sha(FIG / "decisions.csv").startswith("9e1d5701902ed369"))

# ---- packet, own alias map
cases = json.loads((PACKET / "cases.json").read_text())
bad_hash, sizes = 0, Counter()
for c in cases:
    for role in ("reference", "query"):
        f = PACKET / c[role]
        b = f.read_bytes()
        sizes[struct.unpack(">II", b[16:24])] += 1
        if hashlib.sha256(b).hexdigest() != c[role + "_sha256"]:
            bad_hash += 1
check("local packet image hashes = cases.json", bad_hash == 0, bad_hash)
check("all images 1200x675", set(sizes) == {(1200, 675)}, dict(sizes))
reps, amap, boxes = {}, {}, {}
for c in sorted(cases, key=lambda r: r["id"]):
    box = [round(v * 1000 / d) for v, d in zip(c["box_xyxy"], (1200, 675, 1200, 675))]
    boxes[c["id"]] = box
    amap[c["id"]] = reps.setdefault((c["reference_sha256"], c["query_sha256"], tuple(box)), c["id"])
theirs = json.loads((RUN / "manifests/aliases-shelf.json").read_text())
check("my alias map = aliases-shelf.json", theirs == amap, f"distinct mine {len(set(amap.values()))}")
items = [json.loads(l) for l in (RUN / "manifests/items_cmpe_shelf.jsonl").read_text().splitlines()]
check("manifest ids = my representatives", sorted(i["id"] for i in items) == sorted(set(amap.values())), len(items))
check("manifest boxes = prepare.py conversion", all(i["query"]["bbox_2d"] == boxes[i["id"]] for i in items))
tmpl = json.loads((R / "runs/2026-12-02-gated-still-check/plumbing-items_cmpe_main.jsonl").read_text().splitlines()[0])
bad = [i["id"] for i in items if set(i) != set(tmpl) or i["q"] != tmpl["q"].replace(str(tmpl["query"]["bbox_2d"]), str(i["query"]["bbox_2d"]))
       or i["task"] != "bin3" or (i["n1"], i["n2"]) != (1, 1) or i["query"]["video"] != 1 or i["query"]["frame"] != 1]
check("manifest rows use 20 Nov main-row keys and question template", not bad, bad[:3])

# ---- raw outputs
anchors = json.loads((RUN / "outputs/pi3_anchor_cmpe_shelf.json").read_text())
check("anchor keys = representatives", set(anchors) == set(amap.values()), len(anchors))
prob = json.loads((RUN / "outputs/probabilities-shelf-place.json").read_text())
rows = prob["rows"]
crop_ok = {k: (f is not None and v >= PI3_MIN and b is not None and b[2] > b[0] and b[3] > b[1])
           for k, (f, b, v) in anchors.items()}
check("place rows = reps with valid crop", set(rows) == {k for k, v in crop_ok.items() if v},
      f"rows {len(rows)} crops {sum(crop_ok.values())}")
check("binding count = rows", prob["binding"]["count"] == len(rows))
check("binding items sha = manifest", prob["binding"]["items_sha256"] == sha(RUN / "manifests/items_cmpe_shelf.jsonl"))
check("binding anchor sha = anchors", prob["binding"]["anchor_sha256"] == sha(RUN / "outputs/pi3_anchor_cmpe_shelf.json"))
check("binding settings sha", prob["binding"]["settings_sha256"] == sha(NOV / "settings.json"))

# ---- decision table
dec = list(csv.DictReader((FIG / "decisions.csv").open(newline="")))
by_id = defaultdict(dict)
for d in dec:
    by_id[d["id"]][d["method"]] = d
check("decision ids = case ids", set(by_id) == {c["id"] for c in cases})
check("3 methods per id", all(set(v) == {"baseline_200", "geometry", "vggt_qwen"} for v in by_id.values()))
check("truth/state/engine consistent", all(len({(m["truth"], m["state"], m["engine"], m["arrangement"], m["stop"])
                                                for m in v.values()}) == 1 for v in by_id.values()))
check("state suffix = truth", all(v["vggt_qwen"]["state"].split("_")[1].upper() == v["vggt_qwen"]["truth"]
                                  for v in by_id.values()))
check("gate failure values", {v["vggt_qwen"]["failure"] for v in by_id.values()} <= {"", "registration_gate"})

Q = []
for uid, v in sorted(by_id.items()):
    g = v["vggt_qwen"]
    rep = amap[uid]
    crop = crop_ok[rep]
    raw = rows[rep]["p"][1] if crop else None
    score = round(raw, 5) if crop else None
    reader = "REMOVED" if score is not None and score >= THRESH else ("NO_DELETE" if crop else "UNKNOWN")
    gate = g["failure"] == ""
    Q.append(dict(
        id=uid, rep=rep, engine=g["engine"], layout=g["arrangement"], stop=g["stop"], treatment=TREAT[g["stop"]],
        set="replication" if TREAT[g["stop"]] == "oblique" else "primary", state=g["state"], truth=g["truth"],
        blocker=g["state"].startswith("placed"), gate=gate, valid_fraction=g["valid_fraction"],
        visible_fraction=g["visible_fraction"], placed_visible_fraction=g["placed_visible_fraction"],
        retained_target_pixels=g["retained_target_pixels"], isolated_target_pixels=g["isolated_target_pixels"],
        pi3_visible=anchors[rep][2], crop=crop, raw_p=raw, score=score, reader=reader,
        pair="REMOVED" if gate and reader == "REMOVED" else "NO_DELETE",
        baseline_200=v["baseline_200"]["answer"], geometry=v["geometry"]["answer"], vggt_qwen=g["answer"],
        original_id=g["original_id"], original_stop=g["original_stop"],
        original_query_file_equal=g["original_query_file_equal"],
        original_reference_file_equal=g["original_reference_file_equal"], original_box_equal=g["original_box_equal"]))
QI = {q["id"]: q for q in Q}

# ---- identical pairs
ident = {}
for p in csv.DictReader((FIG / "pairs.csv").open(newline="")):
    ident.setdefault((p["present_id"], p["removed_id"]), set()).add(p["complete_input_equal"])
check("pair flag consistent across methods", all(len(s) == 1 for s in ident.values()))
IP = []
for (a, b), s in sorted(ident.items()):
    if "True" in s:
        qa, qb = QI[a], QI[b]
        IP.append(dict(present_id=a, removed_id=b, engine=qa["engine"], layout=qa["layout"], stop=qa["stop"],
                       treatment=qa["treatment"], set=qa["set"], state=qa["state"], same_rep=qa["rep"] == qb["rep"],
                       crop=qa["crop"], score=qa["score"], gate=(qa["gate"], qb["gate"]),
                       pair_any=qa["pair"] == "REMOVED" or qb["pair"] == "REMOVED",
                       reader_any=qa["reader"] == "REMOVED" or qb["reader"] == "REMOVED",
                       qwen_both=qa["vggt_qwen"] == "REMOVED" and qb["vggt_qwen"] == "REMOVED",
                       qwen_any=qa["vggt_qwen"] == "REMOVED" or qb["vggt_qwen"] == "REMOVED"))
multi = {tuple(sorted(k for k, r in amap.items() if r == rep)) for rep in set(amap.values())
         if sum(r == rep for r in amap.values()) > 1}
check("alias groups = identical pairs", multi == {tuple(sorted((p["present_id"], p["removed_id"]))) for p in IP},
      f"alias groups {len(multi)}, identical pairs {len(IP)}")

SYS = {"pair": lambda q: q["pair"] == "REMOVED", "reader_no_gate": lambda q: q["reader"] == "REMOVED",
       "baseline_200": lambda q: q["baseline_200"] == "REMOVED", "geometry": lambda q: q["geometry"] == "REMOVED",
       "vggt_qwen": lambda q: q["vggt_qwen"] == "REMOVED"}


def tally(sel):
    sel = list(sel)
    rem = [q for q in sel if q["truth"] == "REMOVED"]
    ret = [q for q in sel if q["truth"] == "PRESENT"]
    out = dict(n=len(sel), removed=len(rem), retained=len(ret))
    for s, f in SYS.items():
        out[s] = [sum(map(f, rem)), sum(map(f, ret))]
    out["gate_pass_removed_retained"] = [sum(q["gate"] for q in rem), sum(q["gate"] for q in ret)]
    out["crop_removed_retained"] = [sum(q["crop"] for q in rem), sum(q["crop"] for q in ret)]
    hid = [q for q in ret if q["blocker"]]
    out["hidden"] = dict(n=len(hid), crop=sum(q["crop"] for q in hid), reader_removed=sum(q["reader"] == "REMOVED" for q in hid),
                         gate_passed=sum(q["gate"] for q in hid), pair_removed=sum(q["pair"] == "REMOVED" for q in hid),
                         qwen_removed=sum(q["vggt_qwen"] == "REMOVED" for q in hid))
    ids = {q["id"] for q in sel}
    ip = [p for p in IP if p["present_id"] in ids]
    out["identical"] = dict(n=len(ip), pair_any=sum(p["pair_any"] for p in ip), reader_any=sum(p["reader_any"] for p in ip),
                            qwen_both=sum(p["qwen_both"] for p in ip), qwen_any=sum(p["qwen_any"] for p in ip),
                            with_crop=sum(p["crop"] for p in ip))
    return out


counts = {}
for setname, sel in (("all", Q), ("primary", [q for q in Q if q["set"] == "primary"]),
                     ("replication", [q for q in Q if q["set"] == "replication"])):
    counts[setname] = tally(sel)
    for t in ("oblique", "leveled", "frontal"):
        s = [q for q in sel if q["treatment"] == t]
        if s:
            counts[f"{setname}/{t}"] = tally(s)
    for e in ("isaac", "mujoco"):
        counts[f"{setname}/{e}"] = tally(q for q in sel if q["engine"] == e)
    for l in sorted({q["layout"] for q in Q}):
        counts[f"{setname}/{l}"] = tally(q for q in sel if q["layout"] == l)
    for t in ("leveled", "frontal", "oblique"):
        for e in ("isaac", "mujoco"):
            s = [q for q in sel if q["treatment"] == t and q["engine"] == e]
            if s:
                counts[f"{setname}/{t}/{e}"] = tally(s)

P = counts["primary"]
fd, det, ia = P["pair"][1], P["pair"][0], P["identical"]["pair_any"]
band = ("repeats" if fd <= 1 and ia == 0 and det >= 53 else "does_not_repeat" if fd >= 8 else "partly_repeats")

layouts = sorted({q["layout"] for q in Q})
per_layout = {l: counts[f"primary/{l}"]["pair"][1] - counts[f"primary/{l}"]["vggt_qwen"][1] for l in layouts}
rng = random.Random(7)
draws = sorted(sum(per_layout[rng.choice(layouts)] for _ in layouts) for _ in range(10000))
boot = dict(point=sum(per_layout.values()), per_layout=per_layout, p2_5_nearest=draws[250], p97_5_nearest=draws[9749],
            seed=7, draws=10000)

prim = [q for q in Q if q["set"] == "primary"]
seen_ret = sorted((q for q in prim if q["truth"] == "PRESENT" and q["gate"] and q["crop"]), key=lambda q: -q["raw_p"])
top5 = [dict(id=q["id"], score=q["score"], raw=q["raw_p"], state=q["state"], treatment=q["treatment"], stop=q["stop"],
             engine=q["engine"], layout=q["layout"]) for q in seen_ret[:5]]
hidden = [q for q in prim if q["truth"] == "PRESENT" and q["blocker"]]
keys = ("id", "engine", "layout", "stop", "treatment", "score", "raw_p", "pi3_visible", "valid_fraction",
        "visible_fraction", "retained_target_pixels", "isolated_target_pixels", "gate", "reader", "pair", "vggt_qwen")
hidden_gate = [{k: q[k] for k in keys} for q in hidden if q["gate"]]
hidden_reader = [{k: q[k] for k in keys} for q in hidden if q["reader"] == "REMOVED"]


def vis_split(sel):
    return dict(fully_hidden=sum(float(q["visible_fraction"]) == 0 for q in sel),
                partly_visible=sum(0 < float(q["visible_fraction"]) < 1 for q in sel),
                fully_visible=sum(float(q["visible_fraction"]) >= 1 for q in sel))


vis = dict(all48=vis_split(hidden), reader12=vis_split([q for q in hidden if q["reader"] == "REMOVED"]),
           crop26=vis_split([q for q in hidden if q["crop"]]), gate5=vis_split([q for q in hidden if q["gate"]]))

# Removals on primary: pair vs homography
rem = [q for q in prim if q["truth"] == "REMOVED"]


def why(q):
    if not q["gate"]:
        return "gate failed" + ("" if q["crop"] else " and crop withheld")
    if not q["crop"]:
        return "crop withheld (gate passed)"
    return f"score below threshold ({q['score']})"


removals = dict(
    pair_by_state=dict(Counter(q["state"] for q in rem if q["pair"] == "REMOVED")),
    homography_by_state=dict(Counter(q["state"] for q in rem if q["baseline_200"] == "REMOVED")),
    pair_only=[dict(id=q["id"], state=q["state"], stop=q["stop"], engine=q["engine"], layout=q["layout"],
                    homography=q["baseline_200"]) for q in rem if q["pair"] == "REMOVED" and q["baseline_200"] != "REMOVED"],
    homography_only=[dict(id=q["id"], state=q["state"], stop=q["stop"], engine=q["engine"], layout=q["layout"],
                          why_pair_missed=why(q), score=q["score"]) for q in rem
                     if q["baseline_200"] == "REMOVED" and q["pair"] != "REMOVED"],
    pair_missed_reasons=dict(Counter(why(q) for q in rem if q["pair"] != "REMOVED")),
)
removals["homography_only_reasons"] = dict(Counter(x["why_pair_missed"] for x in removals["homography_only"]))

# Replication-set false deletions and reader false deletions
repl_fd = [dict(id=q["id"], engine=q["engine"], layout=q["layout"], stop=q["stop"], state=q["state"], score=q["score"],
                raw_p=repr(q["raw_p"]), gate=q["gate"], original_id=q["original_id"], original_stop=q["original_stop"],
                original_query_file_equal=q["original_query_file_equal"], rep=q["rep"])
           for q in Q if q["truth"] == "PRESENT" and q["pair"] == "REMOVED"]
reader_fd_primary = [dict(id=q["id"], state=q["state"], treatment=q["treatment"], engine=q["engine"], score=q["score"],
                          gate=q["gate"], visible_fraction=q["visible_fraction"])
                     for q in prim if q["truth"] == "PRESENT" and q["reader"] == "REMOVED"]

# ---- plumbing: MuJoCo oblique queries vs 20 Nov main-panel scores
main_alias = json.loads((NOV / "aliases-main.json").read_text())
main_place = json.loads((NOV / "probabilities-main-place.json").read_text())["rows"]
main_anch = json.loads((NOV / "pi3_anchor_cmpe_main.json").read_text())
plumb = []
for q in Q:
    if q["set"] == "replication" and q["engine"] == "mujoco":
        mrep = main_alias[q["original_id"]]
        old = main_place.get(mrep)
        plumb.append(dict(id=q["id"], original_id=q["original_id"], main_rep=mrep,
                          new_score=q["score"], old_score=round(old["p"][1], 5) if old else None,
                          new_raw=q["raw_p"], old_raw=old["p"][1] if old else None,
                          anchors_equal=anchors[q["rep"]] == main_anch[mrep],
                          equal_rounded=q["score"] == (round(old["p"][1], 5) if old else None),
                          equal_raw=(q["raw_p"] == (old["p"][1] if old else None))))
plumbing = dict(n=len(plumb), equal_rounded=sum(p["equal_rounded"] for p in plumb), equal_raw=sum(p["equal_raw"] for p in plumb),
                anchors_equal=sum(p["anchors_equal"] for p in plumb), with_crop=sum(p["new_score"] is not None for p in plumb),
                mismatches=[p for p in plumb if not (p["equal_rounded"] and p["anchors_equal"])])

out = dict(checks=checks, all_checks_ok=all(c["ok"] for c in checks), threshold=THRESH, band=band, counts=counts,
           bootstrap=boot, top5_retained_gate_crop_primary=top5, hidden_gate_passed=hidden_gate,
           hidden_reader_removed=hidden_reader, hidden_visibility=vis, removals_primary=removals,
           pair_false_deletions=repl_fd, reader_false_deletions_primary=reader_fd_primary,
           identical_pairs=IP, plumbing=plumbing, plumbing_rows=plumb,
           max_retained_score_pair_saw={s: max((q["score"] for q in Q if q["set"] == s and q["truth"] == "PRESENT"
                                                and q["gate"] and q["crop"]), default=None)
                                        for s in ("primary", "replication")})
(RUN / "recount/recount.json").write_text(json.dumps(out, indent=1) + "\n")
with (RUN / "recount/recount-queries.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(Q[0]))
    w.writeheader()
    w.writerows(Q)
for c in checks:
    print("OK  " if c["ok"] else "FAIL", c["check"], c["detail"])
for k in ("primary", "primary/leveled", "primary/frontal", "primary/isaac", "primary/mujoco", "replication", "all"):
    c = counts[k]
    print(k, {s: c[s] for s in SYS}, "gate", c["gate_pass_removed_retained"], "hidden", c["hidden"], "ident", c["identical"])
print("band", band, "boot", boot)
print("top5", top5)
print("vis", vis)
print("plumbing", {k: v for k, v in plumbing.items() if k != "mismatches"}, plumbing["mismatches"][:3])
print("max retained seen", out["max_retained_score_pair_saw"])
