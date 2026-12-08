"""Independent recount of the gated STILL check (2026-12-02) from raw files only.

Written by the verifier without reading evaluate_pair.py or any of its outputs.
Run from the repository root: python3 -I runs/2026-12-02-gated-still-check/recount/recount.py
"""
import csv
import hashlib
import json
import random
import struct
from collections import Counter, defaultdict
from pathlib import Path

R = Path(__file__).resolve().parents[3]
RUN = R / "runs/2026-12-02-gated-still-check"
THRESH = 0.00071
PI3_MIN = 0.3

PANELS = {
    "corridor": dict(
        cases=R / "runs/2026-11-18-corridor-transfer-v1/scoring/fresh-packet/cases.json",
        decisions=R / "notes/figures/2026-11-18-corridor-transfer/decisions.csv",
        pairs=R / "notes/figures/2026-11-18-corridor-transfer/pairs.csv",
        pair_flag="complete_input_equal", layout_col="arrangement", view_col="stop"),
    "workshop": dict(
        cases=R / "runs/2026-11-18-workshop-clearance-v2/scoring/fresh-packet/cases.json",
        decisions=R / "notes/figures/2026-11-18-workshop-clearance/decisions.csv",
        pairs=R / "notes/figures/2026-11-18-workshop-clearance/pairs.csv",
        pair_flag="exact", layout_col="layout", view_col="view"),
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def png_size(p):
    with open(p, "rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", head[16:24])


def truthy(v):
    return v.strip() in ("True", "true", "1")


checks = []  # (name, ok, detail)


def check(name, ok, detail=""):
    checks.append(dict(check=name, ok=bool(ok), detail=detail))


queries = []
aliases_mine = {}
for panel, cfg in PANELS.items():
    cases = json.loads(cfg["cases"].read_text())
    pdir = cfg["cases"].parent
    # Image sizes and hashes (local copies of the packets)
    sizes = Counter()
    hash_bad = 0
    for c in cases:
        for role in ("reference", "query"):
            f = pdir / c[role]
            sizes[png_size(f)] += 1
            if sha(f) != c[role + "_sha256"]:
                hash_bad += 1
    check(f"{panel}: local packet image sha256 equals cases.json", hash_bad == 0, f"mismatches={hash_bad}")
    check(f"{panel}: all images 1200x675", set(sizes) == {(1200, 675)}, str(dict(sizes)))
    # My own alias map, using prepare.py line 28 conversion
    reps = {}
    amap = {}
    raw_reps = {}
    raw_amap = {}
    boxes = {}
    for c in sorted(cases, key=lambda r: r["id"]):
        box = [round(v * 1000 / d) for v, d in zip(c["box_xyxy"], (1200, 675, 1200, 675))]
        boxes[c["id"]] = box
        key = (c["reference_sha256"], c["query_sha256"], tuple(box))
        amap[c["id"]] = reps.setdefault(key, c["id"])
        rkey = (c["reference_sha256"], c["query_sha256"], tuple(c["box_xyxy"]))
        raw_amap[c["id"]] = raw_reps.setdefault(rkey, c["id"])
    check(f"{panel}: alias grouping same with raw pixel box", raw_amap == amap)
    theirs = json.loads((RUN / f"manifests/aliases-{panel}.json").read_text())
    check(f"{panel}: my alias map equals aliases-{panel}.json", theirs == amap,
          f"mine distinct={len(set(amap.values()))}, theirs distinct={len(set(theirs.values()))}, "
          f"diff ids={[k for k in set(amap)|set(theirs) if amap.get(k)!=theirs.get(k)][:5]}")
    aliases_mine[panel] = amap
    # Manifest check (rows equal my own construction)
    items = [json.loads(l) for l in (RUN / f"manifests/items_cmpe_{panel}.jsonl").read_text().splitlines()]
    item_ids = [i["id"] for i in items]
    check(f"{panel}: manifest ids = my representatives", sorted(item_ids) == sorted(set(amap.values())),
          f"manifest rows={len(items)}, my distinct={len(set(amap.values()))}")
    box_bad = [i["id"] for i in items if i["query"]["bbox_2d"] != boxes[i["id"]]]
    check(f"{panel}: manifest boxes equal prepare.py conversion", not box_bad, str(box_bad[:5]))
    # Raw outputs
    anchors = json.loads((RUN / f"outputs/pi3_anchor_cmpe_{panel}.json").read_text())
    check(f"{panel}: anchor keys = representatives", set(anchors) == set(amap.values()),
          f"anchors={len(anchors)}")
    prob = json.loads((RUN / f"outputs/probabilities-{panel}-place.json").read_text())
    rows = prob["rows"]
    check(f"{panel}: probability binding count = rows", prob["binding"]["count"] == len(rows),
          f"count={prob['binding']['count']} rows={len(rows)}")
    crop_ok = {}
    for rep, (frame, box, vis) in anchors.items():
        crop_ok[rep] = (frame is not None and vis >= PI3_MIN and box is not None
                        and box[2] > box[0] and box[3] > box[1])
    with_crop = {k for k, v in crop_ok.items() if v}
    check(f"{panel}: place rows exactly the reps with a valid crop", set(rows) == with_crop,
          f"rows={len(rows)} valid crops={len(with_crop)} extra={sorted(set(rows)-with_crop)[:3]} "
          f"missing={sorted(with_crop-set(rows))[:3]}")
    for r in rows.values():
        if abs(sum(r["p"]) - 1) > 1e-5:
            check(f"{panel}: probability normalized", False, str(r))
    # Decision table
    dec = list(csv.DictReader(cfg["decisions"].open(newline="")))
    by_id = defaultdict(dict)
    for d in dec:
        by_id[d["id"]][d["method"]] = d
    check(f"{panel}: decision ids = case ids", set(by_id) == {c["id"] for c in cases}, f"{len(by_id)}")
    check(f"{panel}: 3 methods per id", all(set(v) == {"baseline_200", "geometry", "vggt_qwen"} for v in by_id.values()))
    incons = [i for i, v in by_id.items()
              if len({(m["truth"], m["engine"], m[cfg["layout_col"]], m["state"]) for m in v.values()}) != 1]
    check(f"{panel}: truth/engine/layout/state consistent across 3 rows", not incons, str(incons[:3]))
    state_truth_bad = [i for i, v in by_id.items()
                       if v["vggt_qwen"]["state"].split("_")[-1].upper().replace("PRESENT", "PRESENT")
                       != v["vggt_qwen"]["truth"]]
    check(f"{panel}: state suffix agrees with truth", not state_truth_bad, str(state_truth_bad[:3]))
    for uid, v in by_id.items():
        q = v["vggt_qwen"]
        rep = amap[uid]
        has_crop = crop_ok[rep]
        score = round(rows[rep]["p"][1], 5) if has_crop else None
        raw_p = rows[rep]["p"][1] if has_crop else None
        gate = q["failure"] == ""
        place_removed = score is not None and score >= THRESH
        queries.append(dict(
            id=uid, rep=rep, panel=panel, engine=q["engine"], layout=q[cfg["layout_col"]],
            view=q[cfg["view_col"]], state=q["state"], truth=q["truth"], gate=gate,
            gate_failure=q["failure"], crop=has_crop, visible=anchors[rep][2], score=score, raw_p=raw_p,
            still_place="REMOVED" if place_removed else ("NO_DELETE" if has_crop else "UNKNOWN"),
            pair="REMOVED" if (gate and place_removed) else "NO_DELETE",
            baseline_200=v["baseline_200"]["answer"], geometry=v["geometry"]["answer"],
            vggt_qwen=q["answer"]))

Q = {q["id"]: q for q in queries}

# Identical pairs
identical = []
for panel, cfg in PANELS.items():
    seen = {}
    for p in csv.DictReader(cfg["pairs"].open(newline="")):
        key = (p["present_id"], p["removed_id"])
        flag = truthy(p[cfg["pair_flag"]])
        if key in seen and seen[key]["flag"] != flag:
            check(f"{panel}: pair flag consistent across methods", False, str(key))
        seen[key] = dict(flag=flag, engine=p["engine"])
    for (a, b), v in sorted(seen.items()):
        if v["flag"]:
            qa, qb = Q[a], Q[b]
            identical.append(dict(
                panel=panel, engine=v["engine"], present_id=a, removed_id=b, same_rep=qa["rep"] == qb["rep"],
                present_pair=qa["pair"], removed_pair=qb["pair"],
                present_crop=qa["crop"], removed_crop=qb["crop"],
                present_gate=qa["gate"], removed_gate=qb["gate"],
                present_still=qa["still_place"], removed_still=qb["still_place"],
                any_removed=qa["pair"] == "REMOVED" or qb["pair"] == "REMOVED",
                any_still_removed=qa["still_place"] == "REMOVED" or qb["still_place"] == "REMOVED",
                both_withheld=(not qa["crop"]) and (not qb["crop"])))


def tally(sel):
    rem = [q for q in sel if q["truth"] == "REMOVED"]
    ret = [q for q in sel if q["truth"] == "PRESENT"]
    out = dict(n=len(sel), removed=len(rem), retained=len(ret))
    for sysname, f in (("pair", lambda q: q["pair"] == "REMOVED"),
                       ("still_place_nogate", lambda q: q["still_place"] == "REMOVED"),
                       ("baseline_200", lambda q: q["baseline_200"] == "REMOVED"),
                       ("geometry", lambda q: q["geometry"] == "REMOVED"),
                       ("vggt_qwen", lambda q: q["vggt_qwen"] == "REMOVED")):
        out[sysname] = dict(detected=sum(map(f, rem)), false_deletions=sum(map(f, ret)))
    out["gate_pass"] = dict(removed=sum(q["gate"] for q in rem), retained=sum(q["gate"] for q in ret))
    out["no_crop_queries"] = sum(not q["crop"] for q in sel)
    reps = {q["rep"] for q in sel}
    out["distinct_inputs"] = len(reps)
    out["no_crop_distinct_inputs"] = len({q["rep"] for q in sel if not q["crop"]})
    out["gate_pass_no_crop"] = sum(q["gate"] and not q["crop"] for q in sel)
    out["gate_pass_retained_with_crop"] = sum(q["gate"] and q["crop"] for q in ret)
    out["gate_pass_removed_with_crop"] = sum(q["gate"] and q["crop"] for q in rem)
    out["gate_fail_with_crop"] = sum((not q["gate"]) and q["crop"] for q in sel)
    sel_id = [i for i in identical if any(Q[i["present_id"]] is q for q in sel)]
    out["identical_pairs"] = len(sel_id)
    out["identical_pairs_any_pair_removed"] = sum(i["any_removed"] for i in sel_id)
    out["identical_pairs_any_still_removed"] = sum(i["any_still_removed"] for i in sel_id)
    out["identical_pairs_both_withheld"] = sum(i["both_withheld"] for i in sel_id)
    return out


counts = {"pooled": tally(queries)}
for panel in PANELS:
    counts[panel] = tally([q for q in queries if q["panel"] == panel])
for eng in ("isaac", "mujoco"):
    counts[eng] = tally([q for q in queries if q["engine"] == eng])
for panel in PANELS:
    for eng in ("isaac", "mujoco"):
        counts[f"{panel}/{eng}"] = tally([q for q in queries if q["panel"] == panel and q["engine"] == eng])
layouts = sorted({q["layout"] for q in queries})
for lay in layouts:
    counts[f"layout/{lay}"] = tally([q for q in queries if q["layout"] == lay])
    for panel in PANELS:
        counts[f"layout/{lay}/{panel}"] = tally([q for q in queries if q["layout"] == lay and q["panel"] == panel])

pooled = counts["pooled"]
fd = pooled["pair"]["false_deletions"]
det = pooled["pair"]["detected"]
idn = pooled["identical_pairs_any_pair_removed"]
if fd <= 1 and idn == 0 and det >= 126:
    band = "repeats"
elif counts["corridor"]["pair"]["false_deletions"] >= 10 or counts["workshop"]["pair"]["false_deletions"] >= 6:
    band = "does not repeat"
else:
    band = "partly repeats"

# Layout bootstrap: difference pair FD - vggt_qwen FD, pooled over both panels
per_layout = {lay: counts[f"layout/{lay}"]["pair"]["false_deletions"]
              - counts[f"layout/{lay}"]["vggt_qwen"]["false_deletions"] for lay in layouts}
rng = random.Random(20261202)
draws = sorted(sum(per_layout[rng.choice(layouts)] for _ in layouts) for _ in range(10000))
boot = dict(point=sum(per_layout.values()), per_layout=per_layout,
            p2_5=draws[int(0.025 * 10000)], p97_5=draws[int(0.975 * 10000) - 1],
            seed=20261202, draws=10000, unit="layout (8), pooled both panels")

retained_scored = sorted((q for q in queries if q["truth"] == "PRESENT" and q["score"] is not None),
                         key=lambda q: -q["raw_p"])
top10 = [dict(id=q["id"], panel=q["panel"], engine=q["engine"], layout=q["layout"], score=q["score"],
              raw_p=q["raw_p"], gate=q["gate"], pair=q["pair"]) for q in retained_scored[:10]]
gpr = [q for q in queries if q["truth"] == "REMOVED" and q["gate"]]
dist = dict(n=len(gpr), at_or_above=sum(q["score"] is not None and q["score"] >= THRESH for q in gpr),
            below=sum(q["score"] is not None and q["score"] < THRESH for q in gpr),
            no_crop=sum(q["score"] is None for q in gpr))
dist_panel = {p: dict(at_or_above=sum(q["score"] is not None and q["score"] >= THRESH for q in gpr if q["panel"] == p),
                      below=sum(q["score"] is not None and q["score"] < THRESH for q in gpr if q["panel"] == p),
                      no_crop=sum(q["score"] is None for q in gpr if q["panel"] == p)) for p in PANELS}
false_del = [dict(id=q["id"], panel=q["panel"], engine=q["engine"], layout=q["layout"], score=q["score"])
             for q in queries if q["truth"] == "PRESENT" and q["pair"] == "REMOVED"]
near = sorted((q for q in queries if q["score"] is not None and abs(q["score"] - THRESH) <= 0.0002),
              key=lambda q: q["score"])
near = [dict(id=q["id"], truth=q["truth"], score=q["score"], raw_p=q["raw_p"], gate=q["gate"]) for q in near]
gate_pass_no_crop = sorted({(q["panel"], q["truth"]) for q in queries if q["gate"] and not q["crop"]})
gpnc = Counter((q["panel"], q["truth"]) for q in queries if q["gate"] and not q["crop"])

out = dict(
    checks=checks, all_checks_ok=all(c["ok"] for c in checks), threshold=THRESH, pi3_min=PI3_MIN,
    band=band, counts=counts, bootstrap=boot, pair_false_deletions=false_del,
    top10_retained_place_scores=top10, gate_pass_removed_score_distribution=dist,
    gate_pass_removed_score_distribution_by_panel=dist_panel,
    gate_pass_no_crop_by_panel_truth={f"{a}/{b}": v for (a, b), v in gpnc.items()},
    scores_within_2e4_of_threshold=near,
    identical_pairs=identical,
    input_sha256={str(p.relative_to(R)): sha(p) for p in
                  [RUN / f"outputs/{n}" for n in ("pi3_anchor_cmpe_corridor.json", "pi3_anchor_cmpe_workshop.json",
                                                  "probabilities-corridor-place.json",
                                                  "probabilities-workshop-place.json")]
                  + [PANELS[p][k] for p in PANELS for k in ("cases", "decisions", "pairs")]},
)
(RUN / "recount/recount.json").write_text(json.dumps(out, indent=1) + "\n")
with (RUN / "recount/recount-queries.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(queries[0]))
    w.writeheader()
    w.writerows(sorted(queries, key=lambda q: (q["panel"], q["id"])))
for c in checks:
    print(("OK  " if c["ok"] else "FAIL"), c["check"], c["detail"])
print("band", band)
for k in ("pooled", "corridor", "workshop", "isaac", "mujoco"):
    c = counts[k]
    print(k, {s: (c[s]["detected"], c[s]["false_deletions"]) for s in
              ("pair", "still_place_nogate", "baseline_200", "geometry", "vggt_qwen")},
          "gate", c["gate_pass"], "nocrop", c["no_crop_queries"], c["no_crop_distinct_inputs"], "/",
          c["distinct_inputs"], "gpnc", c["gate_pass_no_crop"], "ident", c["identical_pairs"],
          c["identical_pairs_any_pair_removed"], c["identical_pairs_both_withheld"],
          "gp_ret_crop", c["gate_pass_retained_with_crop"], "gp_rem_crop", c["gate_pass_removed_with_crop"])
print("boot", boot)
print("top10", top10)
print("dist", dist, dist_panel)
print("fd", false_del)
print("near", near)
print("gpnc", dict(gpnc))
