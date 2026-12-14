"""Breakdown of crop availability and false deletions by state (clear vs placed occluder). Reads recount outputs."""
import csv, json
from collections import Counter
from pathlib import Path
H = Path(__file__).resolve().parent
q = list(csv.DictReader((H / "recount-queries.csv").open()))
rj = json.loads((H / "recount.json").read_text())
key = lambda r: f"{r['panel']}/{r['state']}"
out = dict(
    queries_by_state_crop={f"{k[0]}/crop={k[1]}": v for k, v in sorted(Counter((key(r), r["crop"]) for r in q).items())},
    gate_pass_by_state_crop={f"{k[0]}/crop={k[1]}": v for k, v in sorted(Counter((key(r), r["crop"]) for r in q if r["gate"] == "True").items())},
    vggt_qwen_false_deletions={f"{k[0]}/crop={k[1]}": v for k, v in sorted(Counter((key(r), r["crop"]) for r in q if r["truth"] == "PRESENT" and r["vggt_qwen"] == "REMOVED").items())},
    vggt_qwen_fd_still_scores=[(r["id"], r["panel"], r["state"], r["score"]) for r in q if r["truth"] == "PRESENT" and r["vggt_qwen"] == "REMOVED" and r["crop"] == "True"],
    geometry_false_deletions={f"{k[0]}/crop={k[1]}": v for k, v in sorted(Counter((key(r), r["crop"]) for r in q if r["truth"] == "PRESENT" and r["geometry"] == "REMOVED").items())},
    pair_detections_by_state=dict(Counter(key(r) for r in q if r["pair"] == "REMOVED")),
    vggt_qwen_detections_by_state=dict(Counter(key(r) for r in q if r["truth"] == "REMOVED" and r["vggt_qwen"] == "REMOVED")),
    identical_pairs_by_state_gate=dict(Counter(f"{p['panel']}/{q2['state']}/gate={p['present_gate']},{p['removed_gate']}" for p in rj["identical_pairs"] for q2 in [next(x for x in q if x['id'] == p['present_id'])])),
    removed_scored_below_threshold=[(r["id"], r["panel"], r["score"], r["gate"]) for r in q if r["truth"] == "REMOVED" and r["score"] and float(r["score"]) < 0.00071],
)
(H / "occlusion-breakdown.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
