"""Score the gate and reader pair on the corridor and workshop panels.

The rule is frozen in PROTOCOL.md (sha256 checked below). This file only counts.
Use only the Python standard library.

Rule (PROTOCOL.md and runs/2026-11-20-still-verifier/evaluate.py lines 47 and 181-185):
  place       = round(P(changed), 5) from the STILL place pass, or None when Pi3 withheld the crop
  still_place = REMOVED when place is not None and place >= threshold,
                UNKNOWN when place is None, otherwise NO_DELETE
  gate_pass   = the vggt_qwen row of the decision table has an empty `failure` field
  pair        = REMOVED when gate_pass and still_place == REMOVED, otherwise NO_DELETE
"""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

PROTOCOL_SHA256 = "14f574b5972f771a5d7951d457aedc007a1218c4fa609cd4d680b7f83eecd662"
THRESHOLD = 0.00071          # PROTOCOL.md rule 2
PI3_MIN = 0.3                # PROTOCOL.md rule 2 (build_crops.PI3_MIN)
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261202
SAVED = ("baseline_200", "geometry", "vggt_qwen")
SYSTEMS = ("pair", "still_place_no_gate") + SAVED

# Band constants of PROTOCOL.md "Reading of the result".
REPEAT_MAX_FALSE = 1
REPEAT_MIN_DETECTED = 126
NOT_REPEAT_CORRIDOR_FALSE = 10
NOT_REPEAT_WORKSHOP_FALSE = 6

# Reference counts on record (PROTOCOL.md table and the task brief).
REFERENCE = {
    "baseline_200": dict(detected=126, false=5, corridor_false=5, workshop_false=0),
    "geometry": dict(detected=120, false=9, corridor_false=1, workshop_false=8),
    "vggt_qwen": dict(detected=133, false=16, corridor_false=10, workshop_false=6),
}
REFERENCE_GATE = dict(passed=235, removed=133, retained=102)

REAL_PANELS = {
    "corridor": dict(
        decisions=REPO / "notes/figures/2026-11-18-corridor-transfer/decisions.csv",
        pairs=REPO / "notes/figures/2026-11-18-corridor-transfer/pairs.csv",
        pair_flag="complete_input_equal", layout_col="arrangement", view_col="stop",
        decisions_sha256_prefix="a2158b63d9ff98d2", queries=192, distinct=168, identical=24),
    "workshop": dict(
        decisions=REPO / "notes/figures/2026-11-18-workshop-clearance/decisions.csv",
        pairs=REPO / "notes/figures/2026-11-18-workshop-clearance/pairs.csv",
        pair_flag="exact", layout_col="layout", view_col="view",
        decisions_sha256_prefix="f4c3aa88e237f174", queries=320, distinct=280, identical=40),
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("x", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


# --------------------------------------------------------------------------- rule

def place_score(prob_row):
    """round(P(changed), 5). Word order of infer.py is same, changed, unseen."""
    return round(prob_row["p"][1], 5)


def crop_expected(anchor):
    """Mirror of infer.place_items: the crop exists when registration gave a valid box and enough visible share."""
    frame, box, visible = anchor
    if frame is None or visible < PI3_MIN or box is None or box[2] <= box[0] or box[3] <= box[1]:
        return False
    return True


def still_place_answer(place, threshold=THRESHOLD):
    if place is None:
        return "UNKNOWN"
    return "REMOVED" if place >= threshold else "NO_DELETE"


def pair_answer(gate_pass, still_place):
    return "REMOVED" if gate_pass and still_place == "REMOVED" else "NO_DELETE"


# --------------------------------------------------------------------------- loading

def load_panel(name, spec, aliases, anchors, place_probs, threshold=THRESHOLD):
    """Join the decision table with the aliases, anchors and place scores. Return query rows in id order."""
    table = read_csv(spec["decisions"])
    by_id = defaultdict(dict)
    for r in table:
        if r["method"] in by_id[r["id"]]:
            raise ValueError(f"Duplicate row for {r['id']} {r['method']}")
        by_id[r["id"]][r["method"]] = r
    for uid, methods in by_id.items():
        if set(methods) != set(SAVED):
            raise ValueError(f"Query {uid} lacks one of the three saved systems")
    if set(by_id) != set(aliases):
        raise ValueError(f"{name}: decision-table ids differ from the alias file")
    reps = set(aliases.values())
    if set(anchors) != reps:
        raise ValueError(f"{name}: anchor inventory differs from the distinct inputs")
    expected_crops = {rep for rep in reps if crop_expected(anchors[rep])}
    if set(place_probs) != expected_crops:
        raise ValueError(f"{name}: place scores do not match the Pi3 crop inventory")
    rows = []
    for uid in sorted(by_id):
        m = by_id[uid]
        truths = {m[s]["truth"] for s in SAVED}
        if len(truths) != 1 or truths - {"REMOVED", "PRESENT"}:
            raise ValueError(f"Inconsistent truth for {uid}")
        gate_row = m["vggt_qwen"]
        rep = aliases[uid]
        frame, box, visible = anchors[rep]
        score = place_score(place_probs[rep]) if rep in place_probs else None
        sp = still_place_answer(score, threshold)
        if gate_row["failure"] not in ("", "registration_gate"):
            raise ValueError(f"Unexpected gate failure value for {uid}")
        gate = gate_row["failure"] == ""
        rows.append(dict(
            panel=name, engine=gate_row["engine"], layout=gate_row[spec["layout_col"]],
            view=gate_row[spec["view_col"]], state=gate_row["state"], truth=gate_row["truth"], id=uid,
            representative=rep, gate_pass=gate, gate_failure=gate_row["failure"],
            valid_fraction=gate_row["valid_fraction"], pi3_frame=frame, pi3_visible_share=visible,
            crop_withheld=score is None, place_score=score, still_place=sp,
            pair=pair_answer(gate, sp),
            baseline_200=m["baseline_200"]["answer"], geometry=m["geometry"]["answer"],
            vggt_qwen=gate_row["answer"], identical_pair=False))
    return rows


def load_identical_pairs(name, spec, rows, aliases):
    """Return identical pairs with the fixed expected relation to the alias file."""
    seen = {}
    for r in read_csv(spec["pairs"]):
        if r[spec["pair_flag"]] == "True":
            seen[(r["present_id"], r["removed_id"])] = r
    index = {r["id"]: r for r in rows}
    pairs = []
    for (present, removed), r in sorted(seen.items()):
        if r["engine"] != "mujoco":
            raise ValueError("Identical pair outside MuJoCo")
        if aliases[present] != aliases[removed]:
            raise ValueError(f"Identical pair {present}/{removed} has different distinct inputs")
        if index[present]["truth"] != "PRESENT" or index[removed]["truth"] != "REMOVED":
            raise ValueError("Identical pair with unexpected truth")
        pairs.append((present, removed))
    # The alias groups must be exactly the identical pairs.
    groups = defaultdict(list)
    for uid, rep in aliases.items():
        groups[rep].append(uid)
    multi = {tuple(sorted(g)) for g in groups.values() if len(g) > 1}
    if multi != {tuple(sorted(p)) for p in pairs}:
        raise ValueError(f"{name}: alias groups differ from the identical-pair file")
    for p in pairs:
        for uid in p:
            index[uid]["identical_pair"] = True
    return pairs


# --------------------------------------------------------------------------- counting

def answer_of(row, system):
    if system == "pair":
        return row["pair"]
    if system == "still_place_no_gate":
        return row["still_place"]
    return row[system]


def count_group(rows, system):
    removed = [r for r in rows if r["truth"] == "REMOVED"]
    retained = [r for r in rows if r["truth"] == "PRESENT"]
    hits = sum(answer_of(r, system) == "REMOVED" for r in removed)
    false = sum(answer_of(r, system) == "REMOVED" for r in retained)
    return dict(n=len(rows), removed=len(removed), retained=len(retained), detected_removals=hits,
                missed_removals=len(removed) - hits, false_deletions=false,
                non_deleting_answers=sum(answer_of(r, system) != "REMOVED" for r in rows),
                unknown_answers=sum(answer_of(r, system) == "UNKNOWN" for r in rows))


def count_table(rows):
    groups = [("pooled", "all", rows)]
    for key, label in (("panel", "panel"), ("engine", "simulator"), ("layout", "layout")):
        for value in sorted({r[key] for r in rows}):
            groups.append((label, value, [r for r in rows if r[key] == value]))
    for panel in sorted({r["panel"] for r in rows}):
        for engine in sorted({r["engine"] for r in rows}):
            sub = [r for r in rows if r["panel"] == panel and r["engine"] == engine]
            if sub:
                groups.append(("panel_x_simulator", f"{panel}_{engine}", sub))
    out = []
    for group_type, group, sub in groups:
        for system in SYSTEMS:
            out.append(dict(group_type=group_type, group=group, system=system, **count_group(sub, system)))
    return out


def reading_band(pooled, corridor_false, workshop_false, identical_removed_any):
    """PROTOCOL.md bands, in the order written. Repeats and Does-not-repeat cannot both hold."""
    repeats = (pooled["false_deletions"] <= REPEAT_MAX_FALSE and identical_removed_any == 0
               and pooled["detected_removals"] >= REPEAT_MIN_DETECTED)
    not_repeats = corridor_false >= NOT_REPEAT_CORRIDOR_FALSE or workshop_false >= NOT_REPEAT_WORKSHOP_FALSE
    if repeats and not_repeats:
        raise ValueError("Bands overlap, which the protocol thresholds exclude")
    return "repeats" if repeats else "does_not_repeat" if not_repeats else "partly_repeats"


def percentile(sorted_values, q):
    rank = (len(sorted_values) - 1) * q
    lo = int(rank // 1)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (rank - lo) * (sorted_values[hi] - sorted_values[lo])


def layout_bootstrap(rows, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Resample whole layouts. Statistic: pair false deletions minus vggt_qwen false deletions."""
    per_layout = defaultdict(int)
    retained_per_layout = defaultdict(int)
    for r in rows:
        if r["truth"] == "PRESENT":
            retained_per_layout[r["layout"]] += 1
            per_layout[r["layout"]] += int(r["pair"] == "REMOVED") - int(r["vggt_qwen"] == "REMOVED")
    layouts = sorted(retained_per_layout)
    rng = random.Random(seed)
    stats = []
    for _ in range(draws):
        sample = rng.choices(layouts, k=len(layouts))
        stats.append(sum(per_layout[k] for k in sample))
    stats.sort()
    return dict(
        label="descriptive", statistic="pair false deletions minus vggt_qwen false deletions (counts)",
        unit="layout", layouts=len(layouts), draws=draws, seed=seed,
        point_estimate=sum(per_layout.values()), per_layout=dict(sorted(per_layout.items())),
        retained_per_layout=dict(sorted(retained_per_layout.items())),
        p2_5=percentile(stats, 0.025), p97_5=percentile(stats, 0.975))


# --------------------------------------------------------------------------- reference checks

def check_reference(rows):
    """Assert the saved-system counts on record. Uses saved answers only."""
    for system, ref in REFERENCE.items():
        pooled = count_group(rows, system)
        by_panel = {p: count_group([r for r in rows if r["panel"] == p], system) for p in ("corridor", "workshop")}
        got = dict(detected=pooled["detected_removals"], false=pooled["false_deletions"],
                   corridor_false=by_panel["corridor"]["false_deletions"],
                   workshop_false=by_panel["workshop"]["false_deletions"])
        assert got == ref, f"{system}: reference counts {ref} differ from recount {got}"
    gate = [r for r in rows if r["gate_pass"]]
    got = dict(passed=len(gate), removed=sum(r["truth"] == "REMOVED" for r in gate),
               retained=sum(r["truth"] == "PRESENT" for r in gate))
    assert got == REFERENCE_GATE, f"gate counts {REFERENCE_GATE} differ from recount {got}"
    assert sum(r["truth"] == "REMOVED" for r in rows) == 256 and sum(r["truth"] == "PRESENT" for r in rows) == 256


# --------------------------------------------------------------------------- pipeline

def validate_probability_file(path, panel, settings_sha256, expected_ids_count, anchors_path=None, items_path=None):
    raw = json.loads(Path(path).read_text())
    b = raw["binding"]
    if (b["mode"], b["split"], b["settings_sha256"]) != ("place", panel, settings_sha256):
        raise ValueError(f"Incorrect probability-file binding for {panel}")
    if anchors_path is not None and b["anchor_sha256"] != digest(anchors_path):
        raise ValueError(f"Probabilities of {panel} used a different anchor file")
    if items_path is not None and b["items_sha256"] != digest(items_path):
        raise ValueError(f"Probabilities of {panel} used a different manifest")
    if len(raw["rows"]) != b["count"] or b["count"] != expected_ids_count:
        raise ValueError(f"Unexpected number of place scores for {panel}")
    return raw["rows"]


def evaluate(panels, outputs, settings_json, thresholds_json, protocol, out_dir, strict=True,
             write=True, draws=BOOTSTRAP_DRAWS):
    protocol_sha = digest(protocol)
    if protocol_sha != PROTOCOL_SHA256:
        raise ValueError(f"PROTOCOL.md digest {protocol_sha} differs from the frozen digest")
    thresholds = json.loads(Path(thresholds_json).read_text())
    threshold = thresholds["place"]["threshold"]
    if threshold != THRESHOLD:
        raise ValueError("The place threshold differs from PROTOCOL.md")
    settings_sha = digest(settings_json)
    if thresholds["settings_sha256"] != settings_sha:
        raise ValueError("thresholds.json does not belong to settings.json")

    rows, pairs_by_panel, inputs = [], {}, {"protocol": protocol_sha, "thresholds": digest(thresholds_json),
                                           "settings": settings_sha}
    for name, spec in panels.items():
        aliases_path = Path(outputs["aliases"][name])
        anchors_path = Path(outputs["anchors"][name])
        probs_path = Path(outputs["probabilities"][name])
        aliases = json.loads(aliases_path.read_text())
        anchors = json.loads(anchors_path.read_text())
        reps = set(aliases.values())
        crops = sum(crop_expected(anchors[r]) for r in reps if r in anchors)
        items_path = outputs.get("items", {}).get(name)
        place_probs = validate_probability_file(probs_path, name, settings_sha, crops, anchors_path, items_path)
        if strict:
            if digest(spec["decisions"])[:16] != spec["decisions_sha256_prefix"]:
                raise ValueError(f"Decision table digest differs from PROTOCOL.md for {name}")
            if len(aliases) != spec["queries"] or len(reps) != spec["distinct"]:
                raise ValueError(f"Unexpected number of queries for {name}")
        panel_rows = load_panel(name, spec, aliases, anchors, place_probs, threshold)
        pairs = load_identical_pairs(name, spec, panel_rows, aliases)
        if strict and len(pairs) != spec["identical"]:
            raise ValueError(f"Unexpected number of identical pairs for {name}")
        rows.extend(panel_rows)
        pairs_by_panel[name] = pairs
        for label, path in (("decisions", spec["decisions"]), ("pairs", spec["pairs"]), ("aliases", aliases_path),
                            ("anchors", anchors_path), ("probabilities_place", probs_path)):
            inputs[f"{name}_{label}"] = digest(path)
    if strict:
        if len(rows) != 512 or sum(r["identical_pair"] for r in rows) != 128:
            raise ValueError("Unexpected number of queries or identical-pair members")
        check_reference(rows)

    index = {r["id"]: r for r in rows}
    ident = []
    for name, pairs in pairs_by_panel.items():
        for present, removed in pairs:
            p, q = index[present], index[removed]
            if p["representative"] != q["representative"] or p["still_place"] != q["still_place"]:
                raise ValueError("Twins have different STILL answers")
            ident.append(dict(
                panel=name, engine=p["engine"], layout=p["layout"], present_id=present, removed_id=removed,
                place_score=p["place_score"], still_place_present_twin=p["still_place"],
                still_place_removed_twin=q["still_place"], gate_pass_present_twin=p["gate_pass"],
                gate_pass_removed_twin=q["gate_pass"], pair_present_twin=p["pair"], pair_removed_twin=q["pair"],
                pair_any_twin_removed=p["pair"] == "REMOVED" or q["pair"] == "REMOVED",
                pair_both_twins_removed=p["pair"] == "REMOVED" and q["pair"] == "REMOVED",
                still_place_any_twin_removed=p["still_place"] == "REMOVED" or q["still_place"] == "REMOVED"))

    counts = count_table(rows)
    pooled = count_group(rows, "pair")
    by_panel = {p: count_group([r for r in rows if r["panel"] == p], "pair") for p in panels}
    by_engine = {e: count_group([r for r in rows if r["engine"] == e], "pair")
                 for e in sorted({r["engine"] for r in rows})}
    ident_any = sum(i["pair_any_twin_removed"] for i in ident)
    band = reading_band(pooled, by_panel.get("corridor", {}).get("false_deletions", 0),
                        by_panel.get("workshop", {}).get("false_deletions", 0), ident_any)
    false_rows = [r for r in rows if r["truth"] == "PRESENT" and r["pair"] == "REMOVED"]
    layouts_false = sorted({r["layout"] for r in false_rows})
    gate_rows = [r for r in rows if r["gate_pass"]]
    summary = dict(
        protocol_sha256=PROTOCOL_SHA256, place_threshold=threshold, pi3_minimum_visible_share=PI3_MIN,
        pooled_pair=pooled, per_panel_pair=by_panel, per_simulator_pair=by_engine,
        per_panel_simulator_pair={f"{p}_{e}": count_group([r for r in rows if r["panel"] == p and r["engine"] == e],
                                                         "pair")
                                  for p in panels for e in by_engine
                                  if any(r["panel"] == p and r["engine"] == e for r in rows)},
        identical_pairs=dict(
            total=len(ident), with_removed_answer_on_any_twin=ident_any,
            with_removed_answer_on_both_twins=sum(i["pair_both_twins_removed"] for i in ident),
            still_place_removed_on_any_twin=sum(i["still_place_any_twin_removed"] for i in ident),
            per_panel={p: dict(total=sum(i["panel"] == p for i in ident),
                               pair_any_twin_removed=sum(i["panel"] == p and i["pair_any_twin_removed"] for i in ident))
                       for p in panels}),
        reading_band=band,
        reading_band_rule=dict(repeats=f"false deletions <= {REPEAT_MAX_FALSE}, no REMOVED on any identical twin, "
                                       f"removals detected >= {REPEAT_MIN_DETECTED}",
                               does_not_repeat=f"corridor false deletions >= {NOT_REPEAT_CORRIDOR_FALSE} or "
                                               f"workshop false deletions >= {NOT_REPEAT_WORKSHOP_FALSE}",
                               partly_repeats="every other result"),
        layouts_with_pair_false_deletion=len(layouts_false), layouts_listed=layouts_false,
        pair_false_deletions_by_layout={l: sum(r["layout"] == l for r in false_rows) for l in layouts_false},
        bootstrap=layout_bootstrap(rows, draws=draws),
        still_place_no_gate=count_group(rows, "still_place_no_gate"),
        saved_systems={s: count_group(rows, s) for s in SAVED},
        pi3_crop_withheld_queries=sum(r["crop_withheld"] for r in rows),
        pi3_crop_withheld_distinct_inputs=len({r["representative"] for r in rows if r["crop_withheld"]}),
        gate_passed_queries=len(gate_rows),
        gate_passed_without_crop=sum(r["crop_withheld"] for r in gate_rows),
        pair_false_deletions=[{k: r[k] for k in ("panel", "engine", "layout", "view", "state", "id", "place_score",
                                                 "valid_fraction", "pi3_visible_share", "identical_pair")}
                              for r in false_rows],
        input_sha256=inputs)
    if write:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        decision_rows = [dict(r) for r in rows]
        write_csv(out_dir / "pair-decisions.csv", decision_rows)
        write_csv(out_dir / "counts.csv", counts)
        write_csv(out_dir / "identical-pairs.csv", ident)
        with (out_dir / "summary.json").open("x") as stream:
            stream.write(json.dumps(summary, indent=2) + "\n")
    return rows, counts, ident, summary


def main():
    run = HERE
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", type=Path, default=run / "outputs",
                    help="folder with pi3_anchor_cmpe_<panel>.json and probabilities-<panel>-place.json")
    ap.add_argument("--aliases", type=Path, default=run / "manifests", help="folder with aliases-<panel>.json")
    ap.add_argument("--out", type=Path, default=run)
    args = ap.parse_args()
    outputs = dict(
        aliases={p: args.aliases / f"aliases-{p}.json" for p in REAL_PANELS},
        items={p: args.aliases / f"items_cmpe_{p}.jsonl" for p in REAL_PANELS},
        anchors={p: args.outputs / f"pi3_anchor_cmpe_{p}.json" for p in REAL_PANELS},
        probabilities={p: args.outputs / f"probabilities-{p}-place.json" for p in REAL_PANELS})
    _, _, _, summary = evaluate(
        REAL_PANELS, outputs, REPO / "runs/2026-11-20-still-verifier/settings.json",
        REPO / "runs/2026-11-20-still-verifier/thresholds.json", run / "PROTOCOL.md", args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
