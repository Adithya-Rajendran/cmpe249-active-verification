"""Score the gate and reader pair on the level-shelf panel (second declared check).

The rule is frozen in PROTOCOL.md (sha256 checked below). This file only counts.
Sets: primary = leveled (P2, P5) and frontal (P3) queries. replication = oblique (P1, P4) queries.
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

PROTOCOL_SHA256 = "5b371be72c05064196c15363c6e0a772179cd720924c644887857964d5548d3f"
THRESHOLD = 0.00071          # PROTOCOL.md rule 2
PI3_MIN = 0.3                # PROTOCOL.md rule 2 (build_crops.PI3_MIN)
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261202
TREATMENT = {"P1": "oblique", "P4": "oblique", "P2": "leveled", "P5": "leveled", "P3": "frontal"}
SET_OF = {"oblique": "replication", "leveled": "primary", "frontal": "primary"}
SAVED = ("baseline_200", "geometry", "vggt_qwen")
SYSTEMS = ("pair", "still_place_no_gate") + SAVED

# Band constants of PROTOCOL.md "Reading of the result" (primary set).
REPEAT_MAX_FALSE = 1
REPEAT_MIN_DETECTED = 53
NOT_REPEAT_FALSE = 8

# Reference counts on record (PROTOCOL.md). Detected removals, false deletions, false deletions with the blocker in place.
REFERENCE = {
    "primary": {
        "baseline_200": dict(detected=53, false=0, hidden_false=0),
        "geometry": dict(detected=52, false=3, hidden_false=0),
        "vggt_qwen": dict(detected=56, false=8, hidden_false=2),
    },
    "replication": {
        "baseline_200": dict(detected=37, false=1),
        "geometry": dict(detected=39, false=1),
        "vggt_qwen": dict(detected=44, false=12),
    },
}
REFERENCE_GATE = dict(passed=107, removed=57, retained=50)   # primary set
REFERENCE_HIDDEN_GATE_PASS = 5                                # of the 48 retained queries with the blocker in place
REFERENCE_REPLICATION_QWEN_TWINS = 4                          # replication pairs with REMOVED on both twins of vggt_qwen

REAL_PANELS = {
    "shelf": dict(
        decisions=REPO / "notes/figures/2026-11-18-level-shelf/decisions.csv",
        pairs=REPO / "notes/figures/2026-11-18-level-shelf/pairs.csv",
        pair_flag="complete_input_equal", layout_col="arrangement", view_col="stop",
        decisions_sha256_prefix="9e1d5701902ed369", queries=320, distinct=298, identical=22),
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
        treatment = TREATMENT[gate_row[spec["view_col"]]]
        rows.append(dict(
            panel=name, engine=gate_row["engine"], layout=gate_row[spec["layout_col"]],
            view=gate_row[spec["view_col"]], treatment=treatment, set=SET_OF[treatment],
            state=gate_row["state"], truth=gate_row["truth"], id=uid,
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
                unknown_answers=sum(answer_of(r, system) == "UNKNOWN" for r in rows),
                with_crop=sum(not r["crop_withheld"] for r in rows),
                gate_passed=sum(bool(r["gate_pass"]) for r in rows))


def is_hidden(r):
    """Retained target with the blocker in place."""
    return r["truth"] == "PRESENT" and r["state"].startswith("placed")


def groups_for(rows):
    """(group_type, group, rows) for one set of rows."""
    out = [("pooled", "all", rows)]
    for key, label in (("treatment", "treatment"), ("engine", "simulator"), ("layout", "layout")):
        for value in sorted({r[key] for r in rows}):
            out.append((label, value, [r for r in rows if r[key] == value]))
    for t in sorted({r["treatment"] for r in rows}):
        for e in sorted({r["engine"] for r in rows}):
            sub = [r for r in rows if r["treatment"] == t and r["engine"] == e]
            if sub:
                out.append(("treatment_x_simulator", f"{t}_{e}", sub))
    return out


def count_table(rows):
    """Counts per set (primary, replication, all), per group, per system. hidden_view_* rows hold the
    retained queries with the blocker in place (false_deletions there equal REMOVED answers)."""
    out = []
    for set_name in ("primary", "replication", "all"):
        sub = rows if set_name == "all" else [r for r in rows if r["set"] == set_name]
        for prefix, selection in (("", sub), ("hidden_view_", [r for r in sub if is_hidden(r)])):
            if not selection:
                continue
            for group_type, group, g in groups_for(selection):
                for system in SYSTEMS:
                    out.append(dict(set=set_name, group_type=prefix + group_type, group=group, system=system,
                                    **count_group(g, system)))
    return out


def reading_band(pooled, identical_removed_any):
    """PROTOCOL.md bands for the primary set, in the order written. Repeats and Does-not-repeat cannot both hold."""
    repeats = (pooled["false_deletions"] <= REPEAT_MAX_FALSE and identical_removed_any == 0
               and pooled["detected_removals"] >= REPEAT_MIN_DETECTED)
    not_repeats = pooled["false_deletions"] >= NOT_REPEAT_FALSE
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


def hidden_view_counts(rows):
    """Counts on the retained queries with the blocker in place."""
    h = [r for r in rows if is_hidden(r)]
    return dict(n=len(h), with_pi3_crop=sum(not r["crop_withheld"] for r in h),
                reader_removed_no_gate=sum(r["still_place"] == "REMOVED" for r in h),
                pair_removed=sum(r["pair"] == "REMOVED" for r in h),
                gate_passed=sum(bool(r["gate_pass"]) for r in h))


def highest_retained_seen(rows):
    """Highest STILL place score on a retained object that the pair saw (gate passed, Pi3 crop present)."""
    seen = [r for r in rows if r["truth"] == "PRESENT" and r["gate_pass"] and not r["crop_withheld"]]
    if not seen:
        return dict(objects=0, highest=None)
    top = max(r["place_score"] for r in seen)
    ties = [r for r in seen if r["place_score"] == top]
    return dict(objects=len(seen), highest=top, tied_queries=len(ties),
                example={k: ties[0][k] for k in ("id", "engine", "layout", "view", "treatment", "state")})


# --------------------------------------------------------------------------- reference checks

def check_reference(rows):
    """Assert the saved-system counts on record (PROTOCOL.md). Uses saved answers only."""
    for set_name, refs in REFERENCE.items():
        sub = [r for r in rows if r["set"] == set_name]
        for system, ref in refs.items():
            c = count_group(sub, system)
            got = dict(detected=c["detected_removals"], false=c["false_deletions"])
            if "hidden_false" in ref:
                got["hidden_false"] = count_group([r for r in sub if is_hidden(r)], system)["false_deletions"]
            assert got == ref, f"{set_name} {system}: reference counts {ref} differ from recount {got}"
    primary = [r for r in rows if r["set"] == "primary"]
    gate = [r for r in primary if r["gate_pass"]]
    got = dict(passed=len(gate), removed=sum(r["truth"] == "REMOVED" for r in gate),
               retained=sum(r["truth"] == "PRESENT" for r in gate))
    assert got == REFERENCE_GATE, f"gate counts {REFERENCE_GATE} differ from recount {got}"
    hidden = [r for r in primary if is_hidden(r)]
    assert len(hidden) == 48, len(hidden)
    assert sum(bool(r["gate_pass"]) for r in hidden) == REFERENCE_HIDDEN_GATE_PASS
    assert not any(r["gate_pass"] for r in hidden if r["treatment"] == "frontal")
    for name in ("primary", "replication"):
        sub = [r for r in rows if r["set"] == name]
        assert sum(r["truth"] == "REMOVED" for r in sub) == (96 if name == "primary" else 64), name
        assert sum(r["truth"] == "PRESENT" for r in sub) == (96 if name == "primary" else 64), name
    assert len(primary) == 192 and len(rows) - len(primary) == 128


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


def set_block(rows, ident):
    """All counts of one set. rows and ident are already restricted to the set."""
    ident_any = sum(i["pair_any_twin_removed"] for i in ident)
    block = dict(
        queries=len(rows),
        pair=count_group(rows, "pair"),
        reader_no_gate=count_group(rows, "still_place_no_gate"),
        saved_systems={s: count_group(rows, s) for s in SAVED},
        pair_by_treatment={t: count_group([r for r in rows if r["treatment"] == t], "pair")
                           for t in sorted({r["treatment"] for r in rows})},
        reader_no_gate_by_treatment={t: count_group([r for r in rows if r["treatment"] == t], "still_place_no_gate")
                                     for t in sorted({r["treatment"] for r in rows})},
        pair_by_simulator={e: count_group([r for r in rows if r["engine"] == e], "pair")
                           for e in sorted({r["engine"] for r in rows})},
        reader_no_gate_by_simulator={e: count_group([r for r in rows if r["engine"] == e], "still_place_no_gate")
                                     for e in sorted({r["engine"] for r in rows})},
        pair_by_layout={l: count_group([r for r in rows if r["layout"] == l], "pair")
                        for l in sorted({r["layout"] for r in rows})},
        hidden_view=hidden_view_counts(rows),
        hidden_view_by_treatment={t: hidden_view_counts([r for r in rows if r["treatment"] == t])
                                  for t in sorted({r["treatment"] for r in rows})},
        hidden_view_by_simulator={e: hidden_view_counts([r for r in rows if r["engine"] == e])
                                  for e in sorted({r["engine"] for r in rows})},
        identical_pairs=dict(
            total=len(ident), pair_removed_on_any_twin=ident_any,
            pair_removed_on_both_twins=sum(i["pair_both_twins_removed"] for i in ident),
            reader_alone_removed_on_any_twin=sum(i["still_place_any_twin_removed"] for i in ident),
            vggt_qwen_removed_on_both_twins=sum(i["vggt_qwen_both_twins_removed"] for i in ident),
            by_treatment={t: dict(total=sum(i["treatment"] == t for i in ident),
                                  pair_removed_on_any_twin=sum(i["treatment"] == t and i["pair_any_twin_removed"]
                                                               for i in ident),
                                  reader_alone_removed_on_any_twin=sum(i["treatment"] == t and
                                                                       i["still_place_any_twin_removed"]
                                                                       for i in ident))
                          for t in sorted({i["treatment"] for i in ident})}),
        pi3_crop_withheld_queries=sum(r["crop_withheld"] for r in rows),
        pi3_crop_withheld_distinct_inputs=len({r["representative"] for r in rows if r["crop_withheld"]}),
        gate_passed_queries=sum(bool(r["gate_pass"]) for r in rows),
        gate_passed_without_crop=sum(r["crop_withheld"] for r in rows if r["gate_pass"]),
        highest_retained_score_seen_by_pair=highest_retained_seen(rows),
        highest_retained_score_any=(lambda s: max(s) if s else None)(
            [r["place_score"] for r in rows if r["truth"] == "PRESENT" and not r["crop_withheld"]]),
        pair_false_deletions=[{k: r[k] for k in ("engine", "layout", "view", "treatment", "state", "id",
                                                 "place_score", "valid_fraction", "pi3_visible_share",
                                                 "identical_pair")}
                              for r in rows if r["truth"] == "PRESENT" and r["pair"] == "REMOVED"])
    return block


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
        if len(rows) != 320 or sum(r["identical_pair"] for r in rows) != 44:
            raise ValueError("Unexpected number of queries or identical-pair members")
        check_reference(rows)

    index = {r["id"]: r for r in rows}
    ident = []
    for name, pairs in pairs_by_panel.items():
        for present, removed in pairs:
            p, q = index[present], index[removed]
            if p["representative"] != q["representative"] or p["still_place"] != q["still_place"]:
                raise ValueError("Twins have different STILL answers")
            if p["treatment"] != q["treatment"]:
                raise ValueError("Twins have different camera treatments")
            ident.append(dict(
                panel=name, set=p["set"], treatment=p["treatment"], view=p["view"], engine=p["engine"],
                layout=p["layout"], present_id=present, removed_id=removed,
                place_score=p["place_score"], still_place_present_twin=p["still_place"],
                still_place_removed_twin=q["still_place"], gate_pass_present_twin=p["gate_pass"],
                gate_pass_removed_twin=q["gate_pass"], pair_present_twin=p["pair"], pair_removed_twin=q["pair"],
                pair_any_twin_removed=p["pair"] == "REMOVED" or q["pair"] == "REMOVED",
                pair_both_twins_removed=p["pair"] == "REMOVED" and q["pair"] == "REMOVED",
                still_place_any_twin_removed=p["still_place"] == "REMOVED" or q["still_place"] == "REMOVED",
                vggt_qwen_present_twin=p["vggt_qwen"], vggt_qwen_removed_twin=q["vggt_qwen"],
                vggt_qwen_both_twins_removed=p["vggt_qwen"] == "REMOVED" and q["vggt_qwen"] == "REMOVED"))
    primary = [r for r in rows if r["set"] == "primary"]
    replication = [r for r in rows if r["set"] == "replication"]
    ident_p = [i for i in ident if i["set"] == "primary"]
    ident_r = [i for i in ident if i["set"] == "replication"]
    if strict:
        if len(ident_p) != 15 or len(ident_r) != 7:
            raise ValueError("Unexpected number of identical pairs per set")
        assert sum(i["treatment"] == "leveled" for i in ident_p) == 7 and sum(i["treatment"] == "frontal" for i in ident_p) == 8
        assert sum(i["vggt_qwen_both_twins_removed"] for i in ident_r) == REFERENCE_REPLICATION_QWEN_TWINS

    counts = count_table(rows)
    blocks = dict(primary=set_block(primary, ident_p), replication=set_block(replication, ident_r))
    band = reading_band(blocks["primary"]["pair"], blocks["primary"]["identical_pairs"]["pair_removed_on_any_twin"])
    false_rows = [r for r in primary if r["truth"] == "PRESENT" and r["pair"] == "REMOVED"]
    layouts_false = sorted({r["layout"] for r in false_rows})
    summary = dict(
        protocol_sha256=PROTOCOL_SHA256, place_threshold=threshold, pi3_minimum_visible_share=PI3_MIN,
        primary=blocks["primary"], replication=blocks["replication"],
        reading_band=band, reading_band_applies_to="primary set",
        reading_band_rule=dict(repeats=f"false deletions <= {REPEAT_MAX_FALSE}, no REMOVED on any identical twin, "
                                       f"removals detected >= {REPEAT_MIN_DETECTED}",
                               does_not_repeat=f"false deletions >= {NOT_REPEAT_FALSE}",
                               partly_repeats="every other result"),
        layouts_with_pair_false_deletion_primary=len(layouts_false), layouts_listed=layouts_false,
        bootstrap_primary=layout_bootstrap(primary, draws=draws),
        all_320=dict(pair=count_group(rows, "pair"), reader_no_gate=count_group(rows, "still_place_no_gate"),
                     highest_retained_score_seen_by_pair=highest_retained_seen(rows)),
        input_sha256=inputs)
    if write:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_csv(out_dir / "pair-decisions.csv", [dict(r) for r in rows])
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
