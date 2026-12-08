# Protocol: one declared check of the gate and reader pair

Written on 2 December 2026, before any Pi3 or STILL output exists for the images of this check.

## Purpose

The main panel gave this comparison on the 834 queries that pass the VGGT gate.
Zero-shot Qwen made 51 false deletions and trained STILL made 1.
That comparison is a filter over saved scores. It was applied after scoring. The gate and STILL never ran together as one declared system.

This check writes the pair down as one rule. Then it scores the rule once on images with no STILL score.

## Status

This check is a post-conclusion addition. The project was concluded on 19 November 2026.
The researcher approved the rule and the data on 2 December 2026 ([decision record](../../progress/DECISIONS.md)).
The check is reported apart from the published audit. It does not change the paper.

## Data

- The corridor panel has 192 queries. Its packet is `runs/2026-11-18-corridor-transfer-v1/scoring/fresh-packet/cases.json`.
- The workshop panel has 320 queries. Its packet is `runs/2026-11-18-workshop-clearance-v2/scoring/fresh-packet/cases.json`.
- Both panels use the same eight layouts, COR01 to COR08, in Isaac Sim and in MuJoCo.
- The check scores all 512 queries. It excludes no query.
- The physical state of each target is the column `truth` in the two decision tables:
  - `notes/figures/2026-11-18-corridor-transfer/decisions.csv` (sha256 starts `a2158b63d9ff98d2`)
  - `notes/figures/2026-11-18-workshop-clearance/decisions.csv` (sha256 starts `f4c3aa88e237f174`)
- 256 queries have a removed target and 256 have a retained target.

## The rule

1. **Gate.** A query passes the gate when its `vggt_qwen` row in the decision table has an empty `failure` field.
   This is the saved result of `registration_ok and fraction >= .60` in `development/paper_audit/score_registered.py`, line 126.
   The check does not run the gate again.
2. **Reader.** The reader is the STILL place decision of 20 November, with no change:
   - Pi3 registers the revisit (`pi3_anchor.py`).
   - Pi3 withholds a crop when the visible share is below 0.3. Then the reader does not delete.
   - STILL scores two red-box crops. The score is P(changed), rounded to five decimals.
   - The reader answers REMOVED when the score is at least 0.00071.
   - The model revisions and settings are in `runs/2026-11-20-still-verifier/settings.json`.
   - The threshold is in `runs/2026-11-20-still-verifier/thresholds.json`. It was locked on 20 November.
3. **Pair.** The pair answers REMOVED when the gate passes and the reader answers REMOVED. In every other case the pair does not delete.
4. **Identical inputs.** STILL scores each distinct input (reference image, revisit image, box) one time. Each query with that input gets that score.

No setting is fitted or changed on these panels.

## Counts

Primary counts for the pair:

- **False deletions:** REMOVED answers on the 256 retained queries.
- **Removals detected:** REMOVED answers on the 256 removed queries.
- **Identical pairs:** 64 MuJoCo pairs have identical pixels (24 corridor, 40 workshop). The count is the pairs with a REMOVED answer on one or the other twin.

The report gives each count for both panels together, for each panel, for each simulator and for each layout.

Reference rows on the same 512 queries are already on record. The main session recounted them from the decision tables on 2 December:

| System | Removals detected, of 256 | False deletions, of 256 retained | Corridor false deletions | Workshop false deletions |
| --- | --- | --- | --- | --- |
| Homography | 126 | 5 | 5 | 0 |
| Dense geometry | 120 | 9 | 1 | 8 |
| Zero-shot Qwen behind the VGGT gate | 133 | 16 | 10 | 6 |

The gate passes 235 queries: 133 removed and 102 retained. The pair can delete only on these queries.

One secondary row is descriptive: the STILL place decision with no VGGT gate. It shows what the gate changes.
The check reports no other STILL variant. The inference script also runs the scene pass. The scene scores are archived and not used.

The layout is the unit of analysis. There are eight layouts.
The report gives a layout bootstrap interval from 10,000 draws. It is for the difference in false deletions between the pair and Qwen behind the gate. The interval is descriptive.

## Reading of the result

These three bands are fixed before scoring. Claude wrote them. The researcher can replace them, and the counts do not depend on them.

- **Repeats.** The pair makes at most 1 false deletion in total. It answers REMOVED on no twin of an identical pair. It detects at least 126 removals, the count of the homography baseline.
- **Does not repeat.** The pair makes at least 10 false deletions in the corridor panel or at least 6 in the workshop panel. These are the counts of Qwen behind the same gate.
- **Partly repeats.** Every other result.

The deck reports the counts in every band.

## What this check cannot show

- It has eight layouts, and both panels share them. The panels are not independent.
- The researcher built these scenes and knows the answers of three other systems on them.
- The rule came from the main panel results. Only its test is new.
- The STILL crops come from Pi3 registration, as on the main panel. STILL does not see VGGT crops.
- This file has no independent timestamp. Its sha256 goes into the session log before the run.

## Procedure

1. Build the STILL manifests from the two packets.
2. Write the evaluator and test it on made-up scores, before a real score exists.
3. Run Pi3 and STILL one time on the GB10, in a new directory. Do not write into the directories of 20 November.
4. Copy the anchors, the probabilities, the logs and the decisions to this folder.
5. A second agent recounts the result from the raw files with its own code.

You can repeat a run that fails for a plumbing reason. Log each repeat with its reason.
After a STILL score exists, the rule, the threshold, the data and the bands do not change.
