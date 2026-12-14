# Protocol: second declared check of the gate and reader pair

Written on 2 December 2026, before any Pi3 or STILL output exists for the primary set of this check.

## Purpose

The first declared check ran on the corridor and workshop panels on 2 December ([first protocol](../2026-12-02-gated-still-check/PROTOCOL.md)).
The pair made 0 false deletions on 256 retained objects.
But Pi3 gave STILL no crop on each of the 256 door-closed views.
Thus the first check did not test three things:

- the judgment of STILL on a hidden target
- the answer of the pair on pixel-identical pairs
- the effect of the VGGT gate

This check tests the same rule on a panel where a blocker hides the target at short range.

## Status

This check is a post-conclusion addition. The project was concluded on 19 November 2026.
The researcher wrote "Retest more if necessart" on 2 December 2026. Claude judged that one more check is necessary and selected this panel ([decision record](../../progress/DECISIONS.md)).

The result of the first check was known when this file was written.
The check is reported apart from the published audit and apart from the first check. It does not change the paper.

## Data

- The level-shelf panel of 18 November has 320 queries. Its packet is `runs/2026-11-18-level-shelf-v1/scoring/fresh-packet/cases.json` (sha256 starts `899f166dd7941feb`).
- The physical state of each target is the column `truth` in `notes/figures/2026-11-18-level-shelf/decisions.csv` (sha256 starts `9e1d5701902ed369`).
- The panel uses the eight shelf layouts of the main panel, PAM01 to PAM08, in Isaac Sim and in MuJoCo.
- 160 queries have a removed target and 160 have a retained target.
- The column `stop` gives the camera treatment:
  - **Oblique replay:** stops P1 and P4. These replay the main-panel stops P4 and P5.
  - **Leveled:** stops P2 and P5. The camera position is the same. The camera rolls until the front edge of the shelf is horizontal.
  - **Frontal:** stop P3. The camera is on the centerline of the shelf.
- The check scores all 320 queries. It excludes no query.

The check divides the queries into two sets.

- **Primary set:** the 192 leveled and frontal queries. No STILL score exists for these images.
  The set has 96 removed and 96 retained targets. The blocker is in front of 48 of the retained targets.
- **Replication set:** the 128 oblique replay queries.
  The 64 MuJoCo queries have input files equal to main-panel files (column `original_query_file_equal`). STILL scored those inputs on 20 November.
  The 64 Isaac Sim queries are new renders of main-panel views.

## The rule

The rule is the rule of the first check, with no change.

1. **Gate.** A query passes the gate when its `vggt_qwen` row in the decision table has an empty `failure` field.
   This is the saved result of `registration_ok and fraction >= .60` in `development/paper_audit/score_registered.py`, line 126.
   The check does not run the gate again.
2. **Reader.** The reader is the STILL place decision of 20 November:
   - Pi3 registers the revisit (`pi3_anchor.py`).
   - Pi3 withholds a crop when the visible share is below 0.3. Then the reader does not delete.
   - STILL scores two red-box crops. The score is P(changed), rounded to five decimals.
   - The reader answers REMOVED when the score is at least 0.00071.
   - The model revisions and settings are in `runs/2026-11-20-still-verifier/settings.json`.
   - The threshold is in `runs/2026-11-20-still-verifier/thresholds.json`. It was locked on 20 November.
3. **Pair.** The pair answers REMOVED when the gate passes and the reader answers REMOVED. In every other case the pair does not delete.
4. **Identical inputs.** STILL scores each distinct input (reference image, revisit image, box) one time. Each query with that input gets that score.

No setting is fitted or changed on this panel.

## Counts

Primary counts for the pair, on the primary set:

- **False deletions:** REMOVED answers on the 96 retained queries.
- **Removals detected:** REMOVED answers on the 96 removed queries.
- **Identical pairs:** 15 MuJoCo pairs have identical inputs (7 leveled, 8 frontal). The count is the pairs with a REMOVED answer on one or the other twin.

Hidden-view counts, on the 48 retained queries of the primary set with the blocker in place:

- the queries where Pi3 gives a crop, so STILL gives a score
- the REMOVED answers of the reader with no VGGT gate
- the REMOVED answers of the pair

The difference between the last two counts shows the effect of the VGGT gate on this panel.

The report gives each count for the primary set, for each camera treatment, for each simulator and for each layout.

Reference rows on the primary set are already on record. The main session recounted them from the decision table on 2 December:

| System | Removals detected, of 96 | False deletions, of 96 retained | False deletions with the blocker in place |
| --- | --- | --- | --- |
| Homography | 53 | 0 | 0 |
| Dense geometry | 52 | 3 | 0 |
| Zero-shot Qwen behind the VGGT gate | 56 | 8 | 2 |

On the primary set the gate passes 107 queries: 57 removed and 50 retained. The pair can delete only on these queries.
The gate passes 5 of the 48 retained queries with the blocker in place. It passes none of the frontal queries with the blocker in place.

Two secondary rows are descriptive:

- **Reader with no gate:** the STILL place decision with no VGGT gate, on the primary set.
- **Replication set:** the same counts on the 128 oblique replay queries.
  The reference rows there are homography 37 removals and 1 false deletion, dense geometry 39 and 1, and Qwen behind the gate 44 and 12.
  That set has 7 identical MuJoCo pairs. Qwen answered REMOVED on the two twins of 4 of them.

The check reports no other STILL variant. The inference script also runs the scene pass. The scene scores are archived and not used.

The layout is the unit of analysis. There are eight layouts.
The report gives a layout bootstrap interval from 10,000 draws. It is for the difference in false deletions between the pair and Qwen behind the gate, on the primary set. The interval is descriptive.

## Plumbing check

The 64 MuJoCo queries of the replication set have a STILL score from 20 November.
The new score of each such query must equal the score of 20 November.
A difference is a plumbing fault. Report it and stop before the evaluation.

## Reading of the result

These three bands apply to the primary set. They are fixed before scoring.
Claude wrote them with the same structure as the bands of the first check. The researcher can replace them, and the counts do not depend on them.

- **Repeats.** The pair makes at most 1 false deletion. It answers REMOVED on no twin of an identical pair. It detects at least 53 removals, the count of the homography baseline.
- **Does not repeat.** The pair makes at least 8 false deletions. This is the count of Qwen behind the same gate.
- **Partly repeats.** Every other result.

The deck reports the counts in every band. It does not pool this check with the first check.

## What this check cannot show

- The eight layouts are the shelf layouts of the main panel. The rule came from results on these layouts with the oblique camera. Only the camera treatments of the primary set are new.
- The panel has two target types: a gelatin box and a large marker.
- The researcher built these scenes. The answers of three other systems on them were known before this check.
- This check was selected after the result of the first check was known.
- The STILL crops come from Pi3 registration, as on the main panel. STILL does not see VGGT crops.
- When Pi3 withholds each crop behind the blocker, the check again does not test the judgment of STILL on hidden targets. The report states the number of crops.
- This file has no independent timestamp. Its sha256 goes into the session log before the run.

## Procedure

1. Build the STILL manifest from the packet.
2. Copy the evaluator of the first check. Change only the panel, the sets and the counts of this protocol. Test it on made-up scores, before a real score for the primary set exists.
3. Run Pi3 and STILL one time on the GB10, in a new directory. Do not write into the directories of 20 November or of the first check.
4. Do the plumbing check.
5. Copy the anchors, the probabilities, the logs and the decisions to this folder.
6. A second agent recounts the result from the raw files with its own code.

You can repeat a run that fails for a plumbing reason. Log each repeat with its reason.
After a STILL score for the primary set exists, the rule, the threshold, the data, the sets and the bands do not change.
