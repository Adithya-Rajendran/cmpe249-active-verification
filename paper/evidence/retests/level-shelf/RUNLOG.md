# Run log

Times are UTC unless noted.

- Before 22:54Z: PROTOCOL.md sha256 checked at the start: 5b371be72c05064196c15363c6e0a772179cd720924c644887857964d5548d3f (matches). Checked again at the end: still 5b371be7...48d3 (matches). No file in the 20 November folder or in the first check's remote folder is newer than the PROTOCOL.md copy of the new remote folder.
- Step 1: build_manifest.py, infer_panels.py, evaluate_pair.py, test_evaluate_pair.py and collect_binding.py copied from runs/2026-12-02-gated-still-check/. Changes are in the .diff files. build_manifest.py now has one panel (shelf, 320 cases, 298 distinct inputs). infer_panels.py accepts the extra split name shelf. evaluate_pair.py has the sets, treatments, hidden-view counts, replication rows and the primary-set bands.
- Step 2: build_manifest.py wrote manifests/ (320 cases to 298 distinct inputs, 640 image hashes match cases.json locally). The images are on the GB10 under /home/ascent/cmpe249-sim/level-shelf-v1/fresh-packet. The remote cases.json has the same sha256 as the local one. All 640 remote image hashes match (remote-image-verify.log).
- Step 3: tests passed before any real score existed (test-evaluator.log, UTC 2026-12-02T22:54:23Z, 12 tests OK). The reference counts of PROTOCOL.md (53/0, 52/3, 56/8 with 2 in front of the blocker, gate 107 = 57 + 50, 5 of 48, replication 37/1, 39/1, 44/12, Qwen twins 4 of 7) were asserted against the decision table in the tests and passed on the first run.
- Step 4: nvidia-smi showed no GPU process before the run. One run, no repeat: start 2026-12-02T22:54:42Z, end 2026-12-02T23:01:46Z. Pi3 anchors, then infer_panels.py for shelf. Versions in outputs/binding.json (host gx10-8a10, Python 3.13.5, torch 2.12.1+cu130, transformers 5.17.0, upstream ef115fdf, same model revisions as the first check). Outputs copied to outputs/ with SHA256SUMS. The hashes of the probability and anchor files match the remote files.
- Step 5: plumbing_check.py compared the 64 MuJoCo oblique queries with original_query_file_equal True against probabilities-main-place.json of 20 November, matched through original_id and aliases-main.json (57 distinct old inputs). All 64 scores are equal (50 with a crop, 14 withheld in both). Raw probabilities and Pi3 anchors are also equal. One attempt, no repeat.
- Step 6: evaluate_pair.py ran once on the real files (sha256 a422a3602b5e7e018bb146028de02bb8366d1292f3f2f1af528297b97496ebc8, the same file that passed the tests). Its built-in reference assertions passed. evaluate.err is the empty stderr file of that run.
- Step 7: README.md written. It passes ste_check.py --plain --gate after two edits (one Latin abbreviation, one long paragraph).
- Slips: none. I ran no git command in the 20 November folder. I wrote nothing in the 20 November folder, the first check's remote folder, or the GB10 repo. Pi3 and STILL read the packet images from /home/ascent/cmpe249-sim/level-shelf-v1/fresh-packet.
- Note: the evaluator reports the identical-pair count of the replication set as pairs with REMOVED on either twin. The protocol line about Qwen REMOVED on both twins of 4 of 7 pairs is asserted from the decision table.

## Remote folder listing after the run
```
total 492
drwxrwxr-x  4 ascent ascent   4096 2026-12-02 15:02:17.901898418 -0800 .
drwxr-x--- 48 ascent ascent   4096 2026-12-02 14:54:24.698118551 -0800 ..
-rw-rw-r--  1 ascent ascent  17921 2026-12-02 14:54:36.908127514 -0800 aliases-shelf.json
-rw-rw-r--  1 ascent ascent  21546 2026-12-02 14:55:51.792068991 -0800 anchors-shelf.log
-rw-rw-r--  1 ascent ascent    233 2026-12-02 14:54:36.318325432 -0800 batch-place.json
-rw-rw-r--  1 ascent ascent    235 2026-12-02 14:54:36.318356600 -0800 batch-scene.json
-rw-rw-r--  1 ascent ascent   2750 2026-12-02 15:02:17.901898418 -0800 binding.json
-rw-rw-r--  1 ascent ascent   5210 2026-12-02 14:54:36.912990029 -0800 build_manifest.py
-rw-rw-r--  1 ascent ascent   5210 2026-12-02 14:54:37.214127757 -0800 build_manifest_remote_verify.py
-rw-rw-r--  1 ascent ascent   2742 2026-12-02 14:54:36.913626638 -0800 collect_binding.py
drwxrwxr-x  2 ascent ascent  36864 2026-12-02 14:56:05.913234129 -0800 crops-shelf
-rw-rw-r--  1 ascent ascent   6953 2026-12-02 14:54:36.911788733 -0800 infer_panels.py
-rw-rw-r--  1 ascent ascent   1304 2026-12-02 15:01:45.512393004 -0800 infer-shelf.log
-rw-rw-r--  1 ascent ascent 240486 2026-12-02 14:54:36.910127515 -0800 items_cmpe_shelf.jsonl
-rw-rw-r--  1 ascent ascent    108 2026-12-02 14:54:36.318267112 -0800 Pi3.location
-rw-rw-r--  1 ascent ascent  36280 2026-12-02 14:59:23.654487888 -0800 probabilities-shelf-place.json
-rw-rw-r--  1 ascent ascent  43598 2026-12-02 15:01:45.512393004 -0800 probabilities-shelf-scene.json
-rw-rw-r--  1 ascent ascent   8658 2026-12-02 14:54:24.989118746 -0800 PROTOCOL.md
-rw-rw-r--  1 ascent ascent      0 2026-12-02 14:54:42.971132499 -0800 run_shelf.out
-rwxrwxr-x  1 ascent ascent    466 2026-12-02 14:54:42.968132497 -0800 run_shelf.sh
-rw-rw-r--  1 ascent ascent   3133 2026-12-02 14:54:36.318203416 -0800 settings.json
-rw-rw-r--  1 ascent ascent    121 2026-12-02 14:54:36.318304280 -0800 STILL-Qwen3.5-9B.location
-rw-rw-r--  1 ascent ascent   1331 2026-12-02 14:54:36.318242808 -0800 thresholds.json
-rw-rw-r--  1 ascent ascent     21 2026-12-02 15:01:46.267107423 -0800 time-end.txt
-rw-rw-r--  1 ascent ascent     21 2026-12-02 14:54:42.974132502 -0800 time-start.txt
drwxrwxr-x  8 ascent ascent   4096 2026-11-20 14:43:46.860158412 -0800 upstream
```

## Reviewer notes (main session, 2 December 2026)

- An independent Opus agent recounted every count from the raw files with its own code. All 11,258 compared cells match (`recount/compare.json`, `recount/recount.json`). It did no remote checks, so the GB10-side statements above rest on this log.
- Main-session spot check from `pair-decisions.csv` and the `visible_fraction` column of `notes/figures/2026-11-18-level-shelf/decisions.csv`: primary set pair 51 removals and 0 false deletions, reader with no gate 66 and 12, all 320 pair 86 and 2.
- The group "retained, blocker in place" (48 queries) is not all hidden. By `visible_fraction` it is 30 fully hidden, 10 partly visible and 8 fully visible.
- The reader with no gate erased 12 of the 48: 8 fully hidden and 4 partly visible. All 12 failed the VGGT gate.
- The gate passed 5 of the 48: 4 fully visible and 1 at 65% visible. It passed no fully hidden target. So inside the pair STILL did not judge a fully hidden target. The gate works here by abstention on occluded views.
- Cost of the gate on the primary set: the reader alone detected 66 removals and the pair 51.
- Margin: the threshold is 0.00071. The highest score on a retained, gate-passed query of the primary set is 0.00055.
- The two false deletions of the replication set have raw scores 0.0007096455665305257 and 0.0007096707122400403. Both are below 0.00071 before rounding. The locked rule rounds to five decimals first (`runs/2026-11-20-still-verifier/evaluate.py`, line 47 and lines 183 to 184), so both count as deletions.
- MuJoCo PAM02 P1 is the same input as the single STILL false deletion inside the gate on the main panel (bit-identical raw probability). Isaac PAM04 P4 is a re-render of a main-panel view with a fully visible target. The matching main-panel query scored 0.00055 on 20 November and was not a deletion.
- This check was selected after the result of the first check was known. The bands are Claude's wording.
