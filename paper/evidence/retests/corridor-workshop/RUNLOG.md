# Run log

Times are UTC unless noted. Every repeat of a step has its reason here.

- 2026-12-02T22:12:01Z PROTOCOL.md sha256 checked locally: 14f574b5972f771a5d7951d457aedc007a1218c4fa609cd4d680b7f83eecd662 (matches).
- Step 1 done: build_manifest.py wrote manifests/ (192 cases to 168 distinct inputs, 320 to 280). All 1,024 image hashes match cases.json.
  First attempt of build_manifest.py failed before writing anything: hashlib.file_digest does not exist in the Python 3.10 of the Jetson. Replaced it with a chunked sha256 helper (plumbing fix, no logic change).
- Step 2 done: infer_panels.py differs from infer.py only in the choices of the split argument (infer_panels.diff).
- Step 3 done: evaluate_pair.py and test_evaluate_pair.py written before any real score exists. First test run had two wrong hand-counted expectations in the made-up data test (STILL removals 6 should be 5, vggt_qwen false deletions 3 should be 2). The evaluator logic was not changed. test-evaluator.log is the final run (12 tests, OK).
- Step 1 addition: build_manifest.py got two options (--corridor-cases and --workshop-cases) so it can verify the remote images against the remote cases.json. Re-running it into a scratch folder gave byte-identical manifests. The remote verification printed 384 and 640 matching image hashes (remote-image-verify.log).
- Step 4: nvidia-smi showed no GPU process before each GPU job. PROTOCOL.md was copied to the remote first and its sha256 on the remote is 14f574b5972f771a5d7951d457aedc007a1218c4fa609cd4d680b7f83eecd662. The 20 November directory has no file newer than this copy (checked with find -newer after the run).
- Step 5 (plumbing check, one attempt, no repeat): sub-folder plumbing/ on the remote, 10 inputs of the 20 November main panel with a Pi3 crop (first 10 in file order), images copied from the 20 November packets (sha256 identical). Pi3 and STILL place pass ran with the new folder's copy of the pipeline. P(changed) rounded to five decimals equals the 20 November value for all 10. The raw probabilities and the Pi3 anchors are also identical. Result in plumbing-check.json.
- Step 6 (one run, no repeat): start 2026-12-02T22:16:01Z, end 2026-12-02T22:27:19Z. Pi3 anchors for corridor then workshop, then infer_panels.py for corridor then workshop. Versions are in outputs/binding.json.
- Step 7: outputs copied back to outputs/. Hashes are in outputs/SHA256SUMS and match the remote files.
- Step 8: evaluate_pair.py ran once on the real files (sha256 b902e577868d114056e2ad92d22ce27bfd6f79ac28ca847244fcca8fd97dffcb, the same file that passed the tests). It produced evaluate.log, pair-decisions.csv, counts.csv, identical-pairs.csv and summary.json. Its built-in checks of the reference counts passed. evaluate.err is the empty stderr of that run.
- Slip: after step 8 I sent one rm command to delete the empty evaluate.err. The permission system blocked it. The file was kept. No file was removed or overwritten.
- A separate recount from the raw files (small throwaway script, not saved) matched the evaluator on pair and STILL place removals and false deletions per panel.

## Remote folder listing after the run

```
total 680
drwxrwxr-x  7 ascent ascent   4096 2026-12-02 14:27:54.702171811 -0800 .
drwxr-x--- 47 ascent ascent   4096 2026-12-02 14:12:09.522582135 -0800 ..
-rw-rw-r--  1 ascent ascent  10753 2026-12-02 14:12:16.391620767 -0800 aliases-corridor.json
-rw-rw-r--  1 ascent ascent  17921 2026-12-02 14:12:16.393620778 -0800 aliases-workshop.json
-rw-rw-r--  1 ascent ascent  12245 2026-12-02 14:16:45.605018850 -0800 anchors-corridor.log
-rw-rw-r--  1 ascent ascent  20250 2026-12-02 14:17:54.010786298 -0800 anchors-workshop.log
-rw-rw-r--  1 ascent ascent    233 2026-12-02 14:12:15.780968990 -0800 batch-place.json
-rw-rw-r--  1 ascent ascent    235 2026-12-02 14:12:15.780989102 -0800 batch-scene.json
-rw-rw-r--  1 ascent ascent   2971 2026-12-02 14:27:54.703787846 -0800 binding.json
-rw-rw-r--  1 ascent ascent   5545 2026-12-02 14:12:16.403620835 -0800 build_manifest.py
-rw-rw-r--  1 ascent ascent   5974 2026-12-02 14:12:27.457685774 -0800 build_manifest_remote_verify.py
-rw-rw-r--  1 ascent ascent   2821 2026-12-02 14:16:01.362523059 -0800 collect_binding.py
drwxrwxr-x  2 ascent ascent  16384 2026-12-02 14:18:13.717100145 -0800 crops-corridor
drwxrwxr-x  2 ascent ascent  20480 2026-12-02 14:22:18.206616644 -0800 crops-workshop
-rw-rw-r--  1 ascent ascent   1034 2026-12-02 14:21:55.580937238 -0800 infer-corridor.log
-rw-rw-r--  1 ascent ascent   6944 2026-12-02 14:12:16.401620824 -0800 infer_panels.py
-rw-rw-r--  1 ascent ascent   1222 2026-12-02 14:27:18.421443150 -0800 infer-workshop.log
-rw-rw-r--  1 ascent ascent 137592 2026-12-02 14:12:16.396620795 -0800 items_cmpe_corridor.jsonl
-rw-rw-r--  1 ascent ascent 233240 2026-12-02 14:12:16.400620818 -0800 items_cmpe_workshop.jsonl
drwxrwxr-x  2 ascent ascent   4096 2026-12-02 14:12:15.778617264 -0800 manifests
-rw-rw-r--  1 ascent ascent    108 2026-12-02 14:12:15.780922045 -0800 Pi3.location
drwxrwxr-x  5 ascent ascent   4096 2026-12-02 14:15:36.060255204 -0800 plumbing
-rw-rw-r--  1 ascent ascent    740 2026-12-02 14:12:50.098655856 -0800 plumbing_files.txt
-rw-rw-r--  1 ascent ascent  13784 2026-12-02 14:20:36.382424483 -0800 probabilities-corridor-place.json
-rw-rw-r--  1 ascent ascent  24825 2026-12-02 14:21:55.580937238 -0800 probabilities-corridor-scene.json
-rw-rw-r--  1 ascent ascent  23671 2026-12-02 14:25:02.449206731 -0800 probabilities-workshop-place.json
-rw-rw-r--  1 ascent ascent  40860 2026-12-02 14:27:18.421443150 -0800 probabilities-workshop-scene.json
-rw-rw-r--  1 ascent ascent   5981 2026-12-02 14:12:09.827583821 -0800 PROTOCOL.md
-rw-rw-r--  1 ascent ascent      0 2026-12-02 14:16:01.704526760 -0800 run_panels.out
-rwxrwxr-x  1 ascent ascent    524 2026-12-02 14:16:01.703526749 -0800 run_panels.sh
-rw-rw-r--  1 ascent ascent   3133 2026-12-02 14:12:15.780771164 -0800 settings.json
-rw-rw-r--  1 ascent ascent    121 2026-12-02 14:12:15.780945389 -0800 STILL-Qwen3.5-9B.location
-rw-rw-r--  1 ascent ascent   1331 2026-12-02 14:12:15.780891565 -0800 thresholds.json
-rw-rw-r--  1 ascent ascent     21 2026-12-02 14:27:19.353648094 -0800 time-end.txt
-rw-rw-r--  1 ascent ascent     21 2026-12-02 14:16:01.710526825 -0800 time-start.txt
```

The listing right after setup (before step 5) showed the same setup files with these times: PROTOCOL.md 14:12:09, copied files 14:12:15 to 14:12:16, plumbing/ created 14:12:50 (local time of the GB10, UTC-8).

## Reviewer notes, added by the main session after the independent recount

- The independent recount matches every count. Its files are in `recount/`. Its bootstrap interval is about -26 to -7. The evaluator gives -25.0 to -7.975. The difference is the percentile method.
- One file in the 20 November folder on the remote changed during this session: `/home/ascent/cmpe249-still-20261120/upstream/.git/index` has the time 2026-12-02T22:08:33Z. A git command that reads the checkout can refresh this file. The tracked scripts did not change, and their hashes equal the 20 November values. The rule for this run was to write nothing in that folder, so this is a deviation.
- The file `evaluate.err` is empty. A delete command for it was blocked, so the file stays.
- The pair gave no answer on all 256 door-closed queries, because Pi3 gave no crop. In `counts.csv` these are in the non-deleting answers, not in a separate unknown column.
