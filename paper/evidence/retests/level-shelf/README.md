# Gated STILL check on the level-shelf panel

This folder holds the second declared check of the gate and reader pair.
The frozen rule is in `PROTOCOL.md`. Its sha256 is 5b371be72c05064196c15363c6e0a772179cd720924c644887857964d5548d3f.

The check scores all 320 queries of the level-shelf panel.
The primary set has the 192 leveled and frontal queries. The replication set has the 128 oblique queries.
The code is the code of the first check in `runs/2026-12-02-gated-still-check/`. Each `.diff` file shows the change.

## Files

| File | Content |
| --- | --- |
| `PROTOCOL.md` | The frozen protocol. Do not edit it. |
| `RUNLOG.md` | Steps, times and slips. |
| `build_manifest.py` | Builds the STILL manifest and alias file from the packet. |
| `manifests/` | `items_cmpe_shelf.jsonl` and `aliases-shelf.json`. Image paths point to the remote machine. |
| `build_manifest.log` | Output of `build_manifest.py`. |
| `infer_panels.py` | STILL place and scene scoring. Only the split names changed. |
| `collect_binding.py` | Writes `binding.json` on the remote machine. |
| `evaluate_pair.py` | Counts the pair. Uses the standard library. |
| `test_evaluate_pair.py` | Tests of the evaluator on made-up scores. |
| `test-evaluator.log` | Test output with a UTC time. It was saved before any real score existed. |
| `plumbing_check.py` | Compares 64 new scores with the scores of 20 November. |
| `plumbing-check.json` | Result of the plumbing check. |
| `*.diff` | `diff -u` against the file of the first check. |
| `outputs/` | Anchors, probabilities, logs and `binding.json` of the run. |
| `outputs/SHA256SUMS` | Hashes of the files in `outputs/`. |
| `evaluate.log` | Stdout of the evaluator. It equals `summary.json`. |
| `pair-decisions.csv` | One row per query with the gate, the score, the treatment, the set and the answers. |
| `counts.csv` | Counts for each set, group and system. Rows with `hidden_view_` in `group_type` hold retained queries with the blocker in place. |
| `identical-pairs.csv` | The answers on both twins of the 22 identical pairs. |
| `summary.json` | Counts of the primary and replication sets, the reading band and the layout bootstrap. |

## Commands

Run the commands from this folder on the Jetson. The remote folder is `/home/ascent/cmpe249-still-20261202-shelf/`.

1. Check the protocol hash.

```sh
sha256sum PROTOCOL.md
```

2. Build the manifest.

```sh
python3 build_manifest.py --out manifests
```

3. Test the evaluator before any real score exists.

```sh
python3 test_evaluate_pair.py
```

4. Copy `PROTOCOL.md`, the manifest and `infer_panels.py` to the remote folder.
Copy `upstream`, `settings.json`, `thresholds.json`, the two `.location` files and the two `batch-*.json` files from the folder of the first check.
Put `items_cmpe_shelf.jsonl` in `upstream/data/p2/`.

5. Run Pi3 and STILL on the remote machine. `PY` is the project Python of 20 November.

```sh
export STILL_ROOT=$PWD/upstream HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
$PY upstream/scripts/pi3_anchor.py --queries data/p2/items_cmpe_shelf.jsonl > anchors-shelf.log 2>&1
$PY infer_panels.py . shelf > infer-shelf.log 2>&1
$PY collect_binding.py
```

6. Copy the anchors, probabilities, logs and `binding.json` to `outputs/`. Write `outputs/SHA256SUMS`.

7. Run the plumbing check. Stop if a value differs.

```sh
python3 plumbing_check.py
```

8. Count the result one time.

```sh
python3 evaluate_pair.py > evaluate.log
```

The evaluator and the plumbing check refuse to overwrite their output files.

## Rule in one place

- The place score is P(changed), rounded to five decimals.
- The reader answers REMOVED when the score is at least 0.00071.
- Pi3 withholds the crop when the visible share is below 0.3. Then the reader does not delete.
- The gate passes when the `failure` field of the `vggt_qwen` row is empty.
- The pair answers REMOVED only when the gate passes and the reader answers REMOVED.
