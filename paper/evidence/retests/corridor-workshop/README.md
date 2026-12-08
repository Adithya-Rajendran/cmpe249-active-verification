# Gated STILL check

This folder holds one declared check of the gate and reader pair.
The frozen rule is in `PROTOCOL.md`. Its sha256 is 14f574b5972f771a5d7951d457aedc007a1218c4fa609cd4d680b7f83eecd662.
The check scores all 512 queries of the corridor and workshop panels.
The code reuses the pipeline of `runs/2026-11-20-still-verifier/`.

## Files

| File | Content |
| --- | --- |
| `PROTOCOL.md` | The frozen protocol. Do not edit it. |
| `RUNLOG.md` | Steps, times, repeats and the remote folder listing. |
| `build_manifest.py` | Builds the STILL manifests and alias files from the two packets. Uses the standard library. |
| `manifests/` | `items_cmpe_<panel>.jsonl` and `aliases-<panel>.json`. Image paths point to the remote machine. |
| `build_manifest.log` | Output of `build_manifest.py`. |
| `remote-image-verify.log` | Hash check of the images on the remote machine. |
| `infer_panels.py` | Copy of `infer.py` of 20 November. Only the allowed split names changed. |
| `infer_panels.diff` | The change, as `diff -u`. |
| `collect_binding.py` | Writes `binding.json` on the remote machine. |
| `evaluate_pair.py` | Counts the pair. Uses the standard library. |
| `test_evaluate_pair.py` | Tests of the evaluator on made-up scores. |
| `test-evaluator.log` | Test output with a UTC time. It was saved before any real score existed. |
| `plumbing-check.json` | Ten inputs of the main panel scored again and compared with 20 November. |
| `plumbing-items_cmpe_main.jsonl` | The ten inputs, with their remote paths. |
| `outputs/` | Anchors, probabilities, logs and `binding.json` of the run. `outputs/plumbing/` holds the plumbing run. |
| `outputs/SHA256SUMS` | Hashes of the files in `outputs/`. |
| `evaluate.log` | Stdout of the real evaluator run. |
| `pair-decisions.csv` | One row per query with the gate, the score and the answers. |
| `counts.csv` | Removals detected, false deletions and non-deleting answers per group and system. |
| `identical-pairs.csv` | The answers on both twins of the 64 identical pairs. |
| `summary.json` | Pooled counts, reading band, layout bootstrap and the false deletions. |

## Commands

Run the commands from this folder on the Jetson. The remote work folder is `/home/ascent/cmpe249-still-20261202/`.

1. Check the protocol hash.

```sh
sha256sum PROTOCOL.md
```

2. Build the manifests.

```sh
python3 build_manifest.py --out manifests
```

3. Test the evaluator before any real score exists.

```sh
python3 test_evaluate_pair.py
```

4. Copy `PROTOCOL.md`, the manifests and `infer_panels.py` to the remote folder.
Copy `upstream`, `settings.json`, `thresholds.json`, the two `.location` files and the two `batch-*.json` files from the 20 November folder.
Put the two `items_cmpe_*.jsonl` files in `upstream/data/p2/`.

5. Run Pi3 and STILL on the remote machine. `PY` is the project Python of the 20 November run.

```sh
export STILL_ROOT=$PWD/upstream HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
for s in corridor workshop; do $PY upstream/scripts/pi3_anchor.py --queries data/p2/items_cmpe_$s.jsonl > anchors-$s.log 2>&1; done
for s in corridor workshop; do $PY infer_panels.py . $s > infer-$s.log 2>&1; done
$PY collect_binding.py
```

6. Copy the anchors, probabilities, logs and `binding.json` to `outputs/`. Write `outputs/SHA256SUMS`.

7. Count the result one time.

```sh
python3 evaluate_pair.py > evaluate.log
```

The evaluator refuses to overwrite its output files.

## Rule in one place

- The place score is P(changed), rounded to five decimals.
- The reader answers REMOVED when the score is at least 0.00071.
- Pi3 withholds the crop when the visible share is below 0.3. Then the reader does not delete.
- The gate passes when the `failure` field of the `vggt_qwen` row is empty.
- The pair answers REMOVED only when the gate passes and the reader answers REMOVED.
