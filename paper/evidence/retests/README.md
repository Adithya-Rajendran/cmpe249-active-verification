# Evidence of the two declared re-tests

This folder holds the evidence of the two re-tests in Section 4.5 and Appendix D of the paper.
Each re-test scores one declared rule, the VGGT gate + STILL pair, on archived images.

The rule answers REMOVED only when two conditions are true:

- The saved zero-shot Qwen record of the query has no registration failure. This is the VGGT gate.
- The STILL place score, rounded to five decimals, is at least 0.00071.

Pi3 gives no crop when the visible share of the box is below 0.3. STILL then does not delete.
The settings and the threshold are the values locked on 20 November 2026.

## The re-tests

| Folder | Re-test | Queries | Protocol SHA-256 |
| --- | --- | --- | --- |
| `corridor-workshop/` | Re-test 1: eight corridor layouts and the same layouts as a workshop | 512 (256 removed, 256 kept) | `14f574b5972f771a5d7951d457aedc007a1218c4fa609cd4d680b7f83eecd662` |
| `level-shelf/` | Re-test 2: the eight shelf layouts of the main panel with new camera views | 320 (primary set 192, replication set 128) | `5b371be72c05064196c15363c6e0a772179cd720924c644887857964d5548d3f` |
| `locked-rule/` | The settings and thresholds of 20 November that both re-tests use | Not applicable | Not applicable |

The researcher wrote each protocol before STILL scored the images of that re-test.
The timestamps are local. No external witness recorded them.

## Files in each re-test folder

The files are byte-for-byte copies of the run folders of 2 December 2026.

| File | Content |
| --- | --- |
| `PROTOCOL.md` | The declared rule, the reference counts and the three readings, fixed before scoring |
| `README.md`, `RUNLOG.md` | The description of the run and the log of each step |
| `pair-decisions.csv` | One row per query with the answer of each system |
| `counts.csv` | Removals found and false deletions per system and group |
| `identical-pairs.csv` | The identical MuJoCo pairs and the answers on each twin |
| `summary.json` | The totals, the layout bootstrap and the reading |
| `evaluate_pair.py`, `test_evaluate_pair.py` | The evaluator and its tests |
| `recount/` | The independent recount and its comparison with the evaluator |
| `outputs/` | The Pi3 boxes and the STILL place scores that the evaluator reads |
| `manifests/` | The alias maps and the item lists. The evaluator checks the SHA-256 of each item list. |

The two `PROTOCOL.md` files link to a decision log that is not in this repository.
The copies keep these links so that the protocol hashes stay valid.

## Images

The images of both re-tests are in the release `scene-memory-audit-v1`:

- Re-test 1: [corridor-transfer-inputs.zip](https://github.com/Adithya-Rajendran/cmpe249-active-verification/releases/download/scene-memory-audit-v1/corridor-transfer-inputs.zip) and [workshop-inputs.zip](https://github.com/Adithya-Rajendran/cmpe249-active-verification/releases/download/scene-memory-audit-v1/workshop-inputs.zip).
- Re-test 2: [level-shelf-inputs.zip](https://github.com/Adithya-Rajendran/cmpe249-active-verification/releases/download/scene-memory-audit-v1/level-shelf-inputs.zip).

The CPU check below does not need the images.

## Rebuild the counts on a CPU

Run these commands from the repository root. They need only the Python standard library.

```sh
python3 paper/rebuild_retest.py corridor-workshop
python3 paper/rebuild_retest.py level-shelf
```

Each command runs the saved evaluator without a change, in a new temporary folder.
The evaluator reads the exported Pi3 boxes and STILL scores, the locked rule and the tracked decision tables under `notes/figures/`.
The script then compares four output files byte for byte with the saved files.

On 7 December 2026 with Python 3.10.12, both commands printed these lines and returned 0:

```text
identical: corridor-workshop/counts.csv
identical: corridor-workshop/summary.json
identical: corridor-workshop/pair-decisions.csv
identical: corridor-workshop/identical-pairs.csv
```

```text
identical: level-shelf/counts.csv
identical: level-shelf/summary.json
identical: level-shelf/pair-decisions.csv
identical: level-shelf/identical-pairs.csv
```

A difference makes the script print `DIFFERENT` for that file and return 1.
New Pi3 or STILL inference needs a GPU. The `README.md` of each re-test folder gives those steps.
