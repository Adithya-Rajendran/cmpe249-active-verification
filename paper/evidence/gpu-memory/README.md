# Peak GPU memory of the four verifiers

This folder holds the evidence for the peak GPU memory in the caption of Table 1 and in Appendix I of the paper.

| Verifier | Peak GPU memory |
| --- | ---: |
| Homography baseline | 1,165 MiB |
| Dense geometry (VGGT) | 7,723 MiB |
| Zero-shot Qwen | 25,317 MiB |
| Fine-tuned Qwen (STILL) | 19,607 MiB |

## The re-run

The GB10 workstation ran each of the four verifiers again on the 1,280 main-panel queries.
The runs started on 11 December 2026 at 23:44:21 UTC and ended on 12 December 2026 at 00:45:06 UTC.
In Pacific time, all four runs were on 11 December 2026.
Each verifier gave the same answer as the scored run on all 1,280 queries.

## Method

A sampler read the `used_memory` value of `nvidia-smi --query-compute-apps` one time each second.
The peak of a verifier is the largest value in its sample file.
The value is the memory that the process held. It includes the allocator cache of PyTorch.
So the value is not the least memory that a verifier needs.
The GB10 has one unified memory for the CPU and the GPU.

The homography baseline, dense geometry and zero-shot Qwen scored one query at a time.
The STILL run has two processes, one after the other: Pi3 registration, then the STILL reader.
The STILL reader scored the crops one at a time, then the whole scenes four at a time.
The STILL peak came in the pass on the whole scenes.

The pass on the crops gives the answers of the STILL row in Table 1. The pass on the whole scenes gives the scores for the whole-scene rule.
Before the pass on the whole scenes, the largest sample of the STILL reader was 18,419 MiB.
The file `still-pass-boundary.txt` gives the log lines and the run end that set the start of that pass.

`nvidia-smi` prints no line when no compute process exists.
So each sample file has fewer lines than the run has seconds.

## Files

The folder `runs/2026-12-11-main-panel-rerun/` is not in Git.
Each file in this folder is a byte-identical copy of one file in that folder.

| File | Content | Source in `runs/2026-12-11-main-panel-rerun/` | SHA-256 of the source |
| --- | --- | --- | --- |
| `runs-and-memory.csv` | One row per run with the start time, the end time, the wall time and the peak memory | `comparison/runs-and-memory.csv` | `c32abba2e638213b4333be005320b3304122d805e2552b427762e6e9c43830dd` |
| `samples-homography.csv` | GPU memory samples of the homography baseline | `runs/homography/gpu-mem-samples.csv` | `f21144ac90aa971a5b1a176fe89a9a81904ac457581adb707153b3bbab23e232` |
| `samples-dense.csv` | GPU memory samples of dense geometry | `runs/dense/gpu-mem-samples.csv` | `b7f1e0be8b6aaaa020114cd320dd604d729cf383805bc23316f8a113eb0dfcdf` |
| `samples-registered.csv` | GPU memory samples of zero-shot Qwen | `runs/registered/gpu-mem-samples.csv` | `8e1af9bb652515b685b99272dd9bf606de3451409e670b1f863c9a80d4c99bf6` |
| `samples-still.csv` | GPU memory samples of Pi3 registration and the STILL reader | `still/gpu-mem-samples.csv` | `127d3605d1b0061a45aefdd05bb0aba24d025b13c1ef54da8e68e193f77b7245` |
| `still-pass-boundary.txt` | The log lines, the run end and the derived start of the pass on the whole scenes, at 2026-12-12T00:35:38Z | Quotes `still/infer-main.log` and `still/time-end.txt` | `afccca5eef25bc798d9f8d48ed33229d49822af3a98fac4bb77c1c7325a35715` (the log) |
| `rerun-comparison-summary.json` | The comparison of the new answers with the scored answers | `comparison/summary.json` | `10cb531ad0bea0b9389df948817764908de8f029bd86f2824c6bcbf3207274ed` |

Each line of a sample file gives the UTC time, the process ID and the `used_memory` value.
The sample files have no header line.

The paper uses the first four rows of `runs-and-memory.csv`.
The last two rows are runs on the level-shelf panel. The paper does not use them.
The paper does not use the columns of system memory.

In `rerun-comparison-summary.json`, the fields `equal` and `different` count the queries per verifier.

## Check the values

Run this command from the repository root:

```sh
python3 paper/check_report_numbers.py
```

The command recomputes each peak from its sample file.
It also recomputes the largest sample of the STILL reader before the pass on the whole scenes.
It compares each peak with `runs-and-memory.csv` and with the caption of Table 1.
It also reads `equal` and `different` for each verifier in `rerun-comparison-summary.json`.
