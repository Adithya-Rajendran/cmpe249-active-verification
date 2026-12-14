# Flip One Object: a counterfactual audit of when scene-memory verifiers erase real objects

Adithya Rajendran · CMPE 249 · San José State University · Fall 2026 · Solo project

[Final report (PDF)](paper/Rajendran-counterfactual-scene-memory.pdf) · [LaTeX source (ZIP)](paper/Rajendran-counterfactual-scene-memory-latex.zip) · [Results and commands](#reproduce-the-reported-numbers) · [Images and original scores](https://github.com/Adithya-Rajendran/cmpe249-active-verification/releases/tag/scene-memory-audit-v1)

A robot remembers a box on a shelf. A panel now blocks its view. Should the robot erase the box from memory?

I rendered each revisit twice in simulation, once with the object and once without it. The camera, layout and blocker stayed fixed.
In [88 MuJoCo pairs](paper/evidence/still-exact-pairs.csv), the inputs matched pixel for pixel. A verifier that gives the same definite answer twice must be wrong once.

**What went wrong?** In 47 of 51 false deletions by zero-shot Qwen, the entire target was visible. All 36 false deletions by fine-tuned STILL involved partly or fully hidden objects. [Counts by visibility](paper/evidence/false-deletions-by-visibility.csv)

**What did the extra check cost?** On the primary shelf re-test, an extra registration check reduced false deletions by STILL from 12 to zero.
It also reduced removals found from 66 to 51 of 96. Homography found 53 with no false deletions. [Re-test evidence](paper/evidence/retests/README.md)

## Check the December report on a CPU

Use Python 3 with NumPy and Pillow in a repository checkout. Run this command from the repository root.

```sh
python3 paper/reproduce.py
```

The [script](paper/reproduce.py) runs checks A through H and compares the generated LaTeX table rows with the report source.
It uses the saved outputs. It needs no GPU, model download or private data share.
The [November release](paper/README.md#reproduce-the-main-comparison) supplies the original images and three scorers.
This checkout adds the trained STILL comparison, both re-tests, timing and GPU memory.

[Setup](#setup) · [Repository map](#repository-map) · [Run the tests](#run-the-tests) · [Rebuild the PDF](paper/README.md#reproduce-the-paper) · [Example and results](#when-a-hidden-box-looks-gone)

**Study design.** Isaac Sim and MuJoCo rendered the same 16 shelf and tabletop layouts. Each combination of surface, target and blocker had two seeded arrangements.
The targets were a gelatin box and a large marker. The blockers were a wide panel and a white box.
The study ended before real-camera evaluation or a test of one extra view with a fixed reference.
[Layout records](paper/evidence/arrangements.csv) · [Study design](development/paper_audit/PROTOCOL.md)

**Terms.** The paper says "Fine-tuned Qwen (STILL)", "kept" and "removals found". The evidence files and older notes say "trained STILL", "retained" and "removal recall". The two sets of terms name the same things.

## Repository map

Git tracks the folders and files in this table. The status column uses these terms:

- **Current audit**: the paired Isaac Sim and MuJoCo study in the paper.
- **Earlier study**: the view-selection study that ended at commit `b81ded2`.
- **See folder** or **See file**: no document states a status. The table only describes the content.

| Path | Content | Status |
| --- | --- | --- |
| [paper/](paper/README.md) | Manuscript source, PDF, evidence tables, recount programs and figure programs | Current audit |
| [development/](development/README.md) | Study protocols and code for the audit, plus the earlier pilots and development tools | Current audit and earlier study. See the guide. |
| [docs/](docs/README.md) | Proposal, method, evaluation plan, freeze records and reproduction guide | Current audit and earlier study. See the guide. |
| [notes/](notes/) | Dated research notes with their figures, including the STILL comparison | Current audit and earlier study. See the [document guide](docs/README.md). |
| [CASE_STUDY.md](CASE_STUDY.md) | Illustrated standalone introduction | Current audit |
| [capture/](capture/README.md) | Camera capture tools for the Raspberry Pi | Earlier study. The guide calls it the earlier physical-camera setup. |
| [hardware/](hardware/README.md) | Printable Raspberry Pi camera case, roll shim and ArUco tag generator | Earlier study. The guide calls it the earlier physical-camera setup. |
| [perception/](perception/README.md) | Object detector and image-encoder evidence step | Earlier study |
| [verify/](verify/README.md) | Replay, view-selection policies, stopping rule and scoring | Earlier study |
| [sim/](sim/README.md) | Scene generation, Isaac Sim and MuJoCo rigs, and geometric labels | Earlier study. The guide marks its scope as historical. |
| [frozen/](frozen/README.md) | Frozen thresholds and learned view-ranker models of the earlier test evaluation | Earlier study |
| [public_data/](public_data/README.md) | Adapters that turn public datasets into development data | See folder |
| `analysis/` | Metrics, paired bootstrap over arrangements and binomial intervals | See folder |
| `configs/` | JSON settings for the camera rig, positions, arrangements and pipeline runs | See folder |
| `tools/` | Pipeline run driver, run watcher, freeze writer and summary tools | See folder |
| `tests/` | Unit tests with fixtures and golden files | See folder |
| `data/` | Scan and development-set records from 2026-11-04 (tabletop) | See folder |
| `references.bib` | Bibliography | See file |
| `pyproject.toml`, `uv.lock`, `.python-version` | Project environment. See [Setup](#setup). | Setup files |
| `.gitattributes`, `.gitignore` | Git settings | Setup files |
| `README.md` | This file | Current audit |

Raw datasets, run outputs (`runs/`) and model checkpoints stay outside Git.
Links into `runs/` in older notes do not resolve in a clone.

## Setup

Three setups exist. Use the smallest one that answers your question.

### 1. CPU checks of the reported numbers

Use Python 3.10 or later with NumPy and Pillow. The CPU recount needs no deep learning framework.
With [uv](https://docs.astral.sh/uv/), run the checks in an isolated environment from the repository root.

```sh
uv run --no-project --python 3.13.5 --with numpy==2.5.3 --with pillow==13.0.0 python paper/reproduce.py
```

The individual shell commands below also use Bash, `diff`, `unzip` and `sha256sum`.
`paper/recount.py` uses NumPy and Pillow. The replay, the exporter comparison and the STILL recount use only the Python standard library.
The figure programs also use Matplotlib. `paper/recount_calibration.py` also uses SciPy.

These versions ran the CPU commands in this README on 7 December 2026, on a Jetson Orin Nano:

| Package | Version |
| --- | --- |
| Python (`python3`) | 3.10.12 |
| NumPy | 1.21.5 |
| Pillow | 9.0.1 |
| Matplotlib | 3.5.1 |
| SciPy | 1.8.0 |

The README of the STILL comparison package asks for Python 3.11 or later. The STILL recount passed on 3.10.12.

### 2. Full project environment

Install [uv](https://docs.astral.sh/uv/). Then run this command in the repository root.

```sh
uv sync
```

The file `.python-version` pins CPython 3.13.5. The file `pyproject.toml` requires Python `>=3.13,<3.14`.

The file `pyproject.toml` limits resolution to `sys_platform == 'linux' and platform_machine == 'aarch64'`. The environment does not resolve on x86.
It pins `torch>=2.12,<2.13` and `torchvision>=0.27,<0.28` from the PyTorch CUDA 13.0 wheel index, and `ultralytics==8.4.163`.
On 7 December 2026, `uv lock --check` and `uv sync --frozen --dry-run` passed on the Jetson Orin Nano. The author did not repeat the full install.

[docs/REPRODUCE.md](docs/REPRODUCE.md#3-software) gives the host list and install notes of the earlier study.

### 3. GPU inference and simulators

The author ran GPU inference on an NVIDIA GB10 (ASUS Ascent GX10) with PyTorch 2.12.1+cu130 and Transformers 5.17.0.
The author rendered with Isaac Sim 6.2.0.0 and MuJoCo 3.17.0. NVIDIA supports Isaac Sim 6.2 on the GB10, not on the Jetson.
This README adds no install steps for these tools. Use the documents that give the commands and model revisions:

- [paper/README.md](paper/README.md#reproduce-the-main-comparison) for the main comparison and the STILL comparison.
- `software/README.md` inside the [scoring supplement](https://github.com/Adithya-Rajendran/cmpe249-active-verification/releases/download/scene-memory-audit-v1/Rajendran-scene-memory-supplement.zip) for the Qwen and geometry scorers.
- `README.md` inside the [trained STILL comparison package](notes/figures/2026-11-20-still-verifier/trained-still-comparison.zip) for the STILL inference.
- [docs/REPRODUCE.md](docs/REPRODUCE.md#33-the-gb10-isaac-sim-env-renders) for the Isaac Sim environment of the earlier study.

## Training, evaluation and inference

**Models used as released.** The audit trained and fine-tuned no model.
Zero-shot Qwen3.5-9B serves as the reader. The STILL result uses the authors' released seed-2 weights, `oran9er/STILL-Qwen3.5-9B`.

Dense geometry uses VGGT for pose and depth. Both geometric methods use DINOv2 features and YOLO-World detections for the appearance and obstruction checks.

STILL uses Pi3 to project the reference box into the revisit. The comparison package pins the STILL and Pi3 revisions in `settings.json`.
[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) · [STILL weights](https://huggingface.co/oran9er/STILL-Qwen3.5-9B/tree/81d9373e1dd9c07c537d5fb2436b36a26a2206b4)

**Fitted in this project.** The STILL decision thresholds come from the ten development layouts.
They use 800 balanced queries, and the project locked them before it scored the 16 main layouts.
The primary place threshold is 0.00071. [STILL note](notes/2026-11-20-trained-still.md)
The earlier view-selection study fitted a learned view ranker with `verify/ranker.py`. The fitted models and their commands are in [frozen/](frozen/README.md).
[docs/REPRODUCE.md](docs/REPRODUCE.md) describes that study.

**Evaluation.** The CPU recount checks the saved decisions, comparison tables and timing records.
The [results table](#reproduce-the-reported-numbers) maps each claim to a file and a command.

**Fresh inference.** New inference needs a GPU and the downloaded image archives.
Follow [Reproduce the trained STILL comparison](paper/README.md#reproduce-the-trained-still-comparison) for STILL.
Follow `software/README.md` in the scoring supplement for zero-shot Qwen and the geometric methods.

## Reproduce the reported numbers

Run `python3 paper/reproduce.py` for the full sequence. For individual checks, run the commands below from the repository root.

| Result in the paper | Value | Evidence file | Command |
| --- | --- | --- | --- |
| Queries in the main panel | 1,280 on 16 layouts | `paper/evidence/summary.json` (`n`, `layouts`) | A |
| Clear removals detected after a 6 cm shift and a 3° turn, Isaac Sim, homography to dense geometry | 67/80 to 76/80 | `paper/evidence/summary.json` (`engines.isaac`, `primary`) | A |
| The same, MuJoCo | 63/80 to 78/80 | `paper/evidence/summary.json` (`engines.mujoco`, `primary`) | A |
| New false deletions of dense geometry | 2, both on MuJoCo shelves | `paper/evidence/independent-evaluator/criteria.json` (`newly_wrong_definite_all_cases`) | A and B |
| Identical MuJoCo pairs | 88. Homography gives UNKNOWN on all 88. Dense geometry deletes both states on 1. | `paper/evidence/still-exact-pairs.csv` | C |
| Homography | 378/640 removals detected, 1 false deletion | `paper/evidence/still-comparison-counts.csv` | C |
| Dense geometry | 399/640 detected (241 missed), 2 false deletions | `paper/evidence/still-comparison-counts.csv`, `paper/evidence/reader-comparison.json` | A and C |
| Zero-shot Qwen3.5-9B | 419/640 detected (221 missed), 51 false deletions | `paper/evidence/still-comparison-counts.csv`, `paper/evidence/reader-comparison.json` | A and C |
| Fine-tuned Qwen (STILL) | 462/640 found (178 missed), 36 false deletions | `paper/evidence/still-comparison-counts.csv` | C |
| STILL deletes both states of an identical pair | 11 of 88 pairs | `paper/evidence/still-exact-pairs.csv` | C |
| The 834 queries that the original registration check admitted (a filter applied after scoring) | Qwen: 419 detected and 51 false deletions. STILL: 405 detected and 1 false deletion. | `paper/evidence/still-comparison-counts.csv` (`old_registration_pass`) | C |
| Qwen false deletions with the whole target visible | 47 of 51 | `paper/evidence/queries.csv` | E |
| Qwen by camera pose, original then moved | 29 and 22 false deletions. The registration gate withheld 112 and 109 actual removals. | `paper/evidence/queries.csv` | H |
| Retrospective replay, homography, 640 blocker-placed starts | 196 correct at the start stop, 292 with the mask-assisted choice, 319 at the ceiling | `paper/evidence/archived-stop-replay.txt` (section A) | D |
| Re-test 1, corridor and workshop, removals found / false deletions of 256 removed and 256 kept | VGGT gate + STILL 120/0. STILL with no VGGT gate 122/0. Homography 126/5. Dense geometry 120/9. Zero-shot Qwen 133/16. | `paper/evidence/retests/corridor-workshop/counts.csv` | F |
| Re-test 2, level shelf, primary set of 96 removed and 96 kept | VGGT gate + STILL 51/0. STILL with no VGGT gate 66/12. Homography 53/0. Dense geometry 52/3. Zero-shot Qwen 56/8. | `paper/evidence/retests/level-shelf/counts.csv` | F |
| Re-test 2, replication set of 64 removed and 64 kept | VGGT gate + STILL 35/2. Homography 37/1. | `paper/evidence/retests/level-shelf/counts.csv` | F |
| Median seconds per query on the GB10 workstation | Homography 0.098, dense geometry 0.511, zero-shot Qwen 1.322 (all 1,280 queries) and 1.398 (the 834 queries where Qwen ran) | `paper/evidence/latency.txt` | G |
| STILL reader time | 958 crops in 210.3 s. Pi3 was not timed. | `paper/evidence/still-inference-timing.txt` | H |
| Peak GPU memory in the re-run of 11 December 2026, one sample each second | Homography 1,165 MiB, dense geometry 7,723 MiB, zero-shot Qwen 25,317 MiB, STILL 19,607 MiB (18,419 MiB before the whole-scene pass) | `paper/evidence/gpu-memory/runs-and-memory.csv` and the four sample files in that folder | H |
| Earlier view-selection test of 6 November, removals found of 400 | Geometric order 326, fixed order 329, learned ranker 336, untrained left-or-right rule 336. No false deletion in 800 kept episodes. | `notes/2026-11-12-posthoc-review.md`, `notes/2026-11-06-test-results.md` | H |

Command A rebuilds the paired estimates and the removal counts from the saved decisions.

```sh
python3 paper/recount.py | diff - paper/evidence/summary.json
python3 paper/recount.py --removals | diff - paper/evidence/reader-comparison.json
```

Command B compares the two independent analysis programs.

```sh
python3 development/paper_audit/compare_exports.py paper/evidence paper/evidence/independent-evaluator \
  --homography baseline_200 --dense geometry --registered vggt_qwen
```

Command C recounts the STILL comparison in a temporary folder. The parentheses keep your shell in the repository root.

```sh
(
set -e
evidence="$PWD/paper/evidence"
package="$PWD/notes/figures/2026-11-20-still-verifier/trained-still-comparison.zip"
work_dir=$(mktemp -d)
unzip -q "$package" -d "$work_dir"
cd "$work_dir"
python3 evaluate.py calibrate . "$evidence/exploratory-decisions.csv"
python3 evaluate.py evaluate . "$evidence/queries.csv" "$evidence/pairs.csv"
python3 raw_recount.py . "$evidence"
sha256sum --check SHA256SUMS.txt
diff counts.csv "$evidence/still-comparison-counts.csv"
diff exact-pairs.csv "$evidence/still-exact-pairs.csv"
)
```

Command D replays the archived answers with a reference at each stop.

```sh
python3 paper/archived_stop_replay.py | diff - paper/evidence/archived-stop-replay.txt
```

Command E prints the false-deletion counts by target exposure.

```sh
python3 paper/reader_controls.py
```

Command F reruns the saved evaluator of each re-test on the exported scores. It compares four output files with the saved files.

```sh
python3 paper/rebuild_retest.py corridor-workshop
python3 paper/rebuild_retest.py level-shelf
```

Command G recomputes the median seconds per query.

```sh
python3 paper/latency.py | diff - paper/evidence/latency.txt
```

Command H runs 109 checks against the evidence for the main text and the appendices.
For the 6 November test, it checks the values against the two tracked notes. The episode records of that test are not in Git.

```sh
python3 paper/check_report_numbers.py
```

On 7 December 2026 on the Jetson Orin Nano, A, B, C, D and E each passed in under one second.
A `diff` that prints nothing means a match. B ends with "All decision, input, pair and primary interval comparisons agreed."
Command C prints `OK` for every file in `SHA256SUMS.txt` and then prints nothing. Command E printed `false_deletions` 51, `fully_exposed_errors` 47 and `fully_hidden_errors` 4.

Command F printed `identical` for each of the four files of both re-tests. Command G printed nothing.
On 14 December 2026, command H ended with `All 109 checks passed.`
None of the commands changed a file that Git tracks.

To rebuild the visibility figure and `paper/evidence/answers-by-visibility.csv`, run `python3 paper/draw_visibility.py`.
It ran in 1.7 s and left every tracked file unchanged.
The commands for the image archives, the calibration recount and the LaTeX build are in [paper/README.md](paper/README.md).

## Run the tests

Run the suite from the root of a Git clone. The pipeline tests call `git archive` and need the commit history.
The historical shelf checks include the NumPy version in their arrangement hashes.

```sh
uv run --no-project --python 3.13.5 \
    --with numpy==2.5.3 --with opencv-python-headless==5.0.0.93 \
    --with pillow==13.0.0 --with mujoco==3.17.0 \
    python -m unittest discover -s tests -t .
```

On 14 December 2026 the suite ran 1,032 tests in 326 seconds. It reported no failures and 11 skips.
The run used a local clone of `aa8c392` with the submission changes and the package versions above.
Four tests needed the data share, three needed local run files and one needed CUDA, weights and a camera image.
Three optional checks require `CMPE249_GOLDEN_SLOW=1`.

The shelf tests still check the generator and renderer when the data share is offline.
Only the tests in `TestShareFiles` need that share.
`tests/test_pipeline_test_specs.py` only compares the share path as text.

## When a hidden box looks gone

A yellow outline marks a gelatin box on a simulated MuJoCo shelf. A panel hides the box in one revisit and covers its empty spot in the other.

![MuJoCo shelf PAM01 at stop P5 with a moved camera. The marked reference precedes the pixel-identical “object hidden” and “object removed” revisits.](docs/figures/mujoco-hidden-removed.png)

Each verifier received the earlier image, the target box and one revisit. The two revisits match pixel for pixel. Both passed Qwen’s alignment check. Qwen answered `REMOVED` twice. Homography and dense geometry each answered `UNKNOWN` twice. Acting on Qwen’s answer would erase a valid memory in the scene where the box stayed.

### Simulation results

The three original verifiers could answer `PRESENT`, `REMOVED` or `UNKNOWN`. Homography aligned the images with one transformation. Dense geometry mapped individual points. Both used the same decision rule after alignment. When dense geometry could align enough of the remembered location, Qwen inspected the images and local crops.

The table covers all 1,280 queries across both simulators. Removals found counts the removals among all 640 removed targets, including cases where the verifier abstained. A false deletion erases one of the 640 targets that stayed.

| Verifier | Removals found | False deletions |
| --- | ---: | ---: |
| Homography | 378/640 (59.1%) | 1/640 (0.16%) |
| Dense geometry | 399/640 (62.3%) | 2/640 (0.31%) |
| Zero-shot Qwen3.5-9B | 419/640 (65.5%) | 51/640 (7.97%) |
| Fine-tuned Qwen (STILL), registered crop (later comparison) | 462/640 (72.2%) | 36/640 (5.63%) |

Qwen found 20 more removals than dense geometry and falsely deleted 49 more kept objects. On 47 of Qwen’s 51 false deletions, the entire target remained visible. The other four targets were fully hidden. Seven false deletions came from unchanged MuJoCo images. Both geometric methods correctly kept the object on all 80 unchanged controls. [Full counts by simulator](paper/evidence/still-comparison-counts.csv) · [Per-query decisions](paper/evidence/queries.csv)

After inspecting the original results, the researcher calibrated the authors’ fine-tuned STILL verifier on ten separate layouts and scored the archived images. Its 36 false deletions involved 28 fully hidden targets and eight partly visible targets. [Comparison and example crops](notes/2026-11-20-trained-still.md) · [Reproduce the STILL comparison](paper/README.md#reproduce-the-trained-still-comparison)

The primary test compared the two geometric methods on clear removals after a 6 cm camera shift and a 3° turn. Dense geometry raised detections from 67/80 to 76/80 in Isaac Sim and from 63/80 to 78/80 in MuJoCo. It avoided homography’s one false deletion but introduced two others. Qwen detected 80/80 clear removals in Isaac Sim and 79/80 in MuJoCo. Its initial capability check used only clear views. [Geometric results](paper/evidence/summary.json) · [Qwen comparison](paper/evidence/reader-comparison.json)

At 50% to below 90% exposure, homography answered 31 of 56 queries correctly. Dense geometry answered four correctly and abstained on the other 52.
Both states use the target exposure in the paired kept view. Five layouts supplied these positions. [Answers by visibility](paper/evidence/answers-by-visibility.csv)

### Why match the pairs?

Both simulators fully hid the target at the same 88 positions. MuJoCo produced identical images, target boxes and instructions across the two states at all 88. A definite answer must be wrong in one scene.

In Isaac Sim, all 88 hidden pairs differed. On a 0–255 scale, the median whole-image mean absolute RGB difference was 0.293. On 80 unchanged views with the blocker parked, the median was 0.309.

In four of five separate calibration views, a patch outside the target and blocker brightened after removal on both repeats. This is consistent with indirect lighting. The fixed capture order prevents identifying the cause for individual pairs. [Pixel measurements](paper/evidence/hidden-pair-pixels.txt) · [Tabletop example](paper/figures/isaac-hidden-patch.pdf)

Homography abstained on all 88 identical pairs. Dense geometry called both states `REMOVED` on one pair. The geometry check returned `UNKNOWN` on 84 pairs before Qwen ran. Qwen answered `REMOVED` on all eight calls from the four remaining pairs. Across both simulators, geometry stopped 446 queries. Qwen itself chose `UNKNOWN` on two of its 834 calls.

We also revisited the shelf with the camera leveled. The panel still hid the box, but the geometry check now stopped both queries before Qwen saw them. From straight ahead, the system also reported a fully visible marker removed once in each simulator. [Shelf-angle experiment with pictures](notes/2026-11-18-level-shelf.md)

For the full study, read the [paper](paper/Rajendran-counterfactual-scene-memory.pdf). To check the example yourself, open the [saved image hashes and answers](paper/evidence/fresh-illustration.json).

*The figure uses YCB object models by Berk Calli and colleagues from the BOP collection of YCB-Video models. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)*

The [evidence guide](paper/README.md) explains how to reproduce the results. The [study protocol](development/paper_audit/PROTOCOL.md) records the comparison rules. Protocol and results first appeared in Git together.

## Does this happen beyond the shelf?

We tested a sliding door, a power drill and a bleach bottle in eight new corridor layouts.
In MuJoCo, the geometry check stopped all eight oblique closed-door pairs before Qwen ran.
From straight ahead, Qwen called the object removed in both identical images on seven of eight layouts.
Isaac Sim also hid the object, but its images differed across the two states.
Qwen correctly detected all 24 clear removals in Isaac and 20 of 24 in MuJoCo. [Corridor results and pictures](notes/2026-11-18-corridor-transfer.md)

We repeated all eight layouts in a furnished workshop with a working sliding door.
The same frontal MuJoCo test gave zero false deletions in eight identical pairs. The geometry check stopped every call before Qwen ran.
On two robot camera mounts, Qwen called a fully visible drill removed four times in Isaac and twice in MuJoCo.
The homography baseline answered every open-door case correctly and waited on every closed-door case. [Workshop results and images](notes/2026-11-18-workshop-clearance.md)

A separate [mobile robot demonstration](development/workshop_realism/ROBOTICS.md) uses the workshop.

## Completed simulation audit

A missing detection does not establish removal. The target can remain behind an occluder.
The verifier returns PRESENT, REMOVED or UNKNOWN from a reference image and one revisit image.
REMOVED means absent from the remembered region under the stated task assumptions. It does not mean absent from the whole scene.

The image verifier checks separate evidence for presence and removal.
An agreement veto can reject its errors. A conditional cascade can add answers where it abstains.
The evaluation measures unsupported answers and useful correct answers together.

The earlier veto and cascade proposals stopped because the project could not validate broader visual support labels.

The same researcher designed the layouts, chose the evaluation rules and scored the verifiers. The measured error rates describe these scenes. A future study could change only the memory verifier on an independently designed RoboDojo grasp task in Isaac Sim. A vision-language model could call a grasp routine, with cuRobo planning the motion. Task success would show whether erasing a valid memory costs the robot a grasp. [RoboDojo](https://arxiv.org/abs/2607.04434) · [Code as Policies](https://arxiv.org/abs/2209.07753) · [cuRobo](https://arxiv.org/abs/2310.17274)

| Read | Purpose |
| --- | --- |
| [Standalone introduction](CASE_STUDY.md) | Illustrated case study for a first reading |
| [Paper](paper/Rajendran-counterfactual-scene-memory.pdf) | Paired simulation audit, zero-shot Qwen results and the STILL follow-up |
| [Document guide](docs/README.md) | Current research documents and historical records |
| [Proposal](docs/PROPOSAL.md) | Research question, contribution and closest work |
| [Method](docs/METHOD.md) | Inputs, labels, decision rule and controls |
| [Evaluation plan](docs/EVALUATION_PLAN.md) | Data, comparisons, metrics and readiness checks |
| [Stress experiment](development/stress/PROTOCOL.md) | Declared camera levels, labels, controls and execution checks |
| [Research update](notes/2026-11-17-research-and-stress-plan.md) | Closest work and corrections to the earlier interpretations |
| [Stress execution](notes/2026-11-17-stress-execution.md) | Completed smoke, AI label audit and full rendering status |
| [Scoring and label review](notes/2026-11-17-scoring-and-label-review.md) | Completed controls, independent recount and label qualification |
| [Paired simulator results](notes/2026-11-17-cross-sim-pilot.md) | Fixed controls, one certified ambiguous error, and the recurring tabletop failure |
| [RGB geometry results](notes/2026-11-18-rgb-geometry-comparison.md) | Tabletop gains, two shelf errors and the decision to stop this version |
| [Visual support qualification](notes/2026-11-18-support-label-qualification.md) | Blinded Terra judgments, independent evidence review and all 32 image examples |
| [Locating the object first](notes/2026-11-18-label-localization.md) | Matched instructions, both simulator outcomes and the visual evidence for all 30 cases |
| [Simulator evaluation plan](development/cross_sim/PLAN.md) | Adapter qualification and decision rules for the paired simulator studies |
| [VA-TAMP review](notes/2026-11-17-va-tamp-and-simulation-scope.md) | Prior-work overlap, candidate contribution and simulation scope |
| [Freeze policy](docs/FREEZE_POLICY.md) | Development, release conditions and historical records |
| [Label audit](notes/2026-11-16-development-support-audit.md) | Support labels, ambiguous fragments and review limits |
| [Development pilot](notes/2026-11-16-development-pilot.md) | Completed runs, failed baseline qualification and next decisions |

## Earlier development

Early physical-camera photos checked the capture setup. The final evaluation used simulation images throughout.

The first study tested camera view selection. That study is complete, with important limits in its design.
The final study tested whether the images support a decision about a remembered object.
The first development pilot is complete. Its model verifier failed an obvious kept-target control.

The camera-displacement run is complete. Guard controls recover many abstentions without added physical errors.
AI support judgments remain provisional after qualification and a repeated audit.

The paired pilot tested 1,200 queries in Isaac Sim and MuJoCo. The wider alignment guard gave 803 correct answers and one false removal.
RGB geometry resolved all 25 clear tabletop removals at the largest displacement in each simulator.
It made two new false removals in one shelf setup. The declared rule ends this version.

In a separate label pilot, Terra identified all four partly visible kept objects per simulator.
It abstained on all four partly occluded removals in each simulator and failed qualification.

On four fresh layouts, asking Terra to locate the object first recovered two partial removals in MuJoCo and zero in Isaac.
Only MuJoCo passed qualification.
The fixed-camera calibration detected every parked-blocker change and missed its required partial yield in both engines.

The final study measured simulator outcomes. Physical-camera transfer and general visual support on unequal images remain unmeasured.

## Earlier view-selection study

The [completed study](https://github.com/Adithya-Rajendran/cmpe249-active-verification/tree/b81ded23d6710bf792e96ac53b5104fce6b177a1) ended at `b81ded2`.
The historical tag `simulation-freeze-1` identifies the [original freeze commit](https://github.com/Adithya-Rajendran/cmpe249-active-verification/tree/6d0ed94a73a20ff41549a2383b07f0358bf69ad9).
The later audit does not replace its results.

| Record | Purpose |
| --- | --- |
| [Frozen results](notes/2026-11-06-test-results.md) | Original declared comparisons |
| [Post-hoc review](notes/2026-11-12-posthoc-review.md) | Later analyses and interpretation limits |
| [Historical freeze](docs/FREEZE.md) | Original manifest and runbook |
| [Freeze addenda](docs/FREEZE_ADDENDA.md) | Exceptions, later analyses and closure |
| [Historical experiment plan](docs/EXPERIMENT_PLAN.md) | Original study only |
| [Historical reproduction guide](docs/REPRODUCE.md) | Original software and data pipeline |
| [Document snapshots](docs/archive/2026-11-16-reset/ARCHIVE.md) | Previous README and proposal |

The later project treated the earlier test data as development evidence.

## Existing software

| Folder | Existing function |
| --- | --- |
| [capture](capture/README.md) | Camera capture and acquisition checks |
| [perception](perception/README.md) | Image evidence and reference matching |
| [verify](verify/README.md) | Replay, old selectors and the shared stopping rule |
| [sim](sim/README.md) | Scene generation, rendering and geometric labels |
| [development](development/README.md) | Completed studies and development tools |
| [public_data](public_data/README.md) | Development data adapters |

The historical code implements the completed study. Its pinned files and results remain unchanged.
The [development runner](development/pilot/README.md) implements controls and arrangement-level analysis.
The pilot uses existing simulator images. It does not establish an implemented robot-memory system or a method advantage.

## Project lessons

The retrospective explains how baseline checks, access to external data and advance decision rules shaped this project. [Read the lessons](notes/2026-11-19-lessons.md) · [Printable page](notes/2026-11-19-lessons.pdf)

## AI assistance

AI tools assisted with literature review, software, analysis and document preparation.
The researcher must verify the sources, experimental records and final claims.
The existing submission files remain historical records of the original proposal.
