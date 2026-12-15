# Project documents

Start with the [paper and its guide](../paper/README.md). The paper is a counterfactual audit of when scene-memory verifiers erase real objects.
The [original experiment plan](EXPERIMENT_PLAN.md) and [2026-11-06 freeze](FREEZE.md) belong to an earlier view-selection study.
The freeze records file checksums for replay of that study.

## Simulation audit and earlier development

| Document | Purpose |
| --- | --- |
| [Paper and evidence](../paper/README.md) | Completed simulation audit, the two declared re-tests, manuscript source, figures and reproducible results |
| [Proposal](PROPOSAL.md) | Question, candidate contribution and closest research |
| [Method](METHOD.md) | Inputs, evidence requirements, verifier controls and limits |
| [Evaluation](EVALUATION_PLAN.md) | Labels, metrics, splits, comparisons and decisions |
| [Simulator plan](../development/cross_sim/PLAN.md) | Simulator qualification, paired comparison design and decision rules |
| [Paired simulator results](../notes/2026-11-17-cross-sim-pilot.md) | Fixed controls, exact-input ambiguity and target alignment on the same scenes |
| [RGB geometry comparison](../notes/2026-11-18-rgb-geometry-comparison.md) | Correct tabletop removals, two false shelf removals and the stop decision |
| [Reader instruction comparison](../notes/2026-11-18-label-localization.md) | Corroborated removals, missed evidence and the complete image casebook |
| [Freeze policy](FREEZE_POLICY.md) | Requirements for a future confirmatory study |
| [Development guide](../development/README.md) | Completed studies and software paths |
| [Project lessons](../notes/2026-11-19-lessons.md) | What to check before starting another research project |

Read the [completed scoring review](../notes/2026-11-17-scoring-and-label-review.md) before interpreting the method.
Read the [VA-TAMP review](../notes/2026-11-17-va-tamp-and-simulation-scope.md) for the current literature assessment.
The final evaluation used simulation only. The extra-view study ended at design. The final paper reports a separate replay of old images and two declared re-tests on archived images. [Re-test evidence](../paper/evidence/retests/README.md)

## Historical study and submissions

The [original experiment plan](EXPERIMENT_PLAN.md), [preregistration](SIM_PREREGISTRATION.md), [simulation amendment](SIMULATION_STUDY.md), [freeze](FREEZE.md) and [reproduction guide](REPRODUCE.md) describe the earlier completed view-selection study.
The preregistration and simulation amendment are checksum-bound historical records. Their pending-study language describes the time of writing.
The [freeze addenda](FREEZE_ADDENDA.md) and [post-hoc review](../notes/2026-11-12-posthoc-review.md) qualify its interpretation.
Their pinned files remain in place for reproduction.

The original [proposal PDF](CMPE249_Project_Proposal.pdf) and [Word document](CMPE249_Project_Proposal.docx) remain historical submission artifacts.
The [literature survey](LITERATURE_REVIEW.md), [novelty check](NOVELTY_CHECK.md) and [citation audit](CITATION_AUDIT.md) contain dated assessments.
Use the current proposal and dated research notes for the latest position.
The [archive index](archive/README.md) identifies superseded plans and handouts.

Raw datasets and run outputs remain outside Git.
Links into `runs/` resolve in the research workspace. They do not imply public access to raw evidence.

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
| [Frozen results](../notes/2026-11-06-test-results.md) | Original declared comparisons |
| [Post-hoc review](../notes/2026-11-12-posthoc-review.md) | Later analyses and interpretation limits |
| [Historical freeze](FREEZE.md) | Original manifest and runbook |
| [Freeze addenda](FREEZE_ADDENDA.md) | Exceptions, later analyses and closure |
| [Historical experiment plan](EXPERIMENT_PLAN.md) | Original study only |
| [Historical reproduction guide](REPRODUCE.md) | Original software and data pipeline |
| [Document snapshots](archive/2026-11-16-reset/ARCHIVE.md) | Previous README and proposal |

The later project treated the earlier test data as development evidence.
