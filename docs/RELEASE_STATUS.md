# Validation and release status

## v1.2.1

This patch release includes the repaired dense-control training and loading entries,
public artifact provenance and manuscript mappings, and the pinned original
ProGen3 scoring entry. Source and archive metadata are linked from the
[GitHub release](https://github.com/GENTEL-lab/EVA/releases/tag/v1.2.1) and
[Figshare](https://doi.org/10.6084/m9.figshare.33490096.v4).

The dense repair at `0b247bc45573dce6c82dde570a1437de04625e04` passed
[Python 3.10/3.11 CPU CI](https://github.com/GENTEL-lab/EVA/actions/runs/34408601915).
The separate full-runtime dense check verified a parameter update, exact saved-weight
reload and rejection of multi-expert checkpoints; see [Dense control](DENSE_CONTROL.md).
The patch retains the frozen benchmark inputs and Hugging Face revisions.
The release commit receives the same CPU CI before tagging.

## Previous archive: v1.2.0

**v1.2.0** packages the reproducibility repairs and repository layout updates.
The source archive and its checksums are publicly available on
[Figshare](https://doi.org/10.6084/m9.figshare.33490096.v3) and in the GitHub release
assets. The archive contains all 753 tracked files at tag v1.2.0, commit
`9e8d63bbe4ab4a0c5cf2646164751b52e8a71462`. The public source ZIP matches the release
asset (SHA256 `e1441561c552b308e82f274a7fddf510484beac109e6fd1dbe305ad76ae0bc7b`).
Figshare version 3 corrects archive metadata and the licence to Apache-2.0;
the source ZIP is unchanged. Use the DOI above when citing the fixed source,
whose embedded citation metadata predates the final deposit.
The [GitHub release](https://github.com/GENTEL-lab/EVA/releases/tag/v1.2.0)
and `CITATION.cff` identify this software version. Models and datasets retain
their separately documented version identifiers.

## Repository layout validation: September 9, 2026

Commit `780f226` passed 146 regression tests and Python 3.10/3.11 CI. The
relocated benchmark notebook, CPU example, wheel installation outside the
checkout and container source installation passed. Both Milena modes completed
all 135 inputs, and pretraining, mid-training and fine-tuning checks verified
parameter updates and exact checkpoint reloads. The v1.2.0 release changes only
version and citation metadata and release documentation relative to that commit.

## Usability update validation: September 9, 2026

The updated Milena entry point was run twice on an idle A100-SXM4-80GB,
with the existing pinned runtime, one visible GPU and batch size 1. Each run
scored all 135 inputs, produced metrics and plots, and exactly matched the
saved fresh-prediction vector. Default mode returned **0**; the optional
strict-reference mode returned **2**. Scoring took about 12 seconds per run;
peak PyTorch-allocated GPU memory was 2.94 GiB.
The [dated reports](../examples/reproduction/release/usability_gpu_20260909/README.md)
record the source commit, file hashes, environment and both execution modes.

The expanded suite passed **139 tests** without skips in the existing Docker
runtime. Current Python 3.10/3.11 CPU jobs, source-archive execution, wheel
installation outside the checkout and CLI checks are available in
[GitHub Actions](https://github.com/GENTEL-lab/EVA/actions/workflows/cpu.yml).
The clean CPU environment also exposed an eager GPU-backend import in the
fine-tuning entry point; that import now occurs only during model construction.

## Earlier clean source-build validation: September 9, 2026

The source archive at `70c6c4f7aff2cf12210d8b280c1d4569ca22c0a0` was built in a
clean Docker environment. The subsequent `9b5d25a` commit added documentation
and validation records without changing runtime code or inputs.

| Check | Recorded result |
|---|---|
| Regression tests | 128 passed; none skipped or failed |
| Installation | `pip check` and all three installed CLI help commands passed |
| Synthetic training | Two steps per stage; pretrain/midtrain/fine-tune weights saved and reloaded exactly |
| Notebook | Three code cells executed in an independent kernel; optional custom predictions unconfigured |
| Milena inference | All 135 samples scored from the pinned public checkpoint |
| Archived calculations | Milena metric, SAE calculations and benchmark summary audit executed |

`examples/reproduction/release/clean_validation.json` records the commit and hashes.
The image used PyTorch 2.5.1/CUDA 12.4, Transformers 4.55.0 and MegaBlocks 0.7.0.
The base-image digest was
`sha256:14611869895df612b7b07227d5925f30ec3cd6673bad58ce3d84ed107950e014`.
Installation used the Aliyun PyPI mirror with pinned versions. GPU validation
used one idle A100 and batch size 1. This historical record does not automatically
validate later changes; current CPU checks run separately in GitHub Actions.

## Representative benchmark result

The complete 135-sequence Milena inference workflow produced a Spearman
correlation of **0.84**, reported to two decimal places. Its full-precision
value is 0.8394237924835843; the archived reference is 0.8360456283218484
(difference 0.0033781641617359748). Both round to 0.84, while the vectors and
full-precision metrics differ.

[Reproduction](REPRODUCTION.md) describes the workflow and optional
`--strict-reference` check. [Expected outputs](../examples/reproduction/milena_14b/expected/README.md)
provide the saved predictions, measurements and execution records.

## Validation scope

- Recovered comparison-model hashes are in the [resource index](OFFICIAL_MODEL_RESOURCES.md).
  Local checkpoints and user-generated predictions are supported. Exact paper
  runtimes, scoring implementations or checkpoint bindings remain unverified for
  some methods; file identities alone do not establish those correspondences.
- Training machinery is tested at small scale. The author dense-control source is now recovered and documented in
  [Dense control](DENSE_CONTROL.md); some paper-specific training/run bindings
  remain outside the bundled workflows.
- Some figure-specific input/command mappings and complete SAE generation
  outputs remain outside the bundled reproducible workflows.

The [software workflow coverage](PAPER_WORKFLOWS.md#software-workflow-coverage)
and paper workflow table identify the evidence and remaining scope. Historical notes are dated background records; use current guides
for present software behavior.

## Earlier source validation: September 5, 2026

This record describes the source-recovery snapshot based on commit
`07f4cb523ed5053f1ac11d79e4c524167b00bbdd`. At that time the repair was local and
unreleased. Subsequent publication and clean-build validation are recorded in
the dated sections above; the earlier pending status does not describe the
current release.

The existing validation runtime used Python 3.11, PyTorch 2.5.1+cu124,
Transformers 4.55.0, NumPy 2.0.2, FlashAttention 2.6.3, MegaBlocks 0.7.0,
SciPy 1.14.1 and ViennaRNA 2.7.0. This records the installed environment;
the current [installation guide](INSTALLATION.md) describes the supported build
and its PyTorch SDPA attention implementation.

| Historical check | Evidence and scope |
|---|---|
| Historical EVA-1.4B Milena inference | All 135 records scored. Both correlations round to 0.84. |
| Synthetic training | Trainer setup, forward/backward, two optimizer steps and exact DCP/PT save/reload exercised; current commands are in [Reproduction](REPRODUCTION.md#additional-training-and-steering-checks). |
| SAE training and steering | Small 21M/layer-1 training checks and a separate historical 1.4B/layer-13 Pepper check. The latter reproduced the recorded no-steer/0x sequences, structures and scores, with 238 loaded tensors verified. [SAE reproduction](SAE_REPRODUCTION.md) defines the single-case scope. |
| Essentiality | CPU recomputation of ten 95,538-record position groups and the corrected GC join; input dependencies and differences are in [Essentiality reproduction](ESSENTIALITY_REPRODUCTION.md). |
| Comparison interface | Tiny random RNA-MLM forward/save/reload and protocol/input validation; execution on released competitor weights is a separate validation. |

The recovery records cover 93 benchmark source/data files, 42 additional
historical 1.4B files and 110 SAE source/data files, plus the essentiality
manifest. Historical code retains its archived behavior. The earlier
nine-candidate inventory and later local 49-label coverage inventory describe
different snapshots, not completed model benchmarks. The OpenRNA revision
`103c79aab4d625828721a25ab98be51763c326bb` identifies the public dataset snapshot;
it does not reconstruct the training split of every historical run.

Local delivery evidence was recorded under
`code_revision/validation_20260905_round2/`: `eva_repair.patch`,
`repair_manifest.json` and `clean_delivery_verification.json` describe reconstruction
of the source ZIP from the baseline; `full_regression_final.log` records the
existing-image suite. These delivery files are not bundled public downloads in
this checkout. The current public archive identities and later clean-image
results are listed above. Historical pending clean-build, dense-source,
ProGen3-source and code-DOI statements are superseded by those dated records and
by [Dense control](DENSE_CONTROL.md) and the
[ProGen3 source index](BENCHMARK_ENTRY_INDEX.md#progen3-source-identity).

For a new image validation, the run record includes the completed build, image
identity, installed dependency versions, `pip check`, entry-point checks and
test results for the same source snapshot. Source integrity, software execution
and agreement with a historical numerical result are recorded separately.
