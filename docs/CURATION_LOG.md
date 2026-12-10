# Curation log — 2026-12-10

## Scope

Created a separate, portable repository focused on baseline, FiLM and spatial attention. The original experiment directories, installed environment, old presentation/report files and unrelated projects were left unchanged.

Included 21 selected model checkpoints,42 raw evaluation tables with 300 episodes each, original train/validation curves, the shared 5,000-episode expert dataset, final-list statistics, figures, eight selected failure/demo trajectories and the latest narrated video.

Excluded smoke/browser checks and their outputs, old result versions and evaluation lists, unused model families/ablations, repeated historical baseline copies, environment directories, downloaded TTS models, old delivery archives and course-owned templates. No claim is made that the released three-method subset was the only historical experiment.

## Code and records

- Consolidated data generation, models, training, evaluation, statistics, plots and qualitative replay into `babyai_project`.
- Preserved the original learning kernels, model tensor names, initialization, expert data order and checkpoint selection. New runs write to fresh output directories; published results are read-only.
- Repacked checkpoints with unchanged tensors and public metadata. Removed internal host/user paths and redundant historical source snapshots. Original and new checkpoint hashes are both indexed.
- Recomputed aggregate results and paired intervals from the selected raw CSVs. Figures use the same lists and explicit model-seed uncertainty. Low-data FiLM results are not invented or imported from another list.
- Added English technical documentation, figures, source notices, setup/run wrappers, Git ignore rules and a dependency-free integrity workflow. No licence or author identity was assigned on the owner's behalf.

## Validation

- All 21 checkpoints: strict loading and bit-identical logits against the original implementation on all 1,860 held-out observations.
- All 3 methods: complete seed-0, full-data retraining produced identical selected epochs, validation/held-out metrics and parameter tensors.
- Those 3 policies: reran 300 S6 and 300 S7 episodes each; all 1,800 episode rows matched the original records.
- Regenerated 5,000 expert episodes / 18,415 transitions; arrays, episode table, splits and nested subsets matched.
- Replayed all 8 qualitative traces / 227 actions, matching actions, positions, directions, rewards and termination. Failure images were regenerated from these traces.
- Checked all 21 held-out metrics, checkpoint rules and recomputed result tables. Verified Python/shell/XML syntax, local documentation links, artifact hashes and absence of internal absolute paths.

Structured evidence is in `reproduction_verification.json` and `qualitative_verification.json`. Temporary re-training/evaluation outputs and validation scripts are outside the released repository. No dependency installation or environment modification was needed; validation reused the matched environment read-only. No operation used port 17897.

## Git upload profile revised

Model weights and video extensions are now ignored and removed from the Git index, while their local files remain untouched. The core archive contains code, data, training/evaluation records, tables and key figures. All 21 checkpoints and the narrated MP4 are supplied in separate optional zip packs for Release attachments.

Core integrity checks and statistics work without these optional files. Present optional assets are hash-checked; missing neural rechecks are reported explicitly. Full model verification uses `--require-weights`. The core and optional hash manifests are separate.
