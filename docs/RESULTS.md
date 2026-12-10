# Results and interpretation

All values below come from the released raw CSVs. `python -m babyai_project.analyze` recomputes the tables. Success and accuracy are shown as percentages here; the CSV columns ending in `rate` or `accuracy` are proportions. Paired-comparison columns ending in `_pp` are already in percentage points.

## Full-data comparison

| Model | S6 success (%) | S7 transfer success (%) | Held-out action accuracy (%) | Mean S6 return | Median successful S6 length |
|---|---:|---:|---:|---:|---:|
| Baseline | 74.11 ± 0.84 | 64.56 ± 1.58 | 81.54 ± 0.19 | 0.6475 ± 0.0080 | 4 steps |
| FiLM | 83.11 ± 1.35 | 67.00 ± 5.24 | 86.54 ± 1.37 | 0.7348 ± 0.0065 | 4 steps |
| Spatial attention | 79.56 ± 6.99 | 67.33 ± 9.39 | 85.27 ± 3.18 | 0.7036 ± 0.0640 | 4 steps |

The ± values are sample SD over three training initializations, not episode-level SD or95% CI. Each policy uses300 V2 layouts per task. The two online secondary metrics are S6-only; held-out accuracy uses the separate500 S6 expert episodes/1,860 actions. Each policy's successful-length median is4; this does not imply equal success or equal tail behaviour.

FiLM's S6 gain is+9.00pp with an unadjusted paired95% t interval[6.13,11.87]pp. Attention's mean gain is+5.44pp with interval[−12.26,23.15]pp. FiLM's S7 gain interval is[−14.47,19.36]pp; attention's is[−20.35,25.91]pp. The small independent sample of three trained policies limits precision, especially for transfer.

![Main results](../assets/figures/main_results.png)

## Data efficiency

| Training episodes | Baseline S6 (%) | Attention S6 (%) | Baseline S7 (%) | Attention S7 (%) |
|---:|---:|---:|---:|---:|
| 800 | 67.44 | 67.78 | 45.11 | 35.89 |
| 2,000 | 71.67 | 76.56 | 57.78 | 51.00 |
| 4,000 | 74.11 | 79.56 | 64.56 | 67.33 |

These are three-initialization means on the same V2 lists at each budget. The plot includes sample SD. Attention's gain is task- and data-dependent: low-data S7 transfer falls despite the positive full-data mean. The release contains no FiLM low-data runs on this list and does not substitute scores from earlier lists.

![Data efficiency](../assets/figures/data_efficiency.png)

## Training and mission-level evidence

![Losses](../assets/figures/learning_curves.png)

Loss curves are unsmoothed and stop at the actual executed epoch. Solid lines are training, dashed lines are validation. Checkpoint selection uses validation **accuracy**, not the lowest plotted loss.

![Mission breakdown](../assets/figures/mission_breakdown.png)

Cells show each method's success difference from baseline, averaged over three initializations. `n` is the number of distinct layouts in that colour/object cell per initialization. The same symmetric colour scale is used throughout. Small cells are noisy; these are descriptive differences without cell-wise significance claims.

## Failure cases

The demo includes a recovery and a counterexample:

| Layout | Baseline | FiLM |
|---|---|---|
| Seed 5000006, blue box | Turning loop; timeout 36 | Success in 5 steps; return 0.875 |
| Seed 5000050, green box | Success in 6 steps; return 0.850 | Repeated blocked forward moves toward a red key; timeout 36 |

Three additional FiLM failures have the target visible throughout the 36-step episode but end facing a same-colour object of another type:

| Environment seed | Instruction target | Final front object | Final full-map view (analysis only) |
|---:|---|---|---|
| 5000101 | Red ball | Red box | ![Red-ball failure](../assets/failures/film_5000101_final.png) |
| 5000287 | Grey ball | Grey key | ![Grey-ball failure](../assets/failures/film_5000287_final.png) |
| 5000292 | Green ball | Green key | ![Green-ball failure](../assets/failures/film_5000292_final.png) |

These are observed trajectory facts, not proof that a particular token, channel or internal mechanism caused the failure. Another retained example, seed 5000036, never brings the grey-ball target into view and spends 35 actions turning. It motivates a separate exploration/memory test rather than assuming all errors are visual grounding errors.

All eight selected traces are in `results/qualitative_cases.jsonl.gz`. They are chosen for inspectability, not as an estimate of case frequency. Regenerate and verify their final images with:

```bash
bash scripts/run.sh -m babyai_project.replay --output runs/qualitative_replay
```

## Recorded compute and time

The original jobs used CPU only, generally 4 allocated CPUs / 8 GB RAM, with up to three seed processes and one PyTorch thread per process. The released timing records are original measurements; queue wait and installation are not included. Evaluation duration includes simulator stepping and logging, not only neural-network inference.

| Model | Parameters | Completed epochs, seeds 0/1/2 | Selected epochs, seeds 0/1/2 | Training seconds, seeds 0/1/2 |
|---|---:|---|---|---|
| Baseline | 211,911 | 24/30/24 | 19/29/19 | 25.46/31.68/25.28 |
| FiLM | 215,079 | 30/26/21 | 28/21/16 | 37.71/33.04/26.85 |
| Spatial attention | 212,967 | 23/30/30 | 18/30/27 | 27.39/36.72/36.75 |

Per-policy training/rollout durations for all budgets are in `results/tables/per_run.csv`; aggregate durations are in `summary.csv`. Model-size increments do not imply identical percentage changes in runtime. Three seeds and a small environment provide limited evidence for broader generalization.
