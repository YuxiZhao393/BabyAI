# BabyAI: Language-Conditioned Vision

Behaviour cloning for **BabyAI-GoToLocal**, comparing a small CNN baseline with **FiLM** and **spatial attention** under a shared demonstration and training budget.

The repository contains the three model implementations, the fixed expert dataset, raw episode results, and scripts to reproduce training, evaluation and figures. It records **21 training runs and 12,600 closed-loop episodes**. Model weights and the demo video are **optional download packs**, excluded from Git. This is a focused subset of a broader exploration; the results below compare the three released methods.

![Main results](assets/figures/main_results.png)

## Results

All methods train on S6N3. Each checkpoint is evaluated on the same **300 unseen layouts per task**. Values are mean ± **sample SD over three training initializations**.

| Model | Parameters | S6N3 success (%) | S7N4 zero-shot success (%) | Held-out action accuracy (%) |
|---|---:|---:|---:|---:|
| Baseline | 211,911 | 74.11 ± 0.84 | 64.56 ± 1.58 | 81.54 ± 0.19 |
| FiLM | 215,079 | **83.11 ± 1.35** | 67.00 ± 5.24 | 86.54 ± 1.37 |
| Spatial attention | 212,967 | 79.56 ± 6.99 | 67.33 ± 9.39 | 85.27 ± 3.18 |

FiLM gains **9.00 percentage points** on S6N3, with a paired 95% t interval of **[6.13, 11.87] pp**. Attention has a positive mean gain with substantially larger seed variation. Transfer gains for both methods are uncertain. These three-seed results do not establish that FiLM is superior to attention.

[Detailed results](docs/RESULTS.md) · [Evaluation protocol](docs/PROTOCOL.md) · [Reproduction notes](docs/REPRODUCIBILITY.md) · [Upload guide](docs/PUBLISHING.md)

## Models

- **Baseline:** two 3×3 convolutions (16/32 channels), a mean-pooled 32-dimensional instruction embedding, a four-way direction encoding and a 128-unit action head. Output: seven action logits.
- **FiLM:** instruction-dependent scales and shifts inside both convolution stages: `ReLU((1 + gamma) * features + beta)`. The direct instruction input to the head is retained. Adds 3,168 parameters (+1.49%).
- **Spatial attention:** a 32-dimensional instruction query produces dot-product scores over 49 visual locations. Softmax weights gate the features before flattening. All spatial locations and the original head are retained. Adds 1,056 parameters (+0.50%).

Both modifications start with an identity modulation and the same shared tensors as the baseline. They are **separate policies**, not a combined model. [Editable SVG architectures](assets/architecture/)

## Quick start

The recorded environment uses **Linux, Python 3.10.22 and PyTorch 2.5.1+cpu**. No pretrained external policy or GPU is required.

```bash
# From the repository root. This creates a NEW local .venv.
bash scripts/setup.sh python3.10

# Check core files/data/results; verify optional weights if present.
python3 scripts/check_repository.py
bash scripts/run.sh -m babyai_project.verify

# Recompute tables and figures from the included raw evaluation CSVs.
bash scripts/run.sh -m babyai_project.analyze --output runs/analysis
bash scripts/run.sh -m babyai_project.plot --tables runs/analysis --output runs/figures
```

The installer uses the Tsinghua PyPI mirror and the official CPU PyTorch index. It refuses to alter an existing `.venv`. If a matching environment already exists, use `BABYAI_PYTHON=/path/to/python` with `scripts/run.sh`. The wrappers clear proxy settings.

### Evaluate a checkpoint (optional model pack)

First restore the model pack as described in [optional artifacts](docs/ARTIFACTS.md). Alternatively, use a checkpoint from your own training. Once the optional weights are available:

```bash
bash scripts/run.sh -m babyai_project.evaluate \
  --checkpoint results/runs/film/fraction_100/seed_0/checkpoint.pt \
  --output runs/film_seed0_evaluation
```

This runs exactly 300 S6N3 and 300 S7N4 episodes. It writes per-episode CSVs, trajectories and timing. Published `results/` cannot be used as the output directory.

`bash scripts/run.sh -m babyai_project.verify --require-weights` requires and checks all 21 model files. Without this flag, missing optional weights are explicitly reported as skipped; core data/result checks still run.

### Train or reproduce the released experiment

```bash
# One complete full-data training run, with the recorded 30-epoch cap.
bash scripts/run.sh -m babyai_project.train \
  --variant film --seed 0 --fraction 1.0 --output-root runs/reproduction

# All 21 released conditions; train everything first, then evaluate.
# Use a fresh output root if the single-run example above was executed.
bash scripts/reproduce.sh runs/full_reproduction
```

Checkpoints use the best validation action accuracy, retaining the earliest tie. Early stopping uses patience five. New runs refuse to overwrite existing directories. No test success rate is used for checkpoint selection.

### Expert data

The small generated dataset is included: **5,000 successful expert episodes / 18,415 actions**, split into **4,000 train / 500 validation / 500 held-out episodes**. Data-efficiency subsets contain 800, 2,000 and 4,000 training episodes; validation and held-out data stay fixed. Splits and hashes are in `data/manifest.json`.

```bash
# Optional: regenerate the expert data into a NEW directory.
bash scripts/run.sh -m babyai_project.data --output runs/regenerated_data
```

The release includes low-data baseline and attention runs. FiLM has only full-data results on this evaluation list; no missing FiLM low-data measurements are inferred or mixed in from another list.

## Demo and failure evidence

[Optional narrated 1080p video](docs/ARTIFACTS.md#demo-video) · [English captions](assets/demo/captions.srt)

![Demo preview](assets/demo/poster.png)

The demo shows a FiLM recovery and a counterexample on identical layouts. Repeated failure actions 10–35 are explicitly omitted, and the real step-36 timeout is shown. Full maps and target outlines are analysis-only; the policy receives its own current symbolic local observation. English narration is synthetic. Selected examples illustrate behaviour, not its frequency.

Saved trajectories for eight selected cases, including at least three visible-target language-grounding failures, are in `results/qualitative_cases.jsonl.gz`. [Failure analysis](docs/RESULTS.md#failure-cases)

```bash
# Optional visual rebuild using verified states and the supplied narration.
# Requires FFmpeg and the Cantarell font used by the renderer.
bash scripts/build_demo.sh
```

## Repository layout

```text
src/babyai_project/  models, expert generation, training, evaluation, statistics, plots
configs/            one fixed experiment configuration
data/               shared expert arrays, episode metadata, splits and hashes
results/runs/       21 training records, learning curves and raw evaluation CSVs
results/tables/     recomputed per-run, aggregate, paired and mission-level results
assets/             figures, editable architectures and demo preview/source metadata
docs/               protocol, result interpretation, compute and reproduction evidence
scripts/            environment setup, run wrappers, reproduction and integrity checks
```

New experiments and caches belong in ignored `runs/` and `.cache/`. Weight/video extensions are also ignored; restoring the optional packs does not add them to Git. The snapshot omits discarded runs, temporary browser/smoke outputs, old result versions, duplicate exports, installed environments and course-owned templates. The original local experiment workspace is not needed to use this repository.

## Sources and use

Environment and expert: [Farama MiniGrid](https://github.com/Farama-Foundation/Minigrid). Mechanisms: [FiLM](https://arxiv.org/abs/1709.07871), [BabyAI platform](https://arxiv.org/abs/1810.08272). This baseline follows the course's small CNN/mean-embedding specification; it does not reproduce the original BabyAI paper's architecture or benchmark score.

See [third-party notices](THIRD_PARTY.md). A licence for the project-authored code, generated data and checkpoints has not been selected; no additional licence grant is implied. AI assistance was used for implementation, verification, figures and documentation.
