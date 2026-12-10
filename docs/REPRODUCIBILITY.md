# Reproduction and provenance

## What is frozen

The release records seven conditions, each with three training initializations: baseline and spatial attention at20/50/100% training data, and FiLM at100%. There are 21 model records, 42 raw episode CSVs and 12,600 evaluated episodes. The 21 weight files are an optional download, not Git-tracked. All metrics use the same final display lists.

`results/checkpoints.json` indexes the optional portable checkpoints. Each Git-tracked run record preserves the original `history.csv`, training/held-out metrics, per-episode outcomes and recorded rollout duration. `results/source_provenance.json` records original artifact hashes. Downloadable checkpoints were repacked to remove internal machine names, old source paths and redundant historical metadata. **Every state-dict key and parameter/buffer tensor was checked unchanged.** A repacked file has a new file hash; the original hash is retained separately.

The model, data and training code is consolidated into one Python package. The repository does not import another local project, use sibling virtual environments automatically or require the old experiment layout. Shared model-state names are retained so the learned functions remain identical.

## Verification

```bash
# Standard library only: hashes, checkpoint inventory and 300-seed raw CSV lists.
python3 scripts/check_repository.py

# Experiment environment: dataset isolation, identity initialization, selected
# epochs and statistics. Present optional weights also get checked.
bash scripts/run.sh -m babyai_project.verify

# After restoring the model pack: require all 21 checkpoint/held-out checks.
bash scripts/run.sh -m babyai_project.verify --require-weights
```

The recorded one-time checks used during curation are in `reproduction_verification.json`. They compare the released implementation to the original recorded experiment, including complete seed-0 training of all three models and closed-loop replay of both evaluation tasks. Timing is expected to depend on the machine; tensor/episode equivalence is checked separately from timing.

`results/artifact_manifest.json` covers the core tracked artifacts. `results/optional_artifact_manifest.json` covers21 weights and one video, checking them only when present. Restoring files from the optional packs therefore enables full model checks without changing the Git upload set. See [artifact instructions](ARTIFACTS.md).

Changing code or training hyperparameters can change exact results. The supplied environment versions and CPU execution are the reference. No GPU is needed. Setup scripts create a new environment and refuse to modify an existing one. All network wrappers remove proxies; they do not use port 17897.

## Data regeneration

The included data are small and ready for use. Regeneration is optional and writes to a new directory:

```bash
bash scripts/run.sh -m babyai_project.data --output runs/regenerated_data
```

This uses official BabyAIBot, environment seeds starting at 0, split seed 20261020 and subset seed 4220. It stops after5,000 successful episodes. The original arrays, episode order, splits and nested subsets are the reproduction targets. Compare arrays and episode metadata rather than relying only on container-file timestamps across NumPy versions.

## What is intentionally outside the release

Other explored model families and earlier result versions are excluded. Course handbook/template files, slide-deck revision history, installed Python/TTS environments, downloaded speech models, browser checks and disposable execution logs are also excluded. Valid failures of the three released models are retained; they support the stated interpretation limits.

The canonical repository is [YuxiZhao393/BabyAI](https://github.com/YuxiZhao393/BabyAI). Clone it to retain the Git history; zip packaging excludes `.git`, caches and newly generated `runs/`. Rebuilding tables/figures does not modify raw results or checkpoints. Configure your own author identity when making new local commits.
