# Optional model weights and demo video

The Git repository includes code, the small expert dataset, training histories, raw evaluation CSVs, result tables, figures and a demo preview. It does not track model binaries or video files. The local working folder may still contain these ignored files.

Separate zip files are supplied alongside the core repository zip. When publishing, the owner can attach them to a GitHub Release and add the resulting download links here. No external download URL has been invented or uploaded automatically.

## Model weights

`babyai-language-grounding-models.zip` contains 21 selected checkpoints:

- **9 baseline models:** 3 data budgets × 3 initializations.
- **3 FiLM models:** full data × 3 initializations.
- **9 spatial-attention models:** 3 data budgets × 3 initializations.

Each archive entry starts with `results/runs/`; unpack from the repository root:

```bash
unzip -n /path/to/babyai-language-grounding-models.zip -d .
python3 scripts/check_repository.py
bash scripts/run.sh -m babyai_project.verify --require-weights
```

Weights are needed for direct policy evaluation, recomputing held-out predictions and policy replay. They are not needed to retrain models, inspect raw results, recompute result tables or plot figures. The public hashes and expected paths are in `results/checkpoints.json` and `results/optional_artifact_manifest.json`.

## Demo video

`babyai-language-grounding-demo.zip` contains the narrated 1080p MP4. Its entry starts with `assets/demo/`:

```bash
unzip -n /path/to/babyai-language-grounding-demo.zip -d .
python3 scripts/check_repository.py
```

The preview, English captions, narration text and visual-generation source metadata remain in Git. The video is only required to watch the finished clip or reuse its audio with `scripts/build_demo.sh`.

Both packs restore ignored files without adding them to the Git index. Do not use `git add -f` on them if keeping the main repository lean. The default scientific verifier reports missing optional checks explicitly; `--require-weights` fails if any model is missing.
