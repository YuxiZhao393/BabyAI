#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
TASK_OUTPUT="${1:-$REPO_ROOT/runs/reproduction}"
for variant in baseline film spatial_attention; do
  fractions=(1.0)
  if [[ "$variant" != film ]]; then fractions=(0.2 0.5 1.0); fi
  for fraction in "${fractions[@]}"; do
    for seed in 0 1 2; do
      bash "$REPO_ROOT/scripts/run.sh" -m babyai_project.train --variant "$variant" --seed "$seed" --fraction "$fraction" --output-root "$TASK_OUTPUT"
    done
  done
done
# Freeze the complete planned set before evaluating any final environment seed.
for variant in baseline film spatial_attention; do
  fractions=(1.0)
  if [[ "$variant" != film ]]; then fractions=(0.2 0.5 1.0); fi
  for fraction in "${fractions[@]}"; do
    case "$fraction" in 0.2) TASK_PERCENT=020 ;; 0.5) TASK_PERCENT=050 ;; 1.0) TASK_PERCENT=100 ;; esac
    for seed in 0 1 2; do
      TASK_RUN="$TASK_OUTPUT/$variant/fraction_$TASK_PERCENT/seed_$seed"
      bash "$REPO_ROOT/scripts/run.sh" -m babyai_project.evaluate --checkpoint "$TASK_RUN/checkpoint.pt" --output "$TASK_RUN/evaluation"
    done
  done
done
bash "$REPO_ROOT/scripts/run.sh" -m babyai_project.analyze --runs-root "$TASK_OUTPUT" --output "$TASK_OUTPUT/analysis"
