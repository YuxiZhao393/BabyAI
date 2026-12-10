#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ ! -f "$REPO_ROOT/assets/demo/BabyAI_Demo_Narrated_1080p.mp4" ]]; then
  echo 'Restore the optional demo pack first; its audio track is reused. See docs/ARTIFACTS.md.' >&2
  exit 1
fi
bash "$REPO_ROOT/scripts/run.sh" "$REPO_ROOT/scripts/render_demo.py"
ffmpeg -v error -y -i "$REPO_ROOT/runs/demo/visuals.mp4" \
  -i "$REPO_ROOT/assets/demo/BabyAI_Demo_Narrated_1080p.mp4" \
  -map 0:v:0 -map 1:a:0 -c:v copy -c:a copy -t 40 -movflags +faststart \
  "$REPO_ROOT/runs/demo/BabyAI_Demo_Narrated_1080p.mp4"
