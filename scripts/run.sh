#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY ftp_proxy FTP_PROXY
unset socks_proxy SOCKS_PROXY PIP_PROXY PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_TRUSTED_HOST
export NO_PROXY='*' no_proxy='*' PIP_CONFIG_FILE=/dev/null PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy MPLBACKEND=Agg
export XDG_CACHE_HOME="$REPO_ROOT/.cache" MPLCONFIGDIR="$REPO_ROOT/.cache/matplotlib"
export PYTHONPATH="$REPO_ROOT/src"
TASK_PYTHON="${BABYAI_PYTHON:-$REPO_ROOT/.venv/bin/python}"
if [[ ! -x "$TASK_PYTHON" ]]; then
  echo 'Create the local environment with scripts/setup.sh, or set BABYAI_PYTHON to a matching Python3.10 interpreter.' >&2
  exit 1
fi
exec "$TASK_PYTHON" -B "$@"
