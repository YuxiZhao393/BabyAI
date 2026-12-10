#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$REPO_ROOT"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY ftp_proxy FTP_PROXY
unset socks_proxy SOCKS_PROXY PIP_PROXY PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_TRUSTED_HOST
export NO_PROXY='*' no_proxy='*' PIP_CONFIG_FILE=/dev/null
TASK_BASE_PYTHON="${1:-python3.10}"
TASK_PIP_MIRROR="${BABYAI_PIP_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"
if [[ -e .venv ]]; then
  echo 'Refusing to modify an existing .venv; use a new checkout or BABYAI_PYTHON.' >&2
  exit 1
fi
"$TASK_BASE_PYTHON" -m venv .venv
.venv/bin/python -m pip install --index-url "$TASK_PIP_MIRROR" pip==25.0.1 setuptools==75.8.0 wheel==0.45.1
.venv/bin/python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
.venv/bin/python -m pip install --index-url "$TASK_PIP_MIRROR" -r requirements.txt
.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv/bin/python -m pip check
