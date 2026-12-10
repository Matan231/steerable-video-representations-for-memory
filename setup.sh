#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
profile="${1:-qa}"
if [[ "$profile" != qa && "$profile" != encoder && "$profile" != masking ]]; then
  echo 'Usage: ./setup.sh [qa|encoder|masking]' >&2
  exit 2
fi
command -v uv >/dev/null || { echo 'Install uv from https://docs.astral.sh/uv/getting-started/installation/ and retry.' >&2; exit 1; }
if [[ "$(uname -s)-$(uname -m)" != Linux-x86_64 ]]; then
  echo 'This release targets Linux x86-64 with an NVIDIA GPU.' >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.13 .venv; fi
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0' 'torchvision==0.23.0'
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python setup_assets.py "$profile"
