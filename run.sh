#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python="$root/.venv/bin/python"
[[ -x "$python" ]] || { echo 'Run ./setup.sh first.' >&2; exit 1; }
site="$("$python" -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"
cuda="$site/nvidia/cuda_nvcc"
[[ -x "$cuda/bin/ptxas" ]] || { echo 'Missing CUDA compiler wheel. Run ./setup.sh first.' >&2; exit 1; }
libraries=""
for directory in "$site"/nvidia/*/lib; do
  if [[ -d "$directory" ]]; then libraries="${libraries:+$libraries:}$directory"; fi
done
export LD_LIBRARY_PATH="$libraries${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$cuda/bin:$PATH"
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_cuda_data_dir=$cuda"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$root/assets/jax-cache}"
export FORCE_QWENVL_VIDEO_READER=decord
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
if [[ "${1:-}" == mask-demo ]]; then
  shift
  exec "$python" "$root/mask_demo.py" "$@"
fi
exec "$python" "$root/demo.py" "$@"
