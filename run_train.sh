#!/usr/bin/env bash
# Two-stage: precache (writes .flux2_cache.pt next to each image) then DeepSpeed bf16 train.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export PATH="$ROOT/.venv/bin:$PATH"

# Limit glibc malloc arenas (PyTorch + DeepSpeed use many threads); helps cap host RSS growth.
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"

export NUM_GPUS="${NUM_GPUS:-2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

# Optional explicit override (highest priority after env already set).
if [[ -n "${FLUX2_CUDA_HOME:-}" ]]; then
  export CUDA_HOME="${FLUX2_CUDA_HOME}"
fi

# DeepSpeed imports run a CUDA op compatibility probe that requires a *full* CUDA Toolkit:
# CUDA_HOME must exist and contain bin/nvcc (PyTorch wheels alone are not enough).
ensure_cuda_home_for_deepspeed() {
  if [[ -n "${CUDA_HOME:-}" ]] && [[ -x "${CUDA_HOME}/bin/nvcc" ]]; then
    return 0
  fi
  if [[ -n "${CUDA_HOME:-}" ]]; then
    echo "[run_train] WARNING: CUDA_HOME=${CUDA_HOME} is missing bin/nvcc; will search elsewhere." >&2
    unset CUDA_HOME
  fi
  if command -v nvcc &>/dev/null; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
    return 0
  fi
  local d _nvcc
  for d in /usr/local/cuda /opt/cuda; do
    if [[ -x "${d}/bin/nvcc" ]]; then
      export CUDA_HOME="$d"
      return 0
    fi
  done
  shopt -s nullglob
  for d in /usr/local/cuda-*; do
    if [[ -d "$d" && -x "${d}/bin/nvcc" ]]; then
      export CUDA_HOME="$d"
      shopt -u nullglob
      return 0
    fi
  done
  shopt -u nullglob
  if [[ -n "${CONDA_PREFIX:-}" ]]; then
    if [[ -x "${CONDA_PREFIX}/bin/nvcc" ]]; then
      export CUDA_HOME="${CONDA_PREFIX}"
      return 0
    fi
    _nvcc="$(find "${CONDA_PREFIX}" -type f -path '*/bin/nvcc' 2>/dev/null | head -1 || true)"
    if [[ -n "${_nvcc}" ]]; then
      export CUDA_HOME="$(dirname "$(dirname "${_nvcc}")")"
      return 0
    fi
  fi
  return 1
}

if ! ensure_cuda_home_for_deepspeed; then
  echo "ERROR: DeepSpeed 在导入时需要完整的 CUDA Toolkit：CUDA_HOME 下必须有 bin/nvcc。" >&2
  echo "仅有 NVIDIA 驱动或 PyTorch 自带的 CUDA 运行时不够，请任选其一：" >&2
  echo "  - 从 https://developer.nvidia.com/cuda-downloads 安装 Toolkit，然后例如：" >&2
  echo "      export CUDA_HOME=/usr/local/cuda-12.8" >&2
  echo "  - Ubuntu 示例: sudo apt install nvidia-cuda-toolkit  （再确认 nvcc 路径并设置 CUDA_HOME）" >&2
  echo "  - Conda 示例: conda install -c nvidia cuda-nvcc  （成功后常可 export CUDA_HOME=\"\$CONDA_PREFIX\"）" >&2
  echo "  - 或在本仓库运行前: export FLUX2_CUDA_HOME=/path/to/cuda" >&2
  exit 1
fi
echo "[run_train] CUDA_HOME=${CUDA_HOME}"

DEEPSPEED_BIN="${ROOT}/.venv/bin/deepspeed"
TORCHRUN_BIN="${ROOT}/.venv/bin/torchrun"
if [[ ! -x "${DEEPSPEED_BIN}" ]]; then
  echo "ERROR: missing ${DEEPSPEED_BIN} (run: uv sync)" >&2
  exit 1
fi

if [[ "${SKIP_PRECACHE:-0}" != "1" ]]; then
  "${TORCHRUN_BIN}" --nproc_per_node="${NUM_GPUS}" "${ROOT}/precache.py" --config "${ROOT}/config/train_config.json"
else
  echo "[run_train] SKIP_PRECACHE=1 - skipping precache.py"
fi

# One line: avoids broken line-continuation (CRLF / stray spaces) that makes shell run ``train.py`` alone.
"${DEEPSPEED_BIN}" --num_gpus="${NUM_GPUS}" "${ROOT}/train.py" --config "${ROOT}/config/train_config.json" --deepspeed_config "${ROOT}/config/ds_config.json"
