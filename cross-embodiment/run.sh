#!/usr/bin/env bash
set -euo pipefail
umask 077

if (( $# < 2 )); then
    printf 'Usage: %s RUN_ID ENTRYPOINT.py [ARGUMENT ...]\n' "${0##*/}" >&2
    exit 2
fi
project=$(cd -- "$(dirname -- "$0")" && pwd -P)
name=$1
entry=$2
shift 2
if [[ ! "$name" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Invalid run ID: %s\n' "$name" >&2
    exit 2
fi
if [[ "$entry" != /* ]]; then
    entry=$project/$entry
fi
entry=$(realpath -e -- "$entry")
if [[ "$entry" != "$project/"*.py || ! -f "$entry" ]]; then
    printf 'Choose a Python entry point within %s\n' "$project" >&2
    exit 2
fi
: "${CROSS_EMBODIMENT_RUN_ROOT:?Set CROSS_EMBODIMENT_RUN_ROOT to an existing directory on the data mount}"
: "${CROSS_EMBODIMENT_MOUNT:?Set CROSS_EMBODIMENT_MOUNT to the mounted data volume}"
: "${CROSS_EMBODIMENT_MATERIALS:?Set CROSS_EMBODIMENT_MATERIALS to the staged VLA runtime}"
python=$(command -v "${CROSS_EMBODIMENT_PYTHON:-python3}")
if [[ "$python" != /* ]]; then
    python=$PWD/$python
fi
CROSS_EMBODIMENT_MATERIALS=$(realpath -e -- "$CROSS_EMBODIMENT_MATERIALS")
CROSS_EMBODIMENT_RUN_ROOT=$(realpath -e -- "$CROSS_EMBODIMENT_RUN_ROOT")
CROSS_EMBODIMENT_MOUNT=$(realpath -e -- "$CROSS_EMBODIMENT_MOUNT")
export CROSS_EMBODIMENT_MATERIALS CROSS_EMBODIMENT_RUN_ROOT CROSS_EMBODIMENT_MOUNT
run=$("$python" -IB "$project/run_storage.py" "$CROSS_EMBODIMENT_RUN_ROOT/$name")
mkdir -- "$run"
"$python" -IB "$project/run_storage.py" "$run" >/dev/null
printf 'Run directory: %s\n' "$run"
exec >"$run/stdout.log" 2>"$run/stderr.log"
trap 'rc=$?; printf "%s\n" "$rc" > "$run/.exitcode.tmp"; mv -T -- "$run/.exitcode.tmp" "$run/exitcode"' EXIT

mkdir -- "$run/tmp" "$run/cache" "$run/wandb"
export CROSS_EMBODIMENT_RUN_DIR="$run"
export LIBERO_CONFIG_PATH="$run/libero-config"
export TMPDIR="$run/tmp" TMP="$run/tmp" TEMP="$run/tmp"
export XDG_CACHE_HOME="$run/cache" MPLCONFIGDIR="$run/cache/matplotlib"
export HF_HOME="$run/cache/huggingface" HF_HUB_CACHE="$run/cache/huggingface/hub"
export TORCH_HOME="$run/cache/torch" TORCH_EXTENSIONS_DIR="$run/cache/torch-extensions"
export CUDA_CACHE_PATH="$run/cache/cuda" WANDB_DIR="$run/wandb"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$project:$project/vendor/src:$project/vendor/scripts"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
cd "$run"
"$python" -u -B "$entry" "$@"
