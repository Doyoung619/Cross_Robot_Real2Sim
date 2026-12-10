#!/usr/bin/env bash
# Build the shared, read-only benchmark environment.
#
#   bash scripts/setup_bench_env.sh            # build envs/bench-v1 from requirements-bench.txt, write the lock
#   bash scripts/setup_bench_env.sh --locked   # rebuild exactly from requirements-bench.lock
#
# The environment is never edited after it is built: to change it, bump BENCH_ENV
# (bench-v2, ...) and build a new one next to it.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${XR2S_DATA_ROOT:-/mnt/data-hdd/cross_robot_real2sim_data}"
BENCH_ENV="${BENCH_ENV:-bench-v1}"
ENV_DIR="$DATA_ROOT/envs/$BENCH_ENV"
PY=/usr/bin/python3.10
export UV_LINK_MODE=copy

if [[ -e "$ENV_DIR" ]]; then
  echo "$ENV_DIR already exists; environments are never modified. Use a new BENCH_ENV name." >&2
  exit 1
fi
mkdir -p "$DATA_ROOT/envs"
uv venv --python "$PY" "$ENV_DIR"
if [[ "${1:-}" == --locked ]]; then
  uv pip install --python "$ENV_DIR/bin/python" --no-deps -r "$ROOT/requirements-bench.lock"
else
  uv pip install --python "$ENV_DIR/bin/python" -r "$ROOT/requirements-bench.txt"
  uv pip install --python "$ENV_DIR/bin/python" --no-deps 'robosuite==1.4.0' 'hf-libero==0.1.3'
  uv pip freeze --python "$ENV_DIR/bin/python" > "$ROOT/requirements-bench.lock"
fi
# robosuite private settings for a shared, read-only environment.
SITE="$("$ENV_DIR/bin/python" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
cat > "$SITE/robosuite/macros_private.py" <<'EOF'
# Written by scripts/setup_bench_env.sh for the shared, read-only benchmark environment.
# Shared machine: /tmp/robosuite.log may belong to another account, so file logging is off.
FILE_LOGGING_LEVEL = None
# The environment is read-only after build, so numba must not try to write its cache.
CACHE_NUMBA = False
EOF
# The repository code is not installed into the shared environment: each checkout
# adds its own src/ to PYTHONPATH (see src/cross_robot_real2sim/standard_bench/runtime.py).
uv pip check --python "$ENV_DIR/bin/python" || echo "uv pip check reported issues (see above)" >&2
"$ENV_DIR/bin/python" -I -c "import mujoco, robosuite, libero; print('mujoco', mujoco.__version__, 'robosuite', robosuite.__version__)"
echo "Built $ENV_DIR. Lock it read-only after acceptance with: chmod -R a-w '$ENV_DIR'"
