# Runbook

Use a Linux host with an NVIDIA GPU, a working CUDA 12.4-compatible driver and EGL, Python 3.10, Git, Bash, tmux, and util-linux `findmnt`. The original environment used PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, MuJoCo 3.3.7, and NumPy 1.26.4. The installed robosuite 1.5.2 package provides the GR1 asset, while the staged simulator snapshot provides the compatible LIBERO runtime. [Runtime inputs](ASSETS.md)

## Install and configure

Open a Bash shell in the checkout. Keep the checkout and virtual environment on the code disk. Replace the example data mount and shared project folder with paths assigned on the host.

```bash
REPO=$(git rev-parse --show-toplevel)
BENCH="$REPO/cross-embodiment"
python3.10 -m venv "$BENCH/.venv"
export CROSS_EMBODIMENT_PYTHON="$BENCH/.venv/bin/python"
cd "$REPO"
"$CROSS_EMBODIMENT_PYTHON" -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  -r requirements-working-bootstrap.lock

export CROSS_EMBODIMENT_MOUNT=/srv/lab-data
SHARED="$CROSS_EMBODIMENT_MOUNT/cross-embodiment"
export CROSS_EMBODIMENT_MATERIALS="$SHARED/runtime/vla_readiness_20261113"
export CROSS_EMBODIMENT_RUN_ROOT="$SHARED/runs"
export CUDA_VISIBLE_DEVICES=0
findmnt --mountpoint "$CROSS_EMBODIMENT_MOUNT"
nvidia-smi
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
"$BENCH/run.sh" "runtime-$STAMP" check_runtime.py --checksums
```

The shared-storage operator creates `runs/` on the mounted volume before this check. Set `CROSS_EMBODIMENT_MOUNT_UUID` when the host should require a specific device UUID. Set `CROSS_EMBODIMENT_GR1_XML` only when the native GR1 assets were staged independently of the Python environment. A run ID names an exclusive output directory. Use a new ID for each launch.

## Launch through tmux

Define this Bash helper once in your shell, or submit the corresponding `run.sh` command through the lab scheduler using the same environment. Use the GPU allocation shown by the scheduler. CUDA and EGL device selection must point to the allocated device.

```bash
SOCKET="cross-embodiment-$USER"
R="$CROSS_EMBODIMENT_RUN_ROOT"
launch() {
  local id=$1
  shift
  tmux -L "$SOCKET" new-session -d -s "$id" env \
    CROSS_EMBODIMENT_MOUNT="$CROSS_EMBODIMENT_MOUNT" \
    CROSS_EMBODIMENT_MOUNT_UUID="${CROSS_EMBODIMENT_MOUNT_UUID:-}" \
    CROSS_EMBODIMENT_RUN_ROOT="$R" \
    CROSS_EMBODIMENT_MATERIALS="$CROSS_EMBODIMENT_MATERIALS" \
    CROSS_EMBODIMENT_PYTHON="$CROSS_EMBODIMENT_PYTHON" \
    CROSS_EMBODIMENT_GR1_XML="${CROSS_EMBODIMENT_GR1_XML:-}" \
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
    MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}" \
    "$BENCH/run.sh" "$id" "$@"
}
```

Read `"$R/<run-id>/stdout.log"` for progress and `stderr.log` for errors. Continue to a downstream step after its upstream `exitcode` reads `0` and its required results are present.

## Bowl-on-plate comparison

### Source screen and scene bank

```bash
CAMPAIGN="bowl-k100-$STAMP"
SOURCE="$CAMPAIGN-source"
launch "$SOURCE" bowl_source.py
```

Proceed after `"$R/$SOURCE/results.json"` reports `source_gate_passed: true` and the exit code is zero. The default screen uses 20 independent validation starts and 6 separate source calibration starts.

Choose `EVAL=20` for evaluation at each milestone in the method workers. Choose `EVAL=2` at this point to use the supplemental batched evaluation below. Use the same seed, budget array, and evaluation count in the bank and method workers.

```bash
EVAL=20
BUDGETS=(0 10 20 30 40 50 60 70 80 90 100)
BANK="$CAMPAIGN-bank"
SOURCE_RANDOM="$CAMPAIGN-source-random"
launch "$BANK" bowl_experiment.py --source-run "$R/$SOURCE" --seed 2 \
  --budgets "${BUDGETS[@]}" --evaluation "$EVAL" --prepare-only
launch "$SOURCE_RANDOM" bowl_random_source.py --episodes 100
```

### Run the methods

Once the source and bank stages have completed, launch the online methods. Submit sequentially if the GPU allocation cannot fit several resident policy copies. DCC/ECC also require the completed Panda random collection.

```bash
for variant in affine diag memory posture; do
  launch "$CAMPAIGN-$variant" bowl_experiment.py --source-run "$R/$SOURCE" \
    --state-bank "$R/$BANK" --seed 2 --budgets "${BUDGETS[@]}" \
    --evaluation "$EVAL" --methods "ours_$variant"
done
launch "$CAMPAIGN-ecg" bowl_experiment.py --source-run "$R/$SOURCE" \
  --state-bank "$R/$BANK" --seed 2 --budgets "${BUDGETS[@]}" \
  --evaluation "$EVAL" --methods ecg_smolvla static_ours
launch "$CAMPAIGN-cycles" bowl_cycle_experiment.py --source-run "$R/$SOURCE" \
  --source-random "$R/$SOURCE_RANDOM" --state-bank "$R/$BANK" --seed 2 \
  --budgets "${BUDGETS[@]}" --evaluation "$EVAL"
```

### Supplemental batched evaluation

This route starts with `EVAL=2` in the previous steps. The worker uses each ready frozen checkpoint and the two original results, then evaluates the remaining 18 scenes. The expanded bank must preserve the first two evaluation scenes and all adaptation states.

```bash
BANK20="$CAMPAIGN-eval20-bank"
launch "$BANK20" bowl_experiment.py --source-run "$R/$SOURCE" --seed 2 \
  --budgets "${BUDGETS[@]}" --evaluation 20 --prepare-only
```

After both banks finish, start the supplemental worker. The campaign prefix and method suffixes above let the worker find and verify each ready checkpoint. Use `--workers 8` to profile candidate batch sizes up to eight, or `--workers 18` to profile a batch covering all supplemental scenes on an exclusively allocated GPU.

```bash
launch "$CAMPAIGN-eval20" bowl_batch_eval.py --campaign "$R/$CAMPAIGN" \
  --source-run "$R/$SOURCE" --old-bank "$R/$BANK" --expanded-bank "$R/$BANK20" \
  --scenes 20 --workers 8
```

### Recovery and output checks

For an interrupted worker, reuse its original arguments with `--resume-from "$R/<interrupted-run>"` and a new run ID. Use suffixes such as `-affine-r1` or `-cycles-r1` so the supplemental worker finds the replacement. Restore happens in the new run directory. Recorded adaptation reservations retain their budget charge. Preserved valid control intervals replay into an uncommitted Ours state when the required signals are present.

At completion, check the expected `exitcode`, `completed.json`, and `metrics.json`. Compare the recorded evaluation scene hashes across methods for each K, and use the per-episode JSONL ledger to audit attempts and simulator interruptions. Read `runtime_verification.json` for the supplemental worker's renderer and batch checks. [Output fields and interpretation](BENCHMARK.md)

## Exploratory plate-pushing pilot

Set `PLATE_PRIOR` to the staged STRAP-DINO reference directory in the [asset layout](ASSETS.md). Use a fresh runtime check, then the source screen, and finally the plate pilot. The plate pilot validates the checkpoint and HDF5 digests and checks the new evaluation bank against the reference run's scene identities.

```bash
PLATE_PRIOR="$SHARED/prior/benchmark_pilot_k8_20261204T211801Z"
"$BENCH/run.sh" "plate-runtime-$STAMP" check_runtime.py \
  --checksums --plate-prior-run "$PLATE_PRIOR"
launch "plate-source-$STAMP" panda_profile.py --episodes 4
# After plate-source finishes and writes exitcode=0:
launch "plate-pilot-$STAMP" pilot.py \
  --source-results "$R/plate-source-$STAMP/source/results.json" \
  --prior-run "$PLATE_PRIOR"
```
