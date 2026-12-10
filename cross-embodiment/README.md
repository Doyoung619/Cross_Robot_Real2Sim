# Panda → GR1 cross-embodiment benchmark

This package compares how controllers and adaptation methods transfer a frozen LIBERO-trained SmolVLA policy from a Franka Panda arm to the right arm of a fixed-body Fourier GR1. The target uses the native GR1 right-arm joints and a Robotiq85 parallel gripper in MuJoCo.

| Workflow | LIBERO-Goal task | Methods |
| --- | --- | --- |
| Main comparison | `put_the_bowl_on_the_plate` | Ours-Diag, Ours-Affine, Ours-Memory, Ours-Posture, fixed SmolVLA, ECG-SmolVLA, DCC-SmolVLA, ECC-SmolVLA |
| Exploratory plate pilot | `push_the_plate_to_the_front_of_the_stove` | Ours-Affine, fixed SmolVLA, frozen STRAP-DINO/SmolVLA LoRA reference |

## Reproduce on another server

1. Stage the pinned runtime and task inputs in a shared project folder. [Asset inventory, checksums, and folder layout](docs/ASSETS.md)
2. Create the Python environment on the code disk and run `check_runtime.py` through the mounted-storage launcher. [Setup and runbook](docs/RUNBOOK.md)
3. Screen the Panda policy, seal the GR1 scene bank, and run the methods on matched held-out scenes. [Evaluation protocol and metric definitions](docs/BENCHMARK.md)

Git tracks source, configuration, and documentation. The shared data volume holds model weights, simulator assets, datasets, checkpoints, videos, and logs. The launcher checks the configured mount before creating a run and writes `stdout.log`, `stderr.log`, and `exitcode` inside each run directory.

## Source map

| File | Role |
| --- | --- |
| `run.sh`, `run_storage.py`, `check_runtime.py` | Mounted-storage launcher and runtime checks |
| `bowl_source.py`, `bowl_task.py`, `bowl_bank.py` | Source validation and calibration, task/controller setup, sealed initial scenes |
| `bowl_experiment.py`, `affine_response.py`, `reference/response_models.py` | Ours variants, fixed comparator, ECG schedule, and controller response fits |
| `ecg.py` | Successful-window classifier and flow-matching guidance |
| `bowl_random_source.py`, `bowl_cycle_experiment.py`, `bowl_cycles.py` | Random interaction data and the DCC/ECC maps |
| `bowl_batch_eval.py` | Supplemental frozen evaluation and batched inference checks |
| `preflight.py`, `panda_profile.py`, `pilot.py`, `first-pilot.json` | Exploratory plate-pushing workflow |
| `vendor/` | Compatibility snapshot from the parent project, with input paths made configurable |

The vendor revision and local changes captured in the snapshot are recorded in [source-revision.txt](vendor/source-revision.txt) and [source-worktree.txt](vendor/source-worktree.txt). The [benchmark protocol](docs/BENCHMARK.md) describes the VLA adaptations of the published baselines.
