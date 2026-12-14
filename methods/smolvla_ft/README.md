# smolvla_ft — SmolVLA fine-tuned per robot (scoreboard v0)

The first full benchmark v2 run with a real VLA (Dec 13–14, 2026; benchmark commit `946d8ed`, manifest
`206cd644…`). It is a test baseline, not a tuned method. The run used these files from its run folder before
they were in git. `common.py`, `policy.py`, `train.py` and `tasks.json` are byte-identical to what ran. Only the
paths in `py` and `submission.yaml` changed afterwards, and 3 rescored episodes came out identical.

## What it is
- `lerobot/smolvla_libero@1611e7bf` (lerobot 0.5.2). Its inputs are camera1 = agentview, camera2 = wrist (128 px), the 8-number state
  (eef position, axis-angle, gripper) and the benchmark instruction. It returns a 50-step chunk, of which 10 are executed.
- **Base** (Panda, and K = 0 on the targets): 6,000 steps on the 500 released Panda demos, one per seed.
- **K checkpoints**: start from the seed's base and run 1,500 steps. Each batch is half Panda demos and half the held-success
  episodes among the first K practice episodes of every task on that robot (filtered self-imitation).
- Only the action expert and projections train (~100M of 450M parameters); the VLM is frozen, so it fits in 24 GB.

## Files
| File | Purpose |
|---|---|
| `submission.yaml` | benchmark submission (`python:` points at this folder's `py`) |
| `py` | wrapper: lerobot conda env + `LD_LIBRARY_PATH`, offline HF cache at `/mnt/data-hdd/hf_cache` |
| `policy.py` | `make_policy(checkpoint)` → `reset` / `act` |
| `train.py` | base and K fine-tunes |
| `common.py` | state and image conversions between the benchmark and lerobot/libero conventions |
| `tasks.json` | demo file, benchmark instruction and demo instruction per task |

Needs the lerobot conda env (`/home/vlakbnn/miniconda3/envs/lerobot`, with `num2words` installed). The model
weights (`lerobot/smolvla_libero` and `SmolVLM2-500M-Video-Instruct`) come from the shared HuggingFace cache
`/mnt/data-hdd/hf_cache`. `python:` in `submission.yaml` must be absolute, so it names this repo's path.

## One change during the run
At 16:37 UTC on Dec 13, `train.py` was changed to skip crashed practice episodes. Nine practice episodes had
crashed on GPU memory when the machine was shared; they count toward K but carry no data. The base checkpoints
had already been trained by then, and the change only affects how practice data is read, so they would be
identical with either version. All 24 K checkpoints were trained with this version.
