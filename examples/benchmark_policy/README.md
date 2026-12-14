# Run a method on the benchmark

Step by step, from an empty folder to a results table. The rules behind each step are in
[`docs/05-benchmark-environment-spec.md`](../../docs/05-benchmark-environment-spec.md) (the spec); this
page only says what to do.

## 1. What you are scored on

- 10 tasks (spec §3). You train on the released Panda demos and are scored on the UR5e and the GR1, with
  the Panda as the reference robot.
- Score: held success (goal true for 1 s within 300 steps) from 50 fixed evaluation starts per task.
- Reported at K = 0, 10, 20, 50 and 100 practice episodes **per task** on each target robot, for 3 training
  seeds (spec §7.2, §10). Benchmark version 2.

## 2. Get the code

The benchmark runs only on the Beijing machine (Control-Learning-Beijing). Clone the repo into your own
folder there (you need access to the GitHub repo):

```
git clone git@github.com:Doyoung619/Cross_Robot_Real2Sim.git
cd Cross_Robot_Real2Sim
```

Everything else is already on the shared data disk, `/mnt/data-hdd/cross_robot_real2sim_data/`. Use it
as is; don't copy or change it:

| Folder | What it is |
|---|---|
| `envs/bench-v1` | the benchmark's Python, with the simulator installed |
| `libero/f13aa24a3da8/` | the LIBERO demos (step 6) |
| `libero_assets/`, `robot_assets/` | scenes, objects, and the UR5e and GR1 models |
| `banks/v2` | the fixed start states for practice and scoring |
| `submissions/` | every scoring run, from everyone (step 8 on); add to it, don't edit or delete |

Run every benchmark command from the repo root with the benchmark's Python. Don't install anything into it:

```
BENCH=/mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python
```

Your policy runs in **your own** Python (e.g. with PyTorch). It only needs numpy added.

Keep your practice runs and checkpoints on the data disk, e.g. in a folder of your own under
`/mnt/data-hdd/`. The home disk is nearly full, and a full grid's practice takes roughly 30–80 GB.

## 3. Copy the template

```
cp -r examples/benchmark_policy my_method
```

`policy.py` holds a placeholder policy to replace with your model, `submission.yaml` its declaration. The folder
can live anywhere; the commands below take its path.

## 4. Write the policy

In `my_method/policy.py`, replace the body of the class and keep `make_policy`:

- `make_policy(checkpoint)`: load your weights from `checkpoint` and return the policy.
- `reset(task_id, robot, instruction, seed)`: start of each episode. Use `seed` for any sampling.
- `act(obs)`: return one action `[7]` or a chunk `[T, 7]`.
  - `obs`: `agentview_rgb`, `wrist_rgb` (256×256×3, upright), `eef_pos`, `eef_quat`, `gripper_qpos`,
    `joint_pos`, `joint_vel`, `instruction`, `robot` (spec §5).
  - Action: Δx Δy Δz, Δrotation (axis-angle), gripper (−1 open, +1 close), each in [−1, 1] (spec §6).

## 5. Fill in `submission.yaml`

Every key is required (spec §11):

| Key | Put |
|---|---|
| `method` | a short name no one else uses; your scores go in `submissions/<method>/` |
| `interface` | `cartesian` |
| `access_level` | `obs`, or `privileged` if your practice episodes need object poses and contacts |
| `pretrained_model` | e.g. `lerobot/smolvla_libero@<revision>`, or `none` |
| `extra_data` | `none`, or what you used beyond the Panda demos (reported separately) |
| `checkpoint_rule` | how you pick the checkpoint, decided now, e.g. `last after 20k updates` |
| `practice_scope` | `all_tasks` (one model per robot learns from every task's practice, the usual choice for VLAs), `per_task` (one checkpoint per task), or `none` (no practice) |
| `actions_executed_per_query` | with chunks: how many actions to run before calling `act` again; else `1` |
| `entrypoint` | `policy:make_policy` (module:function, relative to this folder) |
| `python` | the path to **your** Python |

## 6. Train on the Panda demos

Training is your own code. The demos are LIBERO HDF5 files, 50 per task, in

```
/mnt/data-hdd/cross_robot_real2sim_data/libero/f13aa24a3da8/
    libero_goal/<task>_demo.hdf5    # the 3 LIBERO-Goal tasks
    libero_90/<task>_demo.hdf5      # the 7 LIBERO-90 tasks, e.g. KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet_demo.hdf5
```

The folder also holds the other 120 LIBERO tasks; use only the 10 benchmark tasks. To print the exact
10 files (run with `$BENCH`):

```python
import sys; sys.path.insert(0, "src")
from cross_robot_real2sim.standard_bench import runtime as rt
for task in rt.TASKS:
    print(task, rt.demo_path(task))
```

Use nothing else unless you declare it (`extra_data`, `pretrained_model`).

## 7. Practice on the target robot (K > 0)

Skip this for K = 0. Practice is **nested** (spec §7.2): make **one practice run of 100 episodes per task ×
robot × training seed**, and save a checkpoint after episodes 10, 20, 50 and 100. The checkpoint for K may
learn only from the run's first K episodes, so the K = 20 model has seen exactly 20 tries per task.

```
$BENCH -I scripts/adapt.py --run-dir runs/my_method/turn_on_the_stove/ur5e/seed0 --budget 100 \
    --submission my_method/submission.yaml --task turn_on_the_stove --robot ur5e --training-seed 0 \
    --checkpoint ckpts/base_seed0.pt --start 0
```

- Each call runs one counted episode and saves it to `<run-dir>/episodes/<n>.npz` (observations with
  camera images at 128×128, actions, success; plus object poses and contacts with
  `access_level: privileged`). Episode 101 is refused.
- `--starts 0-9` runs ten episodes with one checkpoint; `--start i` lets you update the model between
  episodes. Starts go in order: episode n uses start n (0, 1, 2, …); any other start is refused.
- A run folder belongs to one task, robot, method, training seed and benchmark version; anything else is
  refused. Like scoring, practice refuses to run if a benchmark file was changed.
- With `practice_scope: all_tasks`, train **one model per robot × K × seed** on the first K episodes of
  every task's run on that robot:

```
for seed in 0 1 2; do for robot in ur5e gr1_fixed; do
  # 1. practice: 10 tries on every task, then train the K = 10 model on all of them
  for task in <the 10 tasks>; do
    $BENCH -I scripts/adapt.py --run-dir runs/my_method/$task/$robot/seed$seed --budget 100 \
        --submission my_method/submission.yaml --task $task --robot $robot --training-seed $seed \
        --checkpoint ckpts/base_seed$seed.pt --starts 0-9
  done
  python my_method/train.py --base ckpts/base_seed$seed.pt --episodes 'runs/my_method/*/'$robot/seed$seed \
      --first 10 --seed $seed --out ckpts/$robot/K10_seed$seed.pt
  # 2. continue each run to 20 tries (starts 10-19, with the K = 10 model or the base one), train K = 20;
  #    then to 50 (starts 20-49) and 100 (starts 50-99) the same way
done; done
```

- With `per_task`, train one checkpoint per task instead, on that task's first K episodes.
- Never use another robot's practice, or more than the first K episodes, for the K checkpoint.

## 8. Try it first

A quick check on one task: 5 starts, with GIFs of the first 2. Every scoring run, this one included, is
saved in the shared folder `/mnt/data-hdd/cross_robot_real2sim_data/submissions/<method>/`. A run on fewer than 50 starts is partial and never counts.

```
$BENCH -I scripts/evaluate.py --submission my_method/submission.yaml --task turn_on_the_stove \
    --robot ur5e --checkpoint ckpts/base_seed0.pt --limit 5 --videos 2
```

**Scoring** runs a finished checkpoint on a task's 50 fixed evaluation starts and counts successes; nothing
is learned. Each (task, robot, K, seed) combination scored is a **cell**.

## 9. Score the whole grid

Make **every** checkpoint first, then score. Nothing from scoring may go back into training or into
choosing a checkpoint.

```
$BENCH -I scripts/evaluate_grid.py --submission my_method/submission.yaml \
    --checkpoint-template 'ckpts/{robot}/K{K}_seed{seed}.pt' --jobs 4
```

- That template is for `all_tasks` (one model for every task). With `per_task`, put `{task}` in it:
  `'ckpts/{robot}/{task}/K{K}_seed{seed}.pt'` (`{task}` uses `__` for `/`).
- `{K}` is `none` on the Panda (scored once per seed). The Panda and K = 0 paths are your base model
  (no practice): make them symlinks to `ckpts/base_seed<seed>.pt`.
- `--jobs 4` scores 4 cells at the same time, each in its own process with its own copy of your model
  (4× the GPU memory). More jobs is faster until the GPU or CPU is full.
- What a full grid takes:

  | | `all_tasks` | `per_task` |
  |---|---|---|
  | Checkpoints | 3 base + 24 | 3 base + 240 |
  | Practice episodes | 6,000 | 6,000 |
  | Scored cells (× 50 episodes) | 330 | 330 |

- It refuses to start if any checkpoint is missing, or if a benchmark file was changed.
- Results go to `/mnt/data-hdd/cross_robot_real2sim_data/submissions/<method>/grid_<UTC>/`, one folder per cell. Run as many grids as you like;
  each gets its own folder.
- If it is interrupted, `--resume <that grid folder>` runs only the unfinished cells.
- `--tasks`, `--robots`, `--budgets` and `--seeds` select a subset.

## 10. Make the results table

```
$BENCH -I scripts/summarize_grid.py /mnt/data-hdd/cross_robot_real2sim_data/submissions/<method>/grid_<UTC>
```

This writes `README.md`, `table.json` and `chart_success_vs_K.png` into the grid folder. The table has
success per robot and K (mean over tasks), per task, and per seed with 95% intervals.

## 11. Report your result

When a grid is final, send its folder path to Aditya. `evaluate_grid.py` prints it at the end, e.g.

```
/mnt/data-hdd/cross_robot_real2sim_data/submissions/my_method/grid_20261215T101500Z
```

If you ran seeds or tasks in separate grids, send every folder. The final graph is built from the
folders sent (`scripts/compare_methods.py`); other runs stay in the folder but are not in the graph.

## 12. What makes a result not count

- A changed benchmark file. Practice and the evaluator refuse to run (`--allow-unsealed` forces a run,
  marked `sealed: false`). The table leaves out unsealed runs and runs on fewer than 50 starts.
- A checkpoint chosen by looking at evaluation results.
- Data or pretrained models used but not declared.

## 13. Versions and the scoreboard

Every evaluated version of a method gets one row on the shared scoreboard: its code commit, its score, and
whether it beat the best version so far. The source of truth is
`/mnt/data-hdd/cross_robot_real2sim_data/scoreboard/versions.jsonl`. `README.md` and `chart.png` next to it
are regenerated from it. The folder is created `1777` and its files `666`, so every user's grids can log to it.
As in `/tmp`, anyone can add, but only a file's owner can delete it.

- **Commit before you score.** Put the method in `methods/<your method>/` (see `methods/smolvla_ft/`) and
  commit it. A grid that will be logged refuses to start if the method folder has uncommitted changes. It
  records the commit, and `--resume` refuses if the folder has moved off it. Test runs (`--limit`, `--no-log`)
  may use uncommitted code and are never logged.
- **Grids log themselves.** When every cell is done, `evaluate_grid.py` adds a row with the commit and the
  score. The scoreboard checks nothing and logs what it is given. Name the row with `--version v3`, and say
  what changed with `--note "..."`.
- **Tiers**:
  - *quick*: 4 tasks, K = 0 and 10, seed 0, about 1 h. Use it for every idea. Get the command from
    `python3 scripts/scoreboard.py quick-command <submission.yaml> '<checkpoint template>'`.
  - *full*: the whole grid, about 10 h. Use it for versions worth keeping.
  - *other*: any other set of cells. It is logged but never compared.

  A row is compared only with rows of the same tier and benchmark version. Its verdict is *better*, *worse*
  or *within noise*. The best full-tier version is the **fallback**.
- **Corrections**, with `scripts/scoreboard.py`:
  - `add <grid> --version ... --note ...` adds a grid by hand. A grid that recorded no commit takes
    `--method-commit SHA`, logged as given.
  - `withdraw <version> --reason "..."` hides a row; it stays in the record. `restore <version>` brings it
    back, and `--delete` erases a mistake.
  - `note <version> "..."` changes the note. `list` shows the board.
- **After changing the benchmark or these scripts**, run `bash scripts/smoke_pipeline.sh`. In 10–20
  minutes it runs every stage with a scripted policy and checks that the results equal
  `tests/smoke_expected.json`.
