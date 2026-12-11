# Run a method on the benchmark

Step by step, from an empty folder to a results table. The rules behind each step are in
[`docs/05-benchmark-environment-spec.md`](../../docs/05-benchmark-environment-spec.md) (the spec); this
page only says what to do.

## 1. What you are scored on

- 10 tasks (spec §3). You train on the released Panda demos and are scored on the UR5e and the GR1, with
  the Panda as the reference robot.
- Score: held success (goal true for 1 s within 300 steps) from 50 fixed evaluation starts per task.
- Reported at K = 0, 10, 20, …, 100 practice episodes on the target robot, for 3 training seeds (spec §10).

## 2. Get the code

The benchmark runs only on the Beijing machine (Control-Learning-Beijing). Clone the repo into your own
folder there (you need access to the GitHub repo):

```
git clone -b benchmark-final git@github.com:Doyoung619/Cross_Robot_Real2Sim.git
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

## 3. Copy the template

```
cp -r examples/benchmark_policy my_method
```

`policy.py` holds a policy that holds still (it scores 0%), `submission.yaml` its declaration. The folder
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

Skip this for K = 0. Otherwise use one run folder per task × robot × K × training seed. Each episode is
counted, and the one after K is refused:

```
$BENCH -I scripts/adapt.py --run-dir runs/my_method/turn_on_the_stove/ur5e/K10_seed0 --budget 10 \
    --submission my_method/submission.yaml --task turn_on_the_stove --robot ur5e \
    --checkpoint ckpts/base.pt --starts 0-9
```

- `--starts 0-9` runs ten episodes with one checkpoint. Use `--start i` to update your model between
  episodes.
- Each episode is saved to `<run-dir>/episodes/<n>.npz` (observations, actions, success; plus object
  poses and contacts with `access_level: privileged`).
- Train on them, and save one checkpoint per task × robot × K × seed.

## 8. Try it first

A quick check on one task: 5 starts, with GIFs of the first 2. Every scoring run, this one included, is
saved in the shared folder `/mnt/data-hdd/cross_robot_real2sim_data/submissions/<method>/`. A run on fewer than 50 starts is partial and never counts.

```
$BENCH -I scripts/evaluate.py --submission my_method/submission.yaml --task turn_on_the_stove \
    --robot ur5e --checkpoint ckpts/base.pt --limit 5 --videos 2
```

## 9. Score the whole grid

Make **every** checkpoint first, then score. Nothing from scoring may go back into training or into
choosing a checkpoint.

```
$BENCH -I scripts/evaluate_grid.py --submission my_method/submission.yaml \
    --checkpoint-template 'ckpts/{robot}/{task}/K{K}_seed{seed}.pt' --jobs 4
```

- `{task}` uses `__` for `/`, and `{K}` is `none` on the Panda (scored once per seed).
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

- A changed benchmark file. The evaluator refuses to run (`--allow-unsealed` forces a run, marked
  `sealed: false`). The table leaves out unsealed runs and runs on fewer than 50 starts.
- A checkpoint chosen by looking at evaluation results.
- Data or pretrained models used but not declared.

## 13. Reference scores

Two simple policies at K = 0, for comparison:
- hold still: this template;
- demo replay: [`examples/reference_policies/demo_replay/`](../reference_policies/demo_replay/), the
  Panda demo actions sent open loop.

Their grids are in `/mnt/data-hdd/cross_robot_real2sim_data/submissions/hold_still_example/` and `/mnt/data-hdd/cross_robot_real2sim_data/submissions/demo_replay/`, and they appear as dashed
lines in the final graph.

| Policy | Panda | UR5e | GR1 |
|---|---|---|---|
| Hold still | 0% | 0% | 0% |
| Demo replay | 63% | 54% | 32% |

Chart and per-task numbers: [`results/reference_policies_20261211T194323Z/`](../../results/reference_policies_20261211T194323Z/README.md).
