# 5. Standardized cross-embodiment benchmark environment — specification v0.1 (draft)

**Status:** draft for team review. Nothing in this document is implemented yet. Values marked **[freeze]** are produced once by the calibration step (§9) and then recorded in the benchmark manifest; they are not chosen by hand.

**Purpose.** Every method in the paper — ours and every baseline — is trained and evaluated against this one environment: the same simulator build, the same tasks, the same released dataset, the same robots, the same observation/action interface, the same target-interaction budget, and the same evaluator. Method owners write a policy and a training procedure; they do not modify anything specified here.

Key words **MUST**, **MUST NOT**, **SHOULD** and **MAY** are used in their usual specification sense.

---

## 1. Problem setting

- **Source embodiment (A):** Franka Panda with its native parallel gripper. All released demonstrations are on A.
- **Target embodiments (B):** robots never seen in the released data. A method may interact with B only through **counted adaptation rollouts** (§7).
- **Goal:** maximize task success on B, measured on sealed evaluation starts, as a function of the number of B rollouts used.

## 2. Simulator

| Component | Pinned value |
|---|---|
| Python | 3.10 |
| MuJoCo | 3.3.7 |
| robosuite | 1.4.0 (required by `hf_libero` 0.1.3; the LIBERO demos were recorded on it) |
| LIBERO | `hf_libero` 0.1.3 |
| LIBERO scene assets | `lerobot/libero-assets` @ `0b3ea86be5fe169d0fd036ae63d1070ec09e90f6`, 585 files, 422 MB, at `/mnt/data-hdd/cross_robot_real2sim_data/libero_assets/0b3ea86be5fe/` (fetched and verified by `scripts/fetch_libero_assets.py`, read-only, `checksums.sha256`) |
| Rendering | MuJoCo offscreen, `MUJOCO_GL=egl` |
| Physics timestep | robosuite default (0.002 s) |
| Control frequency | 20 Hz |

- **Shared environment.** One Python environment, `/mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/`, built by `scripts/setup_bench_env.sh` from `requirements-bench.txt`; the exact package set is `requirements-bench.lock` (rebuild with `--locked`). It holds simulation packages only; method owners add their own learning libraries in their own environments built from the same lock. It is made read-only once accepted and is never edited: a change means building `bench-v2` next to it.
- **No container in v1.** The shared account has no Docker access. The read-only shared environment plus the lock file take its place; the manifest records the lock file hash (§12).
- **Runtime.** Code opens tasks through `src/cross_robot_real2sim/standard_bench/runtime.py`. Its `bootstrap()` checks the loaded robosuite and MuJoCo versions and paths and refuses to run on anything else.
- **Shared-account traps (handled by the build and runtime).**
  - LIBERO normally reads `~/.libero/config.yaml`, which every project on this account shares (it currently points at another LIBERO copy). The runtime writes its own config per checkout (`.cache/libero_config/`) and sets `LIBERO_CONFIG_PATH`; `~/.libero` is never read or changed.
  - LIBERO looks for scene assets inside its package and otherwise downloads them; the runtime points it at the pinned folder and checks the resolved path.
  - robosuite 1.4.0 logs to `/tmp/robosuite.log`, which may belong to another account. The build writes `robosuite/macros_private.py` turning file logging off, and numba caching off so the read-only environment is never written to.
- `hf_libero` also declares training libraries (wandb, transformers, robomimic, ...) that simulation never imports; they are left out on purpose.
- Other installs on our machines differ (e.g. a `lerobot` conda environment with robosuite 1.4.0 / MuJoCo 3.6.0). Results from any non-pinned build MUST NOT be reported.
- Physics is deterministic on CPU for a fixed build. Rendered pixels MAY differ slightly across GPU drivers; the evaluator records the GPU model and driver per run.

## 3. Tasks

**Suite:** LIBERO-Goal. All ten tasks share one kitchen scene and fixture layout and differ only in the goal, so one robot base calibration per robot serves every task.

| ID | Task (BDDL file stem) | Instruction |
|---|---|---|
| G1 | `open_the_middle_drawer_of_the_cabinet` | open the middle drawer of the cabinet |
| G2 | `open_the_top_drawer_and_put_the_bowl_inside` | open the top drawer and put the bowl inside |
| G3 | `push_the_plate_to_the_front_of_the_stove` | push the plate to the front of the stove |
| G4 | `put_the_bowl_on_the_plate` | put the bowl on the plate |
| G5 | `put_the_bowl_on_the_stove` | put the bowl on the stove |
| G6 | `put_the_bowl_on_top_of_the_cabinet` | put the bowl on top of the cabinet |
| G7 | `put_the_cream_cheese_in_the_bowl` | put the cream cheese in the bowl |
| G8 | `put_the_wine_bottle_on_the_rack` | put the wine bottle on the rack |
| G9 | `put_the_wine_bottle_on_top_of_the_cabinet` | put the wine bottle on top of the cabinet |
| G10 | `turn_on_the_stove` | turn on the stove |

- The instruction string given to policies MUST be the `language` field of the pinned BDDL file, verbatim.
- **Cell inclusion.** A (task, target robot) pair is a *cell*. A cell enters the benchmark only if it passes the feasibility gate (§9.3). The gate runs once, before any method is trained, and its outcome is recorded in the manifest. Cells are never added or removed after method results exist.
- The **main aggregate** is computed over cells that passed for every target robot. Per-cell results are always reported as well.

## 4. Robots

| Role | Robot | Arm DoF | Gripper | Base |
|---|---|---:|---|---|
| Source A | Panda | 7 | Panda gripper | LIBERO default mount |
| Target B1 | UR5e | 6 | Robotiq85 | robosuite mount, pose **[freeze]** |
| Target B2 | GR1, fixed body, right arm | 7 | Robotiq85 (replaces the Fourier hand) | base `[-0.53, 0.23, 0.95]` m, torso pitch 0.45 rad (current harness values; re-confirmed at freeze) |

- **Same gripper on every target.** Using Robotiq85 on all three targets means differences between targets come from arm kinematics and mounting, not the gripper. Panda → target always changes the gripper.
- **GR1 model files.** robosuite 1.4.0 has no GR1; its model and meshes are taken from the robosuite 1.5.2 package as pinned asset files (robots step). The other robots come from robosuite 1.4.0.
- **GR1 fixed body.** Floating base, torso, head, legs and left arm are welded at fixed transforms. No balance or locomotion. Every control step checks the fixed bodies for drift (tolerance 1e-8, as in the current harness).
- **GR1 forearm and Robotiq.** The Robotiq sits where the GR1's own hand was, and the GR1 forearm's collision box (body `r_hand_yaw`) reaches 19 mm into the Robotiq base. Left in, that contact pushed the wrist and the hand drifted 95 mm in 3 s while commanded to hold still. Contacts between the forearm and the gripper are therefore excluded (`robots.py`, `add_gripper`); the forearm still collides with the scene. After the fix the GR1 holds still to 0.0 mm, like the Panda and UR5e.
- **Base placement.** Each target's base pose comes from the calibration step (§9.1). It is then shared by every task and method. Methods MUST NOT move the base.
- **Home configuration.** Each robot resets to one fixed joint configuration **[freeze]**, identical across tasks, starts and methods.
- Native joint limits, torque limits and collision geometry are kept. Methods MUST NOT edit robot or scene models.

## 5. Observation interface

Every `step` and `reset` returns the same dictionary on every robot:

| Key | Shape / type | Contents |
|---|---|---|
| `agentview_rgb` | `uint8 [256, 256, 3]` | fixed world-frame external camera (LIBERO `agentview`), same pose for all robots |
| `wrist_rgb` | `uint8 [256, 256, 3]` | gripper-mounted camera (`robot0_eye_in_hand`), placed on every robot at the Panda's pose relative to the TCP: 9.7 cm behind it, 5 cm to the side, looking along the fingers **[freeze]** |
| `eef_pos` | `float64 [3]` | TCP position (grip site), world frame, metres; equals robosuite's `robot0_eef_pos` on the Panda |
| `eef_quat` | `float64 [4]` | TCP orientation, world frame, `(x, y, z, w)`, in the Panda's convention: equals robosuite's `robot0_eef_quat` on the Panda (so it matches the demos); on the Robotiq robots the grip frame's 180° turn about the approach axis is undone |
| `gripper_qpos` | `float64 [2]` | finger opening, normalized to [0, 1] (0 = closed on nothing, 1 = fully open) on every gripper. Robotiq: both slots hold the mean of its two driver joints, scaled so 0.53 rad (where the fingers meet when closing on nothing, measured) is 0 |
| `joint_pos` | `float64 [n_dof]` | arm joint positions (length depends on the robot) |
| `joint_vel` | `float64 [n_dof]` | arm joint velocities |
| `instruction` | `str` | BDDL language instruction |
| `robot` | `str` | robot ID (`panda`, `ur5e`, `gr1_fixed`) |

- `eef_pos`, `eef_quat` and `gripper_qpos` are the **robot-agnostic** part. Methods MAY use `joint_*`, but those keys differ in length between robots.
- Image orientation and channel order MUST be identical for all robots. LIBERO's flipped-image convention is undone in the environment, so every consumer sees upright images.
- **Privileged state is not part of the observation.** Object poses, contacts and other simulator state are available only through the privileged channel (§7.3) during adaptation, never during evaluation.

**Implemented** (`standard_bench/interface.py`, `BenchEnv`). Checked on all three robots at a bank start: identical keys, shapes and types; images upright; the start pose agrees with the Panda's to 0.0 mm / 0.3° (UR5e) and 1.2 mm / 0.2° (GR1); `gripper_qpos` reads 0.95–0.97 at the start and 0.03–0.05 after closing; holding still moves the hand 0.0 mm in 3 s on every robot.

## 6. Action interface

**Primary interface (used for all scoring):** 7D Cartesian delta command, executed by robosuite `OSC_POSE` at 20 Hz.

| Index | Meaning | Range |
|---|---|---|
| 0–2 | TCP translation delta, world frame | [-1, 1], scaled to ±0.05 m per step |
| 3–5 | TCP rotation delta, axis-angle, world frame | [-1, 1], scaled to ±0.5 rad per step |
| 6 | gripper | -1 open, +1 close |

- Scaling, controller gains and the reference frame MUST match the controller that produced the LIBERO Panda demonstrations, so that source actions mean the same thing on every robot. That controller is recorded in every demo file (`data.attrs['env_args']`) and is identical across all 10 tasks ([dataset manifest](../configs/benchmark/datasets/libero_goal_f13aa24a3da8.json)):
  `OSC_POSE`, input ±1, output ±0.05 m / ±0.5 rad, `kp` 150, `damping_ratio` 1, `impedance_mode` fixed, `uncouple_pos_ori` true, `control_delta` true, `ramp_ratio` 0.2, `control_freq` 20.
- The pinned build uses robosuite 1.4.0's default `OSC_POSE` config, and the source replay check confirmed it is identical to the config stored in all 10 demo files (§9.3).
- Every target robot starts from the same gains (`kp` 150, `damping_ratio` 1). Only the calibration step (§9.1) may change them, and the result is frozen.
- Measured with these gains: the same command (+x at half scale for 10 steps) moves the hand 51 mm on the Panda, 49 mm on the UR5e and 41 mm on the GR1. The GR1 also slips sideways: a "down" command moves its hand about 1 cm to the side.
- **Tuning the gains does not fix this** ([`results/controller_tuning_20261211T045158Z`](../results/controller_tuning_20261211T045158Z/README.md), `scripts/tune_controllers.py`).
  - *Method.* 14 test moves from the home pose (never a bank start, §9.1) were compared with the Panda's, sweeping position and rotation stiffness from 100 to 400.
  - *UR5e.* Its worst test moves from 35% to 21% off the Panda; it is the z-rotation that differs most.
  - *GR1.* Its worst test only moves from 58% to 45% off, and the best setting makes it follow real demo motions worse (path off the Panda's by 63 mm on average instead of 53 mm).
  - *Cause.* During the "back" and "up" moves the GR1's wrist reaches its joint limits. Its home posture sits close to the wrist limits, so the problem is the posture, not the gains. No gain change is proposed (`controller` entries in the robot settings files stay empty).
- **Next: GR1 home posture.** The GR1 arm has 7 joints, so the same hand pose can be held with the elbow in different places. A home posture away from the wrist limits is to be found and re-measured against the Panda. This is part of calibration (§9.1).
- **Secondary interface (MAY be offered to methods that need it):** absolute joint-position targets via `JOINT_POSITION` control at 20 Hz. Results using it are labelled `interface=joint` and are reported separately from the primary table.
- Actions outside the range are clipped by the environment, and the clipping is counted in the episode log.
- A policy MAY return an action chunk; the evaluator executes it one action per control step. How many actions to execute before re-querying is the method's choice, recorded in its submission.

## 7. Dataset and target-interaction rules

### 7.1 Released data (identical for every method)

| Set | Contents | Source |
|---|---|---|
| **Task demos** | 50 successful Panda demonstrations per LIBERO-Goal task (500 demos, 63,728 steps, 6.37 GB) | `yifengzhu-hf/LIBERO-datasets` @ `f13aa24a3da8c43c7225569f28c562979fa0e35a`, `libero_goal/*_demo.hdf5` |

- **Location:** `/mnt/data-hdd/cross_robot_real2sim_data/libero/f13aa24a3da8/libero_goal/`, linked from the repo as `data/source`. Files are read-only for everyone; folders are readable by every account.
- **Fetch and verify:** `scripts/fetch_libero_goal.py` downloads the files and checks each size and SHA-256 against the values Hugging Face lists. `checksums.sha256` sits next to the data (`sha256sum -c checksums.sha256`).
- **Manifest:** [`configs/benchmark/datasets/libero_goal_f13aa24a3da8.json`](../configs/benchmark/datasets/libero_goal_f13aa24a3da8.json), written by `scripts/audit_libero_goal.py`. It holds each file's size and SHA-256, demo count, episode lengths, action ranges, instruction and the stored controller and environment settings.
- **Audit results:** all 10 files have 50 demos, all ending in success, with every field the benchmark reads. Images are 128×128 in the OpenGL (upside-down) convention. One demo is longer than the 300-step horizon (§10): `put_the_wine_bottle_on_the_rack` `demo_0`, 347 steps. The next longest is 299 steps.
- **No prior corpus in v1.** LIBERO-90 (90 other tasks, 66.7 GB, same repository and revision) is not part of v1. If a later version adds it, it is released to every method and the benchmark version changes.
- **Re-rendered views.** LIBERO HDF5 images are 128×128. The benchmark ships a tool that replays each demo's recorded simulator states in the pinned build and re-renders both cameras at 256×256, matching §5. The re-rendered set is released with its own hashes. Methods MAY use either resolution.
- **Nothing else.** No target-robot demonstrations, no human video, and no other datasets are part of v1. A method that uses outside data (other than a pretrained model's original pretraining data, §7.4) is reported in a separate track and MUST declare it.
- **Human video is out of scope for v1.** If a v2 adds it, it will be released to every method, not to one baseline.

### 7.2 Target rollouts

- The only way to obtain data from a target robot is an **adaptation rollout**: an episode on that robot started from the **adaptation bank** (§8) through the benchmark's counted entry point.
- **Budgets:** K ∈ {0, 1, 2, 4, 8, 16} adaptation rollouts per cell. K counts started episodes; an episode counts once it executes its first `env.step`, even if it fails or crashes.
- Rollouts on the source robot (Panda) in simulation are also counted and reported, separately from K.
- Zero-interaction computation (IK, rendering of recorded states, replay without stepping physics, offline relabeling) is free and uncounted, but MUST NOT step physics on a target robot.
- Failed target rollouts MAY be used as data in any way the method chooses. Whether they are used as imitation targets is recorded in the submission.

**Implemented** (`standard_bench/adapt.py`, `scripts/adapt.py`). An adaptation run is a folder for one method on one cell at one K. Its `ledger.json` fixes the task, robot, K, method and access level when the folder is first used, and any later call with different values is refused. Each call runs one episode from the chosen adaptation start and saves it to `episodes/<n>.npz`: per-step §5 observations, actions and success, plus object poses, contact count and controller tracking error when the submission declares `privileged`. The episode is written to the ledger *before* it starts, so a crash still counts. Call K+1 is refused. Panda runs take no K and are only counted. Tested: K = 2 refused the third call; a policy crashing at step 5 used up K = 1; changing K on an existing folder was refused.

### 7.3 Information access levels

Each submission declares one level for its adaptation rollouts:

| Level | During adaptation rollouts the method may read | During evaluation |
|---|---|---|
| `obs` | §5 observations, the success flag, episode length | §5 observations only |
| `privileged` | the above plus simulator state: object/fixture poses, contacts and forces, controller tracking error | §5 observations only |

- Results tables mark the level of every row. Our method uses `privileged`; a baseline MAY use either.
- At evaluation every method receives only §5 observations, regardless of level.

### 7.4 Pretrained models

- Methods MAY start from any publicly released pretrained model. The model and revision MUST be declared.
- Known overlap: `lerobot/smolvla_libero` was trained on `lerobot/libero`, which contains Panda LIBERO data including LIBERO-Goal. This is source-robot data, so it does not leak target-robot data, but it MUST be disclosed for any method that uses that checkpoint.

## 8. Start-state banks

Each cell has two disjoint banks of initial states:

| Bank | Size | Origin | Use |
|---|---|---|---|
| **Evaluation** | 50 per task | the official LIBERO-Goal `*.pruned_init` states (object and fixture part) | final scoring only |
| **Adaptation** | 16 per task | native BDDL placement sampler, fixed seed **[freeze]** | counted adaptation rollouts |

- A start is applied as (`banks.apply_start`): `env.reset()` (robot at its home configuration, §4), then the stored object and fixture layout, then **10 control steps (0.5 s) holding still** so objects come to rest. LIBERO starts objects a few cm above their support and they drop when physics runs; common LIBERO evaluation scripts wait the same 10 steps. These steps are part of the start, not of the episode. Measured: objects move 0.0 mm in the following second. The Panda-specific robot state stored in the LIBERO init files is discarded.
- Using the official LIBERO starts for evaluation makes the setup comparable to standard LIBERO evaluation.
- Evaluation and adaptation starts are checked to differ in every object pose (threshold 1e-5 m). The overlap between evaluation starts and the initial states of the released demos is measured and published; it is not removed, because the official LIBERO protocol has the same property.
- The same bank is used for every target robot of a task. A start that is invalid for one robot (initial penetration or instability) is listed in the manifest and excluded for that robot only.
- Banks store the full scene layout, hashed: every non-robot body's placement (fixtures included) and every object joint's position (`kinematics.scene_snapshot`). This is robot-independent, so one bank serves every robot. Storing the fixture placement is required, not optional: `env.reset()` places the fixtures (stove, cabinet, wine rack) at a random spot within their BDDL region (about 2 cm), and fixture placement lives in the model, not in the state vector. Restoring a state alone therefore does not reproduce a scene; the replay check showed repeated replays diverging at first contact until the recorded model was restored too (`restore_recorded_scene` in the runtime).
- The official LIBERO init files contain states only, not fixture placement. For the evaluation bank, start *i* gets the fixture placement of `np.random.seed(1000 + i); env.reset()` and then the official state, which is LIBERO's own evaluation procedure (reset, then set the state) made repeatable. Adaptation start *j* uses `np.random.seed(2000 + j); env.reset()`.
- There is **no development bank**. Checkpoints are chosen by a rule declared before evaluation (e.g. "last after the declared update schedule"), never by evaluation results.

**Built** (bank version v1, `scripts/build_start_banks.py`, results in [`results/start_banks_20261211T033052Z`](../results/start_banks_20261211T033052Z/README.md)): for the 10 LIBERO-Goal tasks, 50 evaluation + 16 adaptation starts each. Every start is valid for all three robots (Panda, UR5e, GR1): no robot part inside the scene, no fixed part inside the table, objects still after settling, and applying a start twice gives an identical simulator state. No adaptation seed had to be skipped. The closest any start comes to a released demo's first frame is 5–9 mm per task (largest object offset). Bank files: `/mnt/data-hdd/cross_robot_real2sim_data/banks/v1/<task>.json.gz` (read-only, 208 KB total); their SHA-256 values, seeds and per-robot exclusions are in `configs/benchmark/banks/v1.json`, and `banks.load_bank` refuses a file that does not match. Rebuilding gives byte-identical files. If the task list changes (§15), the builder is rerun with `--tasks`.

## 9. Environment acceptance tests

These run once when the environment is frozen. Every result goes into the manifest. A failure blocks the release.

### 9.1 Calibration (per target robot)
- Choose the base pose and OSC gains so that the TCP can reach the reachable workspace of every task: at least the start pose and every demo frame's TCP pose for G1–G10 within 15 mm / 0.15 rad by IK, with joint limits respected and no static collision.
- Calibration MAY use the released demos and IK only, and MUST NOT step physics on any evaluation start.
- Output: base pose, home joint configuration, OSC gains, camera offsets. These are frozen.

### 9.2 Determinism and integrity
- Same build + same start + same action sequence ⇒ identical physics state trajectory (bitwise on CPU).
- Reset from a bank entry reproduces the stored state exactly.
- GR1 fixed-body drift stays below 1e-8 every step.
- Rendering the same state twice gives identical images on one machine.

### 9.3 Feasibility gate (per cell)
1. **Source sanity.** Replaying the recorded actions of the 50 demos on Panda in the pinned build reaches native success on at least 40/50 (80%). This checks the build, not any method. Blind replay of recorded actions cannot correct small numerical differences, which grow in contact-heavy tasks, so 50/50 is not expected even from a correct build.
   **Result** ([`results/source_replay_20261210T175105Z`](../results/source_replay_20261210T175105Z/README.md), `scripts/replay_libero_goal.py`): 471/500 overall; controller config matches the data for all 10 tasks; every replay is bitwise repeatable (also across two separate runs). **All 10 tasks pass:** eight at 47–50/50, G2 open the top drawer and put the bowl inside at 42/50, G3 push the plate at 40/50. Rerunning G2 and G3 on MuJoCo 2.3.7 gave 41/50 and 43/50 with different demos failing, so their lower rates come from replay sensitivity in contact-heavy tasks, not from the build.
2. **Reachability.** At least 90% of demo-frame TCP poses (§9.1 criteria) are reachable by the target robot.
3. **Achievability.** A reference teacher — offline IK retargeting of Panda demo TCP poses, executed with the primary OSC interface — succeeds on at least 1 of the 16 adaptation starts.

A cell that fails any check is excluded from the benchmark and listed with the reason. These checks use only adaptation starts and released data, so they do not touch the evaluation bank.

## 10. Evaluation protocol

- **Episode:** horizon 300 control steps (15 s) for every LIBERO-Goal task. This matches the LIBERO-Goal horizon used in LeRobot's LIBERO evaluation. 499 of the 500 human demos finish within it (§7.1).
- **Primary metric:** *held success* — the native BDDL goal predicate is true for 20 consecutive control steps (1 s) before the horizon ends.
- **Secondary metrics:** LIBERO-standard success (predicate true at any step), final-step success, episode length to success, arm-environment collision steps, joint-limit violations, action clipping count.
- **Per cell:** 50 evaluation starts × 3 training seeds, at each budget K. Report success rate and a 95% Wilson interval per seed, plus the mean across seeds.
- **Aggregate:** unweighted mean of per-cell success over the main cell set (§3), per target robot and overall.
- **Inference seed:** fixed per (start, training seed) and recorded.
- **Sealing:** every checkpoint for every K is produced before any evaluation runs. The evaluator verifies code, asset, dataset and bank hashes against the manifest before it runs, and refuses to run if any differ. Evaluation has no path back into training.
- **Compute reporting:** each submission reports optimizer updates, GPU-hours, and total counted interactions (target and source).

**Implemented** (`standard_bench/evaluate.py`, `scripts/evaluate.py`). One call scores one cell at one (checkpoint, training seed, K). It runs every evaluation start not excluded for the robot, each starting with the 0.5 s settle (§8). An episode ends at held success or at 300 steps. Results go to `results/eval_<method>_<task>_<robot>_<UTC>/`:
- `run.json`: submission, checkpoint, seeds, code commit, versions;
- `episodes.jsonl`: one line per start with every metric above, query count and inference time;
- `summary.json`: rates and the Wilson interval;
- optional GIFs.

The inference seed is `1_000_000 × training seed + start index`. Bank files are checked against their hashes before running. The full manifest check (§12) is not built yet, so results are marked `sealed: false`.

Checked:
- Replaying 50 Panda demos (5 per task) through `BenchEnv` scores 47/50 at any step, the same 94% as the replay check (§9.3), and 44/50 held: three demos reach the goal only briefly.
- A hold-still policy scores 0% on all three robots, and rerunning gives identical episode logs.

## 11. Method interface

The environment knows nothing about methods. A submission provides:

```python
class Policy:
    def reset(self, task_id: str, robot: str, instruction: str, seed: int) -> None: ...
    def act(self, obs: dict) -> np.ndarray:   # shape [7] or [T, 7]
        ...
```

plus a declaration file:

```yaml
method: <name>
interface: cartesian | joint
access_level: obs | privileged
pretrained_model: <repo@revision or none>
extra_data: none | <description>          # anything outside §7.1 → separate track
checkpoint_rule: <declared before evaluation>
actions_executed_per_query: <int>
```

- Adaptation uses `benchmark.adapt(cell, start_index, policy) -> EpisodeRecord`, the only counted entry point onto a target robot.
- Evaluation uses `benchmark.evaluate(cell, checkpoint)`, run by the benchmark, not by the method owner.
- The policy is not time-limited; simulation waits for `act`. Inference time is logged.

**Implemented.**
- **Separate process.** A method's policy runs in the method's own Python environment (e.g. with PyTorch), named in the declaration's `python` field. The benchmark starts it as a separate process (`standard_bench/policy_io.py`, which needs only numpy there) and talks to it over a local socket: a JSON header plus raw array bytes, nothing unpickled. `python: inprocess` runs numpy-only policies inside the benchmark.
- **Declaration.** Two keys beyond the list above: `entrypoint` (`module:function`, called with the checkpoint path, returning the policy) and `python`.
- **Template.** `examples/benchmark_policy/` holds a template policy and declaration.
- **Commands**, run with the benchmark's Python:
  - score: `scripts/evaluate.py --submission <yaml> --task <task> --robot <robot> [--checkpoint ...] [--training-seed ...] [--budget K]`;
  - one practice episode: `scripts/adapt.py --run-dir <dir> --budget K --submission <yaml> --task <task> --robot <robot> --start <i>`.

## 12. Benchmark manifest and versioning

The released benchmark is one versioned manifest (`benchmark_manifest.json`) containing:
- shared environment name (`bench-v1`) and `requirements-bench.lock` hash;
- hashes of every robot model, scene, BDDL file, controller config, camera config;
- dataset file hashes (§7.1), including re-rendered views;
- calibration outputs (§9.1);
- bank hashes and per-robot excluded starts (§8);
- acceptance and feasibility-gate results, and the final cell list (§9).

Any change to anything in the manifest creates a new version. Results are only comparable within one version; every results file records the version it used.

## 13. Gaps in the current harness

The current fixed-GR1 harness already implements interaction accounting, sealed banks, hash checks and Wilson intervals. To meet this spec it needs:

| Gap | Where |
|---|---|
| Task is hard-coded to G3 | `src/cross_robot_real2sim/benchmark/gr1.py:115` |
| Only GR1 can be built; UR5e needs an equivalent builder, and both need calibration | `gr1.py:110`, earlier UR5e code under `scripts/` |
| Rollout, banks and metrics refer to the plate and stove site directly | `src/cross_robot_real2sim/benchmark/environment.py:56-181` |
| Evaluation bank is sampled, not the official LIBERO init states | `environment.py:56-93` |
| Method registry and policy (SmolVLA) are coupled to the protocol | `src/cross_robot_real2sim/benchmark/core.py`, `learning.py`, `experiment.py` |
| Horizon 220 and image/proprio conventions differ from §5 and §10 | `configs/benchmark/*.json`, `scripts/vla_pilot_learning.py` |
| Benchmark code reads the G3 demo file from a hard-coded path; it should read the 10 files under `data/source` (fetched and verified by `scripts/fetch_libero_goal.py`) | `scripts/vla_pilot_common.py`, `src/cross_robot_real2sim/benchmark/data.py` |
| Old harness loads simulator packages from a robosuite 1.4.0 overlay in `runs/vla_readiness_20261113`, not from the shared environment | `scripts/vla_pilot_common.py`, `src/cross_robot_real2sim/benchmark/gr1.py` |
| Old harness restores states without the recorded scene model, so fixture placement is random | `src/cross_robot_real2sim/benchmark/environment.py` |

## 14. Decisions made in this draft

| Decision | Chosen | Main reason | Alternative considered |
|---|---|---|---|
| Task suite | LIBERO-Goal, all 10 tasks, gated per cell | one scene, one calibration per robot; existing data and assets | LIBERO-10 (longer tasks, more scenes) |
| Targets | UR5e, GR1-fixed | the target robots used in the earlier experiments in this repo | adding Kinova3, IIWA, Sawyer or Jaco |
| Gripper | Robotiq85 on all targets | isolates arm differences between targets | robosuite default grippers |
| Action space | Cartesian OSC deltas (primary), joint (secondary) | matches the source demos; robot-agnostic | joint-only |
| Evaluation starts | official LIBERO init states | comparability with standard LIBERO numbers | sampled bank (current harness) |
| Horizon / success | 300 steps; predicate held 20 steps; LIBERO-standard also reported | LIBERO-Goal convention plus robustness to transient success | 220 steps (current harness) |
| Prior corpus | none in v1; retrieval methods search the 500 LIBERO-Goal demos | smaller download, one scene, simpler dataset definition | LIBERO-90 for every method |
| Human video | out of scope for v1 | no pinned human data for these tasks exists | add for all methods in v2 |
| Privileged access | allowed during adaptation if declared | our method needs it; transparency instead of a ban | ban it |
| Seeds | 3 training seeds × 50 starts | needed for intervals that can separate methods | 1 seed (current full config) |
| Simulator build | robosuite 1.4.0, MuJoCo 3.3.7, shared read-only environment, no container | LIBERO requires robosuite 1.4.0; no Docker access on the shared account | robosuite 1.5.2 (incompatible with LIBERO); container |
| Source replay pass mark | 40/50 per task | blind replay drifts in contact-heavy tasks; keeps G2 and G3 (G3 is the task the earlier method was built on) | 45/50, which would drop G2 and G3 |

## 15. Open decisions

These need a decision before the target robots (§4) and the cell list (§3) can be frozen. Results referred to below come from the robot calibration run `results/robot_calibration_20261210T184619Z/` (§9.1 method: each robot's base position searched on a grid, no fixed robot part allowed inside the table or kitchen fixtures, reach scored against the Panda's grip poses from all 500 demos, pass = at least 90% per task).

### 15.1 UR5e base height
The chosen UR5e base is 10 cm higher than the Panda's, which leaves its pedestal 5 cm above the floor. With that base it reaches 99–100% on all 10 tasks.

| Option | Effect |
|---|---|
| Keep the pedestal on the floor (fix the height, search only forward/back/sideways), as decided for the GR1 | Physically plausible; reach must be re-measured |
| Keep the raised base | Current result (all tasks pass); the pedestal floats in camera images |

### 15.2 GR1 tasks below 90% reach
With its feet on the floor (pelvis 0.95 m above the floor, as in Doyoung's setup) and no body part inside the table, the best GR1 position is `[-0.555, 0.28, 0.95]` m, and the GR1 passes 4 of 10 tasks:

| Task | GR1 reach |
|---|---|
| put the bowl on the stove | 100% |
| put the cream cheese in the bowl | 100% |
| turn on the stove | 96% |
| open the top drawer and put the bowl inside | 95% |
| put the bowl on top of the cabinet | 87% |
| put the bowl on the plate | 80% |
| open the middle drawer of the cabinet | 71% |
| put the wine bottle on the rack | 70% |
| put the wine bottle on top of the cabinet | 65% |
| push the plate to the front of the stove | 32% |

| Option | Effect |
|---|---|
| Exclude the 6 failing GR1 cells (§3 cell rule) | GR1 evaluated on 4 tasks; UR5e on 10; main aggregate (§3) shrinks to the 4 tasks both robots pass |
| Widen the GR1 placement search: base rotation (standing at an angle) and/or a table corner | May recover tasks; needs another calibration run |
| Lower the reach pass mark for the GR1 | More GR1 cells kept; weaker guarantee that the tasks are achievable |
| Keep all cells and report reach as a result | Embodiment gap shown directly; low GR1 scores partly reflect reach, not method |

Doyoung's GR1 setup documentation (branch `cross-embodiment-handoff`, not yet reviewed) may show how the GR1 was placed in the earlier experiments.

**Why the GR1 leans forward.** The GR1's body is frozen with the waist bent forward 0.45 rad (26°), as in Doyoung's setup (`src/cross_robot_real2sim/benchmark/gr1.py`). The LIBERO tabletop is a 5 cm slab at 85–90 cm, which is the GR1's hip height (pelvis at 95 cm). The space under the tabletop is open (the table legs have no collision), but the GR1 cannot step closer: moved 10 cm toward the table, its pelvis enters the tabletop by 7.5 cm and its upper thighs by 5–6 cm. Like a person at a counter, it can only reach further by leaning.

An upright GR1 was tested (2026-12-10) with the same calibration rules and rejected. Results are not kept; the numbers below are from that run.

| Task | GR1 leaning 26° (current) | GR1 upright |
|---|---|---|
| turn on the stove | 96% | 100% |
| put the wine bottle on the rack | 70% | 64% |
| put the bowl on the stove | 100% | 57% |
| open the top drawer and put the bowl inside | 95% | 46% |
| put the wine bottle on top of the cabinet | 65% | 42% |
| put the bowl on top of the cabinet | 87% | 26% |
| put the bowl on the plate | 80% | 25% |
| put the cream cheese in the bowl | 100% | 24% |
| open the middle drawer of the cabinet | 71% | 19% |
| push the plate to the front of the stove | 32% | 13% |
| **Tasks at or above 90%** | **4 of 10** | **1 of 10** |

Untested alternatives: a smaller lean (between 1/10 and 4/10 expected), or slightly bent knees so the hips pass under the tabletop.

**All LIBERO tasks surveyed** (2026-12-11, [`results/gr1_reach_survey_20261211T040307Z`](../results/gr1_reach_survey_20261211T040307Z/README.md), `scripts/survey_gr1_reach.py`, charts by `scripts/plot_gr1_survey.py`).

*Method.* The same reach rule was applied to all 130 LIBERO tasks: every 10th demo frame, IK within 15 mm / 0.15 rad, joint limits, no arm in the scene. Feet are on the floor, nothing is inside the table, the lean is 26°, and the best standing spot is searched separately for each scene layout. The Panda reaching its own poses is the control (97–100%).

*Results.*
- **34 of 130 tasks pass** (≥ 90%).
- **No scene layout has 10 passing tasks.** The best are Kitchen scene 10 (5 of 6, all on the same top drawer), Kitchen scene 2 (4 of 7) and LIBERO-Goal (4 of 10).
- **Living-room and floor tasks score 0% (42 tasks):** there is no standing spot for the GR1 without a body part inside the table.

![GR1 reach per task](../results/gr1_reach_survey_20261211T040307Z/chart_reach_per_task.png)

![Passing tasks per scene](../results/gr1_reach_survey_20261211T040307Z/chart_passing_per_scene.png)

**Candidate task sets** (to decide):

*A. The 10 tasks with the highest GR1 reach* (99–100%). Three of them are the same stove-knob skill (turn on/off the stove in Kitchen scenes 3, 8 and 9), spread over 7 scene layouts. Not recommended: reach alone picks the easiest poses, not a varied benchmark.

*B. The highest-reach task for each of 10 different skills* (proposed):

| # | Task | Scene | GR1 reach |
|---|---|---|---|
| 1 | put the bowl on the stove | LIBERO-Goal | 100% |
| 2 | put the cream cheese in the bowl | LIBERO-Goal | 100% |
| 3 | turn on the stove | LIBERO-Goal | 96% |
| 4 | stack the middle black bowl on the back black bowl | Kitchen scene 2 | 100% |
| 5 | put the black bowl at the back on the plate | Kitchen scene 2 | 99.5% |
| 6 | open the top drawer of the cabinet | Kitchen scene 2 | 99.0% |
| 7 | close the top drawer of the cabinet | Kitchen scene 5 | 100% |
| 8 | put the black bowl in the bottom drawer of the cabinet | Kitchen scene 4 | 99.3% |
| 9 | close the microwave | Kitchen scene 6 | 98.7% |
| 10 | pick up the book and place it in the front compartment of the caddy | Study scene 2 | 93.2% |

- *What it covers:* ten different skills (placing onto and into things, stacking, drawers, a microwave door, a knob) in two room types, with 6 robot placements. All 10 pass with margin.
- *Possible swaps:*
  - for a two-step task: "turn on the stove and put the frying pan on it" (Kitchen scene 3, 96%) or "open the top drawer and put the bowl in it" (Kitchen scene 1, 98%);
  - to save a placement: a Kitchen scene 10 drawer task instead of the Study scene 2 book.

**The decision:**

| Option | GR1 tasks | UR5e tasks | Main aggregate (§3) | Robot placements | Notes |
|---|---|---|---|---|---|
| B: 10 mixed tasks (above) | 10 | 10 (to check) | 10 tasks | 6 | Varied; "10 tasks selected from LIBERO by GR1 reach", so the selection rule is stated in the paper |
| Keep LIBERO-Goal, GR1 on its 4 passing tasks | 4 | 10 | 4 tasks | 1 | Standard, well-known task set; GR1 results on only 4 tasks |
| Use only the 4 LIBERO-Goal tasks the GR1 passes, for both robots | 4 | 4 | 4 tasks | 1 | Simplest; small benchmark, wide error bars on the aggregate |

**Before any set is final:**
- the UR5e reach check on the chosen tasks (only the GR1 was surveyed);
- UR5e and GR1 placement for each new scene layout (the survey already gives the GR1's);
- demo lengths of the new tasks against the 300-step horizon (§10);
- start-state banks rebuilt for the chosen tasks (`scripts/build_start_banks.py --tasks ...`, about 5 minutes).

The GR1 posture work (§6) may shift GR1 reach slightly.

### 15.3 Storage for the full project bundle
The full project bundle (datasets, model weights, simulator assets) is to be placed on lab shared storage for use from another server. Pending:
- which storage: this machine's `/mnt/data-hdd` or storage on the new server;
- where the bundle files are now, and which are only available from their current owner (the rest can be re-downloaded from their public sources);
- total size.

`/mnt/data-hdd/cross_robot_real2sim_data/` already holds the verified LIBERO-Goal demos, LIBERO scene assets, GR1 model files and the shared simulator environment; the bundle should add what is missing (e.g. model weights) next to it rather than duplicate it.
