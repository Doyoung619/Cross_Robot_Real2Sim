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
| robosuite | 1.5.2 |
| LIBERO | `hf_libero` 0.1.3 with assets from `lerobot/libero-assets` @ `0b3ea86be5fe169d0fd036ae63d1070ec09e90f6` |
| Rendering | MuJoCo offscreen, `MUJOCO_GL=egl` |
| Physics timestep | robosuite default (0.002 s) |
| Control frequency | 20 Hz |

- The environment MUST be delivered as a container image plus a lockfile; the image digest is recorded in the manifest (§10).
- Other installs on our machines differ (e.g. one existing environment has robosuite 1.4.0 / MuJoCo 3.6.0). Results from any non-pinned build MUST NOT be reported.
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
| Target B2 | Kinova3 (Gen3) | 7 | Robotiq85 | robosuite mount, pose **[freeze]** |
| Target B3 | GR1, fixed body, right arm | 7 | Robotiq85 (replaces the Fourier hand) | base `[-0.53, 0.23, 0.95]` m, torso pitch 0.45 rad (current harness values; re-confirmed at freeze) |

- **Same gripper on every target.** Using Robotiq85 on all three targets means differences between targets come from arm kinematics and mounting, not the gripper. Panda → target always changes the gripper.
- **GR1 fixed body.** Floating base, torso, head, legs and left arm are welded at fixed transforms. No balance or locomotion. Every control step checks the fixed bodies for drift (tolerance 1e-8, as in the current harness).
- **Base placement.** Each target's base pose comes from the calibration step (§9.1). It is then shared by every task and method. Methods MUST NOT move the base.
- **Home configuration.** Each robot resets to one fixed joint configuration **[freeze]**, identical across tasks, starts and methods.
- Native joint limits, torque limits and collision geometry are kept. Methods MUST NOT edit robot or scene models.

## 5. Observation interface

Every `step` and `reset` returns the same dictionary on every robot:

| Key | Shape / type | Contents |
|---|---|---|
| `agentview_rgb` | `uint8 [256, 256, 3]` | fixed world-frame external camera (LIBERO `agentview`), same pose for all robots |
| `wrist_rgb` | `uint8 [256, 256, 3]` | gripper-mounted camera (`robot0_eye_in_hand`); mount offset relative to the TCP **[freeze]**, same for all Robotiq85 targets |
| `eef_pos` | `float64 [3]` | TCP position, world frame, metres |
| `eef_quat` | `float64 [4]` | TCP orientation, world frame, `(x, y, z, w)` |
| `gripper_qpos` | `float64 [2]` | finger opening, normalized to [0, 1] (0 = closed, 1 = fully open) on every gripper |
| `joint_pos` | `float64 [n_dof]` | arm joint positions (length depends on the robot) |
| `joint_vel` | `float64 [n_dof]` | arm joint velocities |
| `instruction` | `str` | BDDL language instruction |
| `robot` | `str` | robot ID (`panda`, `ur5e`, `kinova3`, `gr1_fixed`) |

- `eef_pos`, `eef_quat` and `gripper_qpos` are the **robot-agnostic** part. Methods MAY use `joint_*`, but those keys differ in length between robots.
- Image orientation and channel order MUST be identical for all robots. LIBERO's flipped-image convention is undone in the environment, so every consumer sees upright images.
- **Privileged state is not part of the observation.** Object poses, contacts and other simulator state are available only through the privileged channel (§7.3) during adaptation, never during evaluation.

## 6. Action interface

**Primary interface (used for all scoring):** 7D Cartesian delta command, executed by robosuite `OSC_POSE` at 20 Hz.

| Index | Meaning | Range |
|---|---|---|
| 0–2 | TCP translation delta, world frame | [-1, 1], scaled to ±0.05 m per step |
| 3–5 | TCP rotation delta, axis-angle, world frame | [-1, 1], scaled to ±0.5 rad per step |
| 6 | gripper | -1 open, +1 close |

- Scaling, controller gains and the reference frame MUST match the controller that produced the LIBERO Panda demonstrations, so that source actions mean the same thing on every robot. That controller is recorded in every demo file (`data.attrs['env_args']`) and is identical across all 10 tasks ([dataset manifest](../configs/benchmark/datasets/libero_goal_f13aa24a3da8.json)):
  `OSC_POSE`, input ±1, output ±0.05 m / ±0.5 rad, `kp` 150, `damping_ratio` 1, `impedance_mode` fixed, `uncouple_pos_ori` true, `control_delta` true, `ramp_ratio` 0.2, `control_freq` 20.
- The demos were recorded with LIBERO on robosuite 1.4; the pinned build is robosuite 1.5.2. The 1.5.2 controller settings that reproduce the recorded behaviour (including the input reference frame) are confirmed by the source replay check (§9.3) and then frozen **[freeze]**.
- Every target robot starts from the same gains (`kp` 150, `damping_ratio` 1). Only the calibration step (§9.1) may change them, and the result is frozen.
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

- A start is applied as: object and fixture state from the bank, robot at its home configuration (§4). The Panda-specific robot state stored in the LIBERO init files is discarded.
- Using the official LIBERO starts for evaluation makes the setup comparable to standard LIBERO evaluation.
- Evaluation and adaptation starts are checked to differ in every object pose (threshold 1e-5 m). The overlap between evaluation starts and the initial states of the released demos is measured and published; it is not removed, because the official LIBERO protocol has the same property.
- The same bank is used for every target robot of a task. A start that is invalid for one robot (initial penetration or instability) is listed in the manifest and excluded for that robot only.
- Banks store complete simulator state and model body/site transforms, hashed, as in the current harness.
- There is **no development bank**. Checkpoints are chosen by a rule declared before evaluation (e.g. "last after the declared update schedule"), never by evaluation results.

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
1. **Source sanity.** Replaying the recorded actions of the 50 demos on Panda in the pinned build reaches native success on at least 45/50 (90%). This checks the build, not any method.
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

## 11. Method interface

The environment knows nothing about methods. A submission provides:

```python
class Policy:
    def reset(self, task_id: str, robot: str, instruction: str) -> None: ...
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

## 12. Benchmark manifest and versioning

The released benchmark is one versioned manifest (`benchmark_manifest.json`) containing:
- container image digest and lockfile hash;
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
| Only GR1 can be built; UR5e and Kinova3 need equivalent builders and calibration | `gr1.py:110`, earlier UR5e code under `scripts/` |
| Rollout, banks and metrics refer to the plate and stove site directly | `src/cross_robot_real2sim/benchmark/environment.py:56-181` |
| Evaluation bank is sampled, not the official LIBERO init states | `environment.py:56-93` |
| Method registry and policy (SmolVLA) are coupled to the protocol | `src/cross_robot_real2sim/benchmark/core.py`, `learning.py`, `experiment.py` |
| Horizon 220 and image/proprio conventions differ from §5 and §10 | `configs/benchmark/*.json`, `scripts/vla_pilot_learning.py` |
| Benchmark code reads the G3 demo file from a hard-coded path; it should read the 10 files under `data/source` (fetched and verified by `scripts/fetch_libero_goal.py`) | `scripts/vla_pilot_common.py`, `src/cross_robot_real2sim/benchmark/data.py` |
| No container image; simulator materials live outside the repo | `scripts/vla_pilot_common.py` (`runs/vla_readiness_20261113`) |

## 14. Decisions made in this draft

| Decision | Chosen | Main reason | Alternative considered |
|---|---|---|---|
| Task suite | LIBERO-Goal, all 10 tasks, gated per cell | one scene, one calibration per robot; existing data and assets | LIBERO-10 (longer tasks, more scenes) |
| Targets | UR5e, Kinova3, GR1-fixed | common in cross-embodiment work, all in robosuite; GR1 already built | IIWA, Sawyer, Jaco |
| Gripper | Robotiq85 on all targets | isolates arm differences between targets | robosuite default grippers |
| Action space | Cartesian OSC deltas (primary), joint (secondary) | matches the source demos; robot-agnostic | joint-only |
| Evaluation starts | official LIBERO init states | comparability with standard LIBERO numbers | sampled bank (current harness) |
| Horizon / success | 300 steps; predicate held 20 steps; LIBERO-standard also reported | LIBERO-Goal convention plus robustness to transient success | 220 steps (current harness) |
| Prior corpus | none in v1; retrieval methods search the 500 LIBERO-Goal demos | smaller download, one scene, simpler dataset definition | LIBERO-90 for every method |
| Human video | out of scope for v1 | no pinned human data for these tasks exists | add for all methods in v2 |
| Privileged access | allowed during adaptation if declared | our method needs it; transparency instead of a ban | ban it |
| Seeds | 3 training seeds × 50 starts | needed for intervals that can separate methods | 1 seed (current full config) |
