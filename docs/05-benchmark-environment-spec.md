# 5. Standardized cross-embodiment benchmark environment — specification v2.0

**Status:** implemented and sealed (2026-12-11, branch `benchmark-final`); version 2 sealed 2026-12-12 (practice rules, §7.2 and §12). Every value below that was marked **[freeze]** in the draft has been produced by the calibration step (§9) and recorded in the benchmark manifest (§12); none was chosen by hand. Decisions are in §14.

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

**Ten LIBERO tasks, one per skill** (decided 2026-12-11). They were picked from all 130 LIBERO tasks: for each of 10 different skills, the task the GR1 reaches best (survey in §15.1). LIBERO-Goal alone was not used because the GR1 reaches only 4 of its 10 tasks (§15.1).

| ID | Task (`suite/BDDL stem`; LIBERO-Goal stems stand alone) | Skill | Scene layout |
|---|---|---|---|
| T1 | `put_the_bowl_on_the_stove` | place on a fixture | LIBERO-Goal |
| T2 | `put_the_cream_cheese_in_the_bowl` | place in a container | LIBERO-Goal |
| T3 | `turn_on_the_stove` | turn a knob | LIBERO-Goal |
| T4 | `libero_90/KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl` | stack | Kitchen scene 2 |
| T5 | `libero_90/KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate` | place on an object | Kitchen scene 2 |
| T6 | `libero_90/KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet` | open a drawer | Kitchen scene 2 |
| T7 | `libero_90/KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet` | close a drawer | Kitchen scene 5 |
| T8 | `libero_90/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet` | place in a drawer | Kitchen scene 4 |
| T9 | `libero_90/KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it` | two steps: open a drawer, place in it | Kitchen scene 1 |
| T10 | `libero_90/STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy` | place in a compartment | Study scene 2 |

- The list is `runtime.TASKS`. The old LIBERO-Goal list is kept as `runtime.LIBERO_GOAL_TASKS` (it is what `suite_tasks("libero_goal")` returns).
- **Scene layouts.** The tasks use 6 layouts (LIBERO-Goal, Kitchen scenes 1, 2, 4, 5, Study scene 2). Tasks of one layout share the table, fixtures and robot placement (§4); `runtime.scene_of(task)` gives a task's layout.
- **Selection rule (for the paper):** "10 tasks selected from LIBERO, one per skill, by the GR1's reach". Reach favours tasks near the table front; this is stated wherever results are reported.
- **Swap rule.** A task that fails any gate (§9) for either robot is replaced by the next-highest-reach passing task of the same skill, else by the highest-reach passing task of an unused skill.
- **One swap was made.** "Close the microwave" (Kitchen scene 6, skill: close a door) failed the achievability gate on the GR1: 0 of 10 teacher runs succeeded, the GR1's hand trailing the demo by 10–17 cm in that scene ([`results/achievability_20261211T063830Z`](../results/achievability_20261211T063830Z/README.md)). The only other door task with enough GR1 reach, "put the yellow and white mug in the microwave and close it" (LIBERO-10, 91%), needs a 450-step limit (half its demos are longer than 300 steps) and also failed on the GR1 (0 of 5, with the longer limit). It was replaced by the highest-reach task of an unused skill: "open the top drawer of the cabinet and put the bowl in it" (Kitchen scene 1, GR1 reach 98%, a two-step task).
- The instruction string given to policies MUST be the `language` field of the pinned BDDL file, verbatim.
- **Cell inclusion.** A (task, target robot) pair is a *cell*. A cell enters the benchmark only if it passes the feasibility gate (§9.3). The gate runs once, before any method is trained, and its outcome is recorded in the manifest. Cells are never added or removed after method results exist.
- The **main aggregate** is computed over cells that passed for every target robot. Per-cell results are always reported as well.

## 4. Robots

| Role | Robot | Arm DoF | Gripper | Base |
|---|---|---:|---|---|
| Source A | Panda | 7 | Panda gripper | LIBERO default mount (pedestal on the floor) |
| Target B1 | UR5e | 6 | Robotiq85 | robosuite pedestal, standing on the floor; spot per scene layout (below) |
| Target B2 | GR1, fixed body, right arm | 7 | Robotiq85 (replaces the Fourier hand) | feet on the floor (pelvis 0.95 m), waist leaning 0.45 rad (26°) as in Doyoung's setup; spot per scene layout (below) |

- **Same gripper on every target.** Using Robotiq85 on all three targets means differences between targets come from arm kinematics and mounting, not the gripper. Panda → target always changes the gripper.
- **GR1 model files.** robosuite 1.4.0 has no GR1; its model and meshes are taken from the robosuite 1.5.2 package as pinned asset files (robots step). The other robots come from robosuite 1.4.0.
- **GR1 fixed body.** Floating base, torso, head, legs and left arm are welded at fixed transforms. No balance or locomotion. Every control step checks the fixed bodies for drift (tolerance 1e-8, as in the current harness).
- **GR1 forearm and Robotiq.** The Robotiq sits where the GR1's own hand was, and the GR1 forearm's collision box (body `r_hand_yaw`) reaches 19 mm into the Robotiq base. Left in, that contact pushed the wrist and the hand drifted 95 mm in 3 s while commanded to hold still. Contacts between the forearm and the gripper are therefore excluded (`robots.py`, `add_gripper`); the forearm still collides with the scene. After the fix the GR1 holds still to 0.0 mm, like the Panda and UR5e.
- **Base placement, per scene layout.** Each target's base position comes from the calibration step (§9.1), once per scene layout, and is shared by every task of that layout and every method. Methods MUST NOT move the base. Base body positions (world frame, m; [`results/scene_calibration_20261211T064122Z`](../results/scene_calibration_20261211T064122Z/README.md)):

  | Scene layout | Panda (reference) | UR5e | GR1 |
  |---|---|---|---|
  | LIBERO-Goal | [-0.66, 0, 0.912] | [-0.66, 0, 0.912] | [-0.555, 0.28, 0.95] |
  | Kitchen scene 1 | [-0.66, 0, 0.912] | [-0.66, 0, 0.912] | [-0.555, 0.18, 0.95] |
  | Kitchen scene 2 | [-0.66, 0, 0.912] | [-0.66, 0, 0.912] | [-0.555, 0.255, 0.95] |
  | Kitchen scene 4 | [-0.66, 0, 0.912] | [-0.66, 0.1, 0.912] | [-0.555, 0.255, 0.95] |
  | Kitchen scene 5 | [-0.66, 0, 0.912] | [-0.66, 0, 0.912] | [-0.555, 0.105, 0.95] |
  | Study scene 2 | [-0.75, 0, 0.912] | [-0.9, 0, 0.912] | [-0.795, 0.105, 0.95] |

  In Study scene 2, LIBERO's own Panda pedestal overlaps the study table's base by 11 cm. Both are fixed, so this has no effect on the physics, and it is where the Panda's demos were recorded; it is left as LIBERO has it. The UR5e and GR1 placements are chosen so that no fixed part overlaps anything.

  The UR5e's pedestal stands on the floor at the same height as the Panda's (decided 2026-12-11; the earlier raised base is dropped), so only its forward/back/sideways position was searched.
- **Home configuration, per scene layout.** Each robot resets to one fixed joint configuration per layout, identical across that layout's tasks, starts and methods. It puts the hand exactly where the Panda's hand is at its LIBERO home, in the same orientation (found by IK, §9.1). For the GR1 the elbow placement was then chosen to make its arm respond more like the Panda's (§6). Stored in `configs/benchmark/robots/<robot>.json` under `scenes`.
- **Checked** in every task ([`results/robot_checks_20261211T065310Z`](../results/robot_checks_20261211T065310Z/README.md), `scripts/check_robots.py`): the start hand pose matches the Panda's within 1.8 mm and 1.7°; holding still moves the hand less than 0.01 mm in 3 s; the gripper reads 0.95–0.97 open and 0.02–0.04 closed on every robot; no arm part touches the scene at home.
- Native joint limits, torque limits and collision geometry are kept. Methods MUST NOT edit robot or scene models.

## 5. Observation interface

Every `step` and `reset` returns the same dictionary on every robot:

| Key | Shape / type | Contents |
|---|---|---|
| `agentview_rgb` | `uint8 [256, 256, 3]` | fixed world-frame external camera (LIBERO `agentview`), same pose for all robots |
| `wrist_rgb` | `uint8 [256, 256, 3]` | gripper-mounted camera (`robot0_eye_in_hand`), placed on every robot at the Panda's pose relative to the TCP: 9.7 cm behind it, 5 cm to the side, looking along the fingers |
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

**Implemented** (`standard_bench/interface.py`, `BenchEnv`). Checked on all three robots at a bank start: identical keys, shapes and types; images upright; the start pose agrees with the Panda's within 1.8 mm / 1.7° in every task (§4); `gripper_qpos` reads 0.95–0.97 at the start and 0.03–0.05 after closing; holding still moves the hand 0.0 mm in 3 s on every robot.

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
- **GR1 home posture** ([`results/gr1_posture_20261211T065111Z`](../results/gr1_posture_20261211T065111Z/README.md), `scripts/choose_gr1_posture.py`).
  - *Why.* The GR1 arm has 7 joints, so the same hand pose can be held with the elbow in different places, and some places keep the wrist further from its limits.
  - *Candidates.* Per scene layout, IK to the home hand pose from the default angles and from 60 random starting angles; the 5 postures furthest from the joint limits are tested next to the default.
  - *Tests.* The 14 test moves (as in the gain tuning) compared with the Panda's in the same layout, the reference teacher (§9.3) on 4 demos per task, joint-limit hits, hold-still drift and arm-scene contact.
  - *Rule ("adopt if clearly better", agreed 2026-12-11).* A candidate replaces the default only if it is closer to the Panda on both the worst and the mean test move, reaches a joint limit in no more test moves than the default, does not drift or touch the scene, and the teacher does at least as well. ("No joint-limit hit at all" was the first wording, but the default posture itself hits limits in every layout, so it could not be met.)
  - *Result.* A new posture is adopted in 3 of 6 layouts. Worst test move off the Panda: 58% → 41% (LIBERO-Goal; teacher 1/12 → 10/12), 78% → 46% (Kitchen scene 2), 74% → 29% (Study scene 2). Kitchen scenes 1, 4 and 5 keep the default. Reach is unchanged (it is measured by IK, not from home).
  - *What remains.* The GR1 still responds less like the Panda than the UR5e does (worst test move 29–78% off). This is the embodiment gap the benchmark measures; it is not tuned away further.
- **Secondary interface (MAY be offered to methods that need it):** absolute joint-position targets via `JOINT_POSITION` control at 20 Hz. Results using it are labelled `interface=joint` and are reported separately from the primary table.
- Actions outside the range are clipped by the environment, and the clipping is counted in the episode log.
- A policy MAY return an action chunk; the evaluator executes it one action per control step. How many actions to execute before re-querying is the method's choice, recorded in its submission.

## 7. Dataset and target-interaction rules

### 7.1 Released data (identical for every method)

| Set | Contents | Source |
|---|---|---|
| **Task demos** | 50 successful Panda demonstrations per benchmark task (§3; 500 demos) | `yifengzhu-hf/LIBERO-datasets` @ `f13aa24a3da8c43c7225569f28c562979fa0e35a`: `libero_goal/<stem>_demo.hdf5` and `libero_90/<stem>_demo.hdf5` |

- **Location:** `/mnt/data-hdd/cross_robot_real2sim_data/libero/f13aa24a3da8/<suite>/`, linked from the repo as `data/source`. All 130 LIBERO tasks are downloaded and verified there; only the 10 benchmark tasks' files are released data (their hashes are in the manifest, §12). Files are read-only for everyone; folders are readable by every account.
- **Fetch and verify:** `scripts/fetch_libero_goal.py` downloads the files and checks each size and SHA-256 against the values Hugging Face lists. `checksums.sha256` sits next to the data (`sha256sum -c checksums.sha256`).
- **Manifest:** [`configs/benchmark/datasets/libero_goal_f13aa24a3da8.json`](../configs/benchmark/datasets/libero_goal_f13aa24a3da8.json), written by `scripts/audit_libero_goal.py`. It holds each file's size and SHA-256, demo count, episode lengths, action ranges, instruction and the stored controller and environment settings.
- **Audit results (LIBERO-Goal files):** all 10 files have 50 demos, all ending in success, with every field the benchmark reads. Images are 128×128 in the OpenGL (upside-down) convention.
- **Demo lengths of the benchmark tasks** (from the replay check, §9.3): medians 74–196 steps; the longest demo of any task is 252 steps (T9, open the drawer and put the bowl in it). Every demo of every task fits in the 300-step horizon (§10), so no task needs a longer one.
- **No prior corpus in v1.** The other 120 LIBERO tasks are on disk (they were needed for the task survey) but are not released data in v1. If a later version adds them, they are released to every method and the benchmark version changes.
- **Re-rendered views.** LIBERO HDF5 images are 128×128. The benchmark ships a tool that replays each demo's recorded simulator states in the pinned build and re-renders both cameras at 256×256, matching §5. The re-rendered set is released with its own hashes. Methods MAY use either resolution.
- **Nothing else.** No target-robot demonstrations, no human video, and no other datasets are part of v1. A method that uses outside data (other than a pretrained model's original pretraining data, §7.4) is reported in a separate track and MUST declare it.
- **Human video is out of scope for v1.** If a v2 adds it, it will be released to every method, not to one baseline.

### 7.2 Target rollouts

- The only way to obtain data from a target robot is an **adaptation rollout**: an episode on that robot started from the **adaptation bank** (§8) through the benchmark's counted entry point.
- **Budgets:** K ∈ {0, 10, 20, 50, 100} adaptation rollouts **per task** on each target robot (v2, decided 2026-12-12; v1 had {0, 10, 20, …, 100}). `evaluate.K_VALUES`. K counts started episodes; an episode counts once it executes its first `env.step`, even if it fails or crashes.
- **Nested budgets (v2).** A method makes **one adaptation run per (task, target robot, training seed), with budget 100**, and runs its episodes in order. The checkpoint it reports at budget K MUST be trained only on that run's first K episodes (`episodes/000.npz` … `episodes/<K-1>.npz`, in ledger order), plus the released data. The K = 20 checkpoint has therefore seen exactly 20 tries per task, like an independent K = 20 run, but the tries are shared with the larger budgets: 100 tries per task, robot and seed cover every K instead of 180 separate ones.
- **Practice across tasks (v2).** A checkpoint for (robot, K, training seed) MAY learn from the first K episodes of every task's run on that robot (one model for all tasks, as VLAs are trained), or only from its own task's. It MUST NOT use episodes from another target robot. The submission declares which (`practice_scope`, §11).
- Rollouts on the source robot (Panda) in simulation are also counted and reported, separately from K.
- Zero-interaction computation (IK, rendering of recorded states, replay without stepping physics, offline relabeling) is free and uncounted, but MUST NOT step physics on a target robot.
- Failed target rollouts MAY be used as data in any way the method chooses. Whether they are used as imitation targets is recorded in the submission.

**Implemented** (`standard_bench/adapt.py`, `scripts/adapt.py`). An adaptation run is a folder for one method on one cell at one budget (100 for nested practice). Its `ledger.json` fixes the task, robot, K, method, access level, training seed and benchmark manifest (hash and whether it was sealed) when the folder is first used, and any later call with different values is refused. Like evaluation, every call first checks the benchmark manifest (§12) and refuses on any difference; `--allow-unsealed` runs anyway and marks the run `sealed: false`, and sealed and unsealed episodes never share a run. Starts are used in order: episode *n* runs from adaptation start *n*, and any other start is refused before the policy is loaded. Each call runs one episode and saves it to `episodes/<n>.npz`: per-step §5 observations, actions and success, plus object poses, contact count and controller tracking error when the submission declares `privileged`. Camera images are saved at 128×128 (each pixel the mean of a 2×2 block of the 256×256 observation; v2), the resolution of the released LIBERO demos; the policy itself always receives the full 256×256 observation (§5). Measured: about 44 KB per step, so 4–13 MB per episode. The episode is written to the ledger *before* it starts, so a crash still counts. Call K+1 is refused. Panda runs take no K and are only counted. Tested (v2, 2026-12-12): two episodes replaying released demo actions on `turn_on_the_stove`/UR5e in one budget-100 run were recorded in order at 128×128 (88 and 105 steps, 3.8 and 4.6 MB); budget 30 was refused. Tested (v2, 2026-12-13): starts out of order, repeated or skipped (`--start 5` and `--start 1` after three episodes, `--starts 4-5`) were refused and not counted; a crashed episode still advanced the order; `--training-seed 1` on a seed-0 run was refused; with one byte added to a robot settings file, practice was refused, `--allow-unsealed` was refused on the sealed run and ran on a new one (`sealed: false`), and after restoring the file that unsealed run could not be continued while the sealed one could. Tested (v1): K = 2 refused the third call; a policy crashing at step 5 used up K = 1; changing K on an existing folder was refused; with the final budgets, K = 100 refused the 101st call (§10).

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
| **Evaluation** | 50 per task | the official LIBERO `*.pruned_init` states of the task (object and fixture part) | final scoring only |
| **Adaptation** | 100 per task (one per practice try at the largest budget) | native BDDL placement sampler, seeds 2000–2099 | counted adaptation rollouts |

- A start is applied as (`banks.apply_start`): `env.reset()` (robot at its home configuration, §4), then the stored object and fixture layout, then **10 control steps (0.5 s) holding still** so objects come to rest. LIBERO starts objects a few cm above their support and they drop when physics runs; common LIBERO evaluation scripts wait the same 10 steps. These steps are part of the start, not of the episode. Measured: objects move 0.0 mm in the following second. The Panda-specific robot state stored in the LIBERO init files is discarded.
- Using the official LIBERO starts for evaluation makes the setup comparable to standard LIBERO evaluation.
- Evaluation and adaptation starts are checked to differ in every object pose (threshold 1e-5 m). The overlap between evaluation starts and the initial states of the released demos is measured and published; it is not removed, because the official LIBERO protocol has the same property.
- The same bank is used for every target robot of a task. A start that is invalid for one robot (initial penetration or instability) is listed in the manifest and excluded for that robot only.
- Banks store the full scene layout, hashed: every non-robot body's placement (fixtures included) and every object joint's position (`kinematics.scene_snapshot`). This is robot-independent, so one bank serves every robot. Storing the fixture placement is required, not optional: `env.reset()` places the fixtures (stove, cabinet, wine rack) at a random spot within their BDDL region (about 2 cm), and fixture placement lives in the model, not in the state vector. Restoring a state alone therefore does not reproduce a scene; the replay check showed repeated replays diverging at first contact until the recorded model was restored too (`restore_recorded_scene` in the runtime).
- The official LIBERO init files contain states only, not fixture placement. For the evaluation bank, start *i* gets the fixture placement of `np.random.seed(1000 + i); env.reset()` and then the official state, which is LIBERO's own evaluation procedure (reset, then set the state) made repeatable. Adaptation start *j* uses `np.random.seed(2000 + j); env.reset()`.
- There is **no development bank**. Checkpoints are chosen by a rule declared before evaluation (e.g. "last after the declared update schedule"), never by evaluation results.

**Built** (bank version v2, `scripts/build_start_banks.py`, results in [`results/start_banks_20261211T071110Z`](../results/start_banks_20261211T071110Z/README.md)): for the 10 benchmark tasks, 50 evaluation + 100 adaptation starts each, checked with each robot at its final placement and home. **Every start is valid for all three robots** (no exclusions): no robot part inside the scene, no fixed part of the UR5e or GR1 inside the table, objects still after settling, and applying a start twice gives an identical simulator state. The Panda is exempt from the fixed-part check (it stands where LIBERO put it, §4). The closest any evaluation start comes to a released demo's first frame is 2–11 mm per task (largest object offset). Bank files: `/mnt/data-hdd/cross_robot_real2sim_data/banks/v2/<task>.json.gz` (`/` in a task name becomes `__`; read-only, 336 KB total); SHA-256 values, seeds and exclusions are in `configs/benchmark/banks/v2.json`, and `banks.load_bank` refuses a file that does not match. Bank v1 (the 10 LIBERO-Goal tasks, 16 adaptation starts, `configs/benchmark/banks/v1.json`, [`results/start_banks_20261211T033052Z`](../results/start_banks_20261211T033052Z/README.md)) is kept unchanged for history and is not used.

## 9. Environment acceptance tests

These run once when the environment is frozen. Every result goes into the manifest. A failure blocks the release.

### 9.1 Calibration (per target robot)
- Choose the base pose (per scene layout) and OSC gains so that the TCP can reach the reachable workspace of every task: every 10th demo frame's TCP pose of every task within 15 mm / 0.15 rad by IK, with joint limits respected and no static collision.
- Calibration MAY use the released demos and IK only, and MUST NOT step physics on any evaluation start.
- Output: base pose and home joint configuration per scene layout, OSC gains, camera offsets. These are frozen.
- **Done** (`scripts/calibrate_scenes.py`, [`results/scene_calibration_20261211T064122Z`](../results/scene_calibration_20261211T064122Z/README.md)). Per robot and layout: a 9×9 grid (UR5e, ±20 cm around the Panda's base) or 5×5 grid (GR1, ±10 cm around the survey's spot) of floor positions, then a 1 cm fine grid; every candidate must pass the body check (no fixed robot part inside the table or fixtures); best = highest worst-task reach, then mean. Home angles: IK to the Panda's home hand pose in that layout, in the exact orientation the interface reports (a two-finger gripper turned 180° grasps the same way, and IK may land on that twin; the first run did so for the UR5e in 5 layouts and was redone). Results in §4 and §9.3. Gains stay at the Panda's (§6).

### 9.2 Determinism and integrity
- Same build + same start + same action sequence ⇒ identical physics state trajectory (bitwise on CPU).
- Reset from a bank entry reproduces the stored state exactly.
- GR1 fixed-body drift stays below 1e-8 every step.
- Rendering the same state twice gives identical images on one machine.

### 9.3 Feasibility gate (per cell)
1. **Source sanity.** Replaying the recorded actions of the 50 demos on Panda in the pinned build reaches native success on at least 40/50 (80%). This checks the build, not any method. Blind replay of recorded actions cannot correct small numerical differences, which grow in contact-heavy tasks, so 50/50 is not expected even from a correct build.
   **Result** ([`results/source_replay_20261211T064122Z`](../results/source_replay_20261211T064122Z/README.md), `scripts/replay_libero_goal.py`): 477/500 overall; controller config matches the data for all 10 tasks; every replay is bitwise repeatable. **All 10 tasks pass:** T1–T8 at 47–50/50, T10 (book) at 44/50, T9 (open the drawer and put the bowl in it) at 41/50. (The earlier LIBERO-Goal run, [`results/source_replay_20261210T175105Z`](../results/source_replay_20261210T175105Z/README.md), gave 471/500.)
2. **Reachability.** At least 90% of demo-frame TCP poses (§9.1 criteria) are reachable by the target robot.
   **Result** ([`results/scene_calibration_20261211T064122Z`](../results/scene_calibration_20261211T064122Z/README.md)): **all 20 target cells pass.** UR5e 98–100% on every task; GR1 93–100% (lowest: T10 book 93%, T3 stove knob 96%). Panda control 98–100%.
3. **Achievability.** A reference teacher, following the Panda demo with the primary 7-D interface, completes the task (held success) at least once in 10 demos.
   - *Teacher* (`scripts/check_achievability.py`). The demo's object and fixture layout is put into the robot's env, and the robot starts at its own home. Each step the teacher sends the demo's own command for that step (the same command sets the same controller target on every robot, §6) plus a correction toward the demo's hand pose at that step. It stops at the 300-step limit.
   - *Command.* With $u_t$ the demo's action, $x^*_t$ the Panda's hand pose in the demo at step $t$, $x_t$ the robot's hand pose and $s$ the action scale (0.05 m position, 0.5 rad rotation, §6):
     $a_t = \mathrm{clip}_{[-1,1]}\big(u_t + (x^*_t - x_t)/s\big)$; rotation uses the axis-angle error $\mathrm{rotvec}(R^*_t R_t^\top)$; the gripper value is copied from the demo. Code: `scripts/check_achievability.py`, lines 77–79.
   - *Why it tracks the demo* (one axis, position; the OSC of §6):
     - The controller sets the target $r_t = x_t + s\,a_t$ and, ideally, the hand obeys $\ddot x = k_p (r_t - x) - k_d \dot x$ ($k_p = 150$, $k_d = 2\sqrt{k_p}$). A target robot's differences from the Panda (joint limits, mass, contact) add a term $d$. The demo obeyed the same law with $r^*_t = x^*_t + s\,u_t$.
     - Subtracting, the error $e = x - x^*$ obeys $\ddot e = k_p (r_t - r^*_t) - k_p e - k_d \dot e + d$.
     - *Copying the demo's action* ($a_t = u_t$): $r_t - r^*_t = e_t$, so within each step the error is pulled back to its own value at the step start. Nothing pulls it toward zero: a start offset stays and any mismatch $d$ accumulates.
     - *With the correction*: $r_t = x_t + s\,u_t + x^*_t - x_t = r^*_t$, so the robot's target equals the demo's target and $\ddot e = -k_p e - k_d \dot e + d$. This is stable (double pole at $-\sqrt{k_p} \approx -12$ /s, about 0.4 s to remove a start offset); a constant mismatch leaves an error of $d/k_p$ instead of a growing one. The divisor $s$ is what makes the robot's own $x_t$ cancel; it is not tuned.
     - Assumes the action stays inside $[-1, 1]$ (far from the path the action saturates, still pointing toward it) and small rotation errors (axis-angle errors only add approximately).
     - Measured: median worst distance from the demo path 17 mm (Panda), 24 mm (UR5e), 46 mm (GR1); in the GR1's failed runs 82 mm against 32 mm in its successes, mostly where its wrist reaches joint limits (§6).
   - *Uses demo scenes, not adaptation starts.* The teacher needs the demo's object layout to follow the demo's hand path, so it runs in the 10 first demo scenes of each task, which are released data. (The draft said "adaptation starts".) Evaluation starts are never touched.
   - *Earlier teacher versions.* Chasing the demo's hand pose alone (no demo command) trailed the demo by 3–6 cm and failed "open the drawer" even on the Panda; waiting at each demo point ran out of time. Both were dropped (kept in [`results/achievability_20261211T063830Z`](../results/achievability_20261211T063830Z/README.md) only for the swap below).
   - **Result** ([`results/achievability_20261211T070932Z`](../results/achievability_20261211T070932Z/README.md)): **all 30 cells pass** (held successes out of 10):

     | Task | Panda | UR5e | GR1 |
     |---|---|---|---|
     | T1 bowl on the stove | 10 | 10 | 10 |
     | T2 cream cheese in the bowl | 9 | 9 | 4 |
     | T3 turn on the stove | 10 | 10 | 10 |
     | T4 stack the bowls | 8 | 9 | 1 |
     | T5 bowl on the plate | 9 | 8 | 4 |
     | T6 open the drawer | 10 | 4 | 6 |
     | T7 close the drawer | 10 | 10 | 9 |
     | T8 bowl in the bottom drawer | 10 | 8 | 7 |
     | T9 open the drawer, bowl in it | 10 | 2 | 2 |
     | T10 book in the caddy | 9 | 7 | 7 |

   - *Swap.* "Close the microwave" was in the first list and failed here on the GR1 (0/10); it was swapped by the §3 rule.
   - The teacher's success rate is not a target for methods: it only shows each task can be done on each robot through the benchmark interface. Low teacher numbers (GR1 T4, UR5e/GR1 T9) mark the hardest cells.

A cell that fails any check is excluded from the benchmark and listed with the reason. These checks use only released data, so they do not touch the evaluation bank. **No cell was excluded:** the cell list is all 10 tasks × {Panda, UR5e, GR1}.

## 10. Evaluation protocol

- **Episode:** horizon 300 control steps (15 s) for every task. This matches the LIBERO-Goal horizon used in LeRobot's LIBERO evaluation. Every one of the 500 released demos finishes within it (longest 252 steps, §7.1). The rule was: 300, or the smallest multiple of 50 covering 98% of a task's demos if longer; no task needed more.
- **Primary metric:** *held success* — the native BDDL goal predicate is true for 20 consecutive control steps (1 s) before the horizon ends.
- **Secondary metrics:** LIBERO-standard success (predicate true at any step), final-step success, episode length to success, arm-environment collision steps, joint-limit violations, action clipping count.
- **Per cell:** 50 evaluation starts × 3 training seeds, at each budget K ∈ {0, 10, 20, 50, 100}. The full grid is 330 cells (10 tasks × (1 Panda + 2 targets × 5 K) × 3 seeds). Report success rate and a 95% Wilson interval per seed, plus the mean across seeds.
- **Aggregate:** unweighted mean of per-cell success over the main cell set (§3), per target robot and overall.
- **Inference seed:** fixed per (start, training seed) and recorded.
- **Sealing:** every checkpoint for every K is produced before any evaluation runs. The evaluator verifies code, asset, dataset and bank hashes against the manifest before it runs, and refuses to run if any differ. Evaluation has no path back into training.
- **Compute reporting:** each submission reports optimizer updates, GPU-hours, and total counted interactions (target and source).

**Implemented** (`standard_bench/evaluate.py`, `scripts/evaluate.py`). One call scores one cell at one (checkpoint, training seed, K). It runs every evaluation start not excluded for the robot, each starting with the 0.5 s settle (§8). An episode ends at held success or at 300 steps. Results go to the shared folder `/mnt/data-hdd/cross_robot_real2sim_data/submissions/<method>/` (one `eval_<task>_<robot>_<UTC>/` per call, or one `grid_<UTC>/` per grid run), so every scoring run from everyone is kept:
- `run.json`: submission, checkpoint, seeds, code commit, versions;
- `episodes.jsonl`: one line per start with every metric above, query count and inference time;
- `summary.json`: rates and the Wilson interval;
- optional GIFs.

The inference seed is `1_000_000 × training seed + start index`. Before running, the evaluator checks the benchmark manifest (§12) and that (task, robot) is a benchmark cell; on any difference it refuses to run. `--allow-unsealed` lets a development run go on anyway, and its results are marked `sealed: false`; only `sealed: true` results count. `run.json` records the manifest's hash.

**Reported result.** A method may be scored many times. Its owner sends the path of the final grid folder(s); the final graph is built from those folders only (`scripts/compare_methods.py`: sealed results on all 50 starts, one benchmark version). Other runs stay in `submissions/` but are not reported.

Checked:
- Replaying 50 Panda demos (5 per task) through `BenchEnv` scores 47/50 at any step, the same 94% as the replay check (§9.3), and 44/50 held: three demos reach the goal only briefly.
- Rerunning the same policy gives identical episode logs.
- With the final setup (2026-12-11), on one new task per robot (Panda T9, UR5e T10, GR1 T4; 5 starts each): every run is `sealed: true`; a rerun of the GR1 run gives identical episode logs.
- Adding one byte to a robot settings file makes the evaluator refuse ("robot_settings: … ur5e.json changed"); with `--allow-unsealed` the run goes on and is marked `sealed: false`; after restoring the file the check passes again. A task outside the cell list (e.g. the old `put_the_bowl_on_the_plate`) is refused.
- Practice budget K = 100: 100 counted episodes (each crashing on purpose at the first step) used it up, and the 101st was refused.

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
practice_scope: per_task | all_tasks | none   # whose practice a checkpoint learns from (§7.2)
actions_executed_per_query: <int>
```

- Practice episodes on a target robot run only through the counted adaptation entry point (§7.2).
- Evaluation is run by the benchmark's evaluator (§10), not by the method's own code.
- The policy is not time-limited; simulation waits for `act`. Inference time is logged.

**Implemented.**
- **Separate process.** A method's policy runs in the method's own Python environment (e.g. with PyTorch), named in the declaration's `python` field. The benchmark starts it as a separate process (`standard_bench/policy_io.py`, which needs only numpy there) and talks to it over a local socket: a JSON header plus raw array bytes, nothing unpickled. `python: inprocess` runs numpy-only policies inside the benchmark.
- **Declaration.** Two keys beyond the list above: `entrypoint` (`module:function`, called with the checkpoint path, returning the policy) and `python`. `practice_scope` (v2): `per_task` (each task's checkpoint learns only from that task's practice), `all_tasks` (one model per robot, K and seed learns from every task's practice) or `none` (no practice used). With `all_tasks` the grid's checkpoint template leaves out `{task}`, e.g. `ckpts/{robot}/K{K}_seed{seed}.pt`.
- **How to run a method, step by step** (template, practice, scoring, results table): [`examples/benchmark_policy/README.md`](../examples/benchmark_policy/README.md).

## 12. Benchmark manifest and versioning

The released benchmark is one versioned manifest, [`configs/benchmark/benchmark_manifest.json`](../configs/benchmark/benchmark_manifest.json), written by `scripts/build_manifest.py` (`standard_bench/manifest.py`). It holds:
- versions: robosuite, MuJoCo, dataset and asset revisions, bank version;
- SHA-256 of `requirements-bench.lock` (the shared environment's exact package set);
- SHA-256 of the benchmark code (`standard_bench/*.py`);
- SHA-256 of the robot models (the GR1 source model; robosuite's UR5e, Panda, Robotiq85 and Panda-gripper files) and of the robot settings files (placements, home angles, `configs/benchmark/robots/*.json`);
- SHA-256 of the 10 task (BDDL) files and of each task's demo file (from the dataset's `checksums.sha256`, itself hashed);
- SHA-256 of the bank manifest and every bank file (§8; per-robot exclusions are inside the bank manifest);
- the setup-gate results (§9): source replay, robot placement, GR1 posture, robot checks, start banks, achievability (folder and hash of each `summary.json`);
- the cell list (§9.3).

`evaluate()` recomputes all of it before every run (about 1 s) and refuses on any difference. Any change to anything in the manifest creates a new version: rerun the gates, then `scripts/build_manifest.py`. Results are only comparable within one version; every results file records the manifest hash it used. `scripts/build_manifest.py --verify` prints the check.

**Version 2** (2026-12-12; manifest `206cd644…` since 2026-12-13, before any v2 results, replacing `7f3d7207…`: practice checks the seal, and its run folder also fixes the training seed, the manifest and the order of starts, `standard_bench/adapt.py` only): K ∈ {0, 10, 20, 50, 100}; nested practice and practice across tasks (§7.2); `practice_scope` in the declaration (§11); practice images saved at 128×128. Only `standard_bench/episode.py`, `evaluate.py`, `adapt.py` and `manifest.py` changed. These change what practice records, how it is declared and which budgets are scored, not the simulator, robots, tasks, data or banks, so every gate result (§9) still holds and the gates were not rerun; the v2 manifest records the same gate results as v1. Version 1 results are not comparable with version 2 results.

## 13. The earlier harness (not used)

The earlier fixed-GR1 harness (`src/cross_robot_real2sim/benchmark/`) is not part of this benchmark: `src/cross_robot_real2sim/standard_bench/` implements this spec from scratch. The earlier harness differed from this spec as follows (kept for reference, for anyone comparing old results):

| Gap | Where |
|---|---|
| Task is hard-coded to one LIBERO-Goal task (push the plate) | `src/cross_robot_real2sim/benchmark/gr1.py:115` |
| Only GR1 can be built; UR5e needs an equivalent builder, and both need calibration | `gr1.py:110`, earlier UR5e code under `scripts/` |
| Rollout, banks and metrics refer to the plate and stove site directly | `src/cross_robot_real2sim/benchmark/environment.py:56-181` |
| Evaluation bank is sampled, not the official LIBERO init states | `environment.py:56-93` |
| Method registry and policy (SmolVLA) are coupled to the protocol | `src/cross_robot_real2sim/benchmark/core.py`, `learning.py`, `experiment.py` |
| Horizon 220 and image/proprio conventions differ from §5 and §10 | `configs/benchmark/*.json`, `scripts/vla_pilot_learning.py` |
| Benchmark code reads that task's demo file from a hard-coded path | `scripts/vla_pilot_common.py`, `src/cross_robot_real2sim/benchmark/data.py` |
| Old harness loads simulator packages from a robosuite 1.4.0 overlay in `runs/vla_readiness_20261113`, not from the shared environment | `scripts/vla_pilot_common.py`, `src/cross_robot_real2sim/benchmark/gr1.py` |
| Old harness restores states without the recorded scene model, so fixture placement is random | `src/cross_robot_real2sim/benchmark/environment.py` |

## 14. Decisions

| Decision | Chosen | Main reason | Alternative considered |
|---|---|---|---|
| Task suite (2026-12-11) | 10 LIBERO tasks, one per skill, highest GR1 reach (§3), gated per cell | the GR1 reaches only 4 of the 10 LIBERO-Goal tasks; one task per skill keeps the set varied | LIBERO-Goal (GR1 on 4 tasks); the 10 highest-reach tasks (three are the same stove knob) |
| Task swap (2026-12-11) | "close the microwave" → "open the top drawer and put the bowl in it" | GR1 failed achievability (§9.3); no other door task fits the horizon and passes | keep it and report the GR1 cell as excluded |
| UR5e base (2026-12-11) | pedestal on the floor, same height as the Panda's | physically plausible, no floating pedestal in images; reach still 98–100% | raised base 10 cm |
| Robot placement | per scene layout (6 layouts) | the tasks come from 6 layouts with different tables and fixtures | one placement for all (impossible across layouts) |
| GR1 home posture (2026-12-11) | adopt a new elbow placement only if clearly better (rule in §6) | 3 of 6 layouts improved | keep the IK default everywhere |
| Achievability teacher | demo command plus correction toward the demo hand path, in demo scenes | the only version that completes every task on the Panda (control) | chase the demo hand pose only; wait at each demo point |
| Panda fixed-part check | exempt | the Panda stands where LIBERO put it and where its demos were recorded | exclude the Panda from the study task |
| Targets | UR5e, GR1-fixed | the target robots used in the earlier experiments in this repo | adding Kinova3, IIWA, Sawyer or Jaco |
| Gripper | Robotiq85 on all targets | isolates arm differences between targets | robosuite default grippers |
| Action space | Cartesian OSC deltas (primary), joint (secondary) | matches the source demos; robot-agnostic | joint-only |
| Evaluation starts | official LIBERO init states | comparability with standard LIBERO numbers | sampled bank (current harness) |
| Horizon / success | 300 steps; predicate held 20 steps; LIBERO-standard also reported | LIBERO-Goal convention plus robustness to transient success | 220 steps (current harness) |
| Prior corpus | none in v1; retrieval methods search the 500 released demos of the 10 tasks | simpler dataset definition, same data for every method | all of LIBERO-90 for every method |
| Human video | out of scope for v1 | no pinned human data for these tasks exists | add for all methods in v2 |
| Privileged access | allowed during adaptation if declared | our method needs it; transparency instead of a ban | ban it |
| Seeds | 3 training seeds × 50 starts | needed for intervals that can separate methods | 1 seed (current full config) |
| Budgets (2026-12-11) | K ∈ {0, 10, …, 100}; 100 adaptation starts per task | matches Doyoung's current sweep | {0, 1, 2, 4, 8, 16} (draft) |
| Budgets (2026-12-12, v2) | K ∈ {0, 10, 20, 50, 100} | 11 values made 690 scored cells (~34,500 evaluation episodes); 5 values give 330 and still show the curve's shape | keep 11 values |
| Nested practice (2026-12-12, v2) | one 100-try run per task, robot and seed; checkpoint at K uses its first K tries | a separate run per K needed 33,000 practice tries for the full grid; nested needs 6,000, and each checkpoint still sees exactly K tries | a separate run per K (v1) |
| Practice across tasks (2026-12-12, v2) | allowed, declared as `practice_scope` | VLAs on LIBERO are trained as one model across tasks (OpenVLA per 10-task suite; OpenVLA-OFT, TraceVLA, StarVLA, π0 across all suites); 27 checkpoints instead of 243 | one checkpoint per task only |
| Practice image size (2026-12-12, v2) | 128×128, 2×2 mean | 256×256 practice used ~30–60 MB per try (1–2 TB for the v1 grid); 128 px is the released demos' size and stays exact | 256 px; MP4 video (lossy) |
| Simulator build | robosuite 1.4.0, MuJoCo 3.3.7, shared read-only environment, no container | LIBERO requires robosuite 1.4.0; no Docker access on the shared account | robosuite 1.5.2 (incompatible with LIBERO); container |
| Source replay pass mark | 40/50 per task | blind replay drifts in contact-heavy tasks (T9 replays 41/50) | 45/50 |

## 15. Background and open items

### 15.1 How the tasks were chosen (GR1 reach)
This section is the record behind §3. Results below come from the first robot calibration run on LIBERO-Goal (`results/robot_calibration_20261210T184619Z/`) and from the survey of all LIBERO tasks.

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

*B. The highest-reach task for each of 10 different skills* (chosen 2026-12-11; task 9 was later swapped, §3):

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

Option B was chosen over keeping LIBERO-Goal (GR1 on 4 tasks) and over using only the 4 LIBERO-Goal tasks the GR1 passes, for both robots.

### 15.2 Open: storage for the full project bundle
The full project bundle (datasets, model weights, simulator assets) is to be placed on lab shared storage for use from another server. Pending:
- which storage: this machine's `/mnt/data-hdd` or storage on the new server;
- where the bundle files are now, and which are only available from their current owner (the rest can be re-downloaded from their public sources);
- total size.

`/mnt/data-hdd/cross_robot_real2sim_data/` already holds the verified LIBERO-Goal demos, LIBERO scene assets, GR1 model files and the shared simulator environment; the bundle should add what is missing (e.g. model weights) next to it rather than duplicate it.
