# 4. Dataset specification for selection and generation

## Source dataset

The fixed-GR1 benchmark uses **50 successful Franka Panda demonstrations** of **Push the plate to the front of the stove** from **LIBERO-Goal**. Initial selection and feedback retrieval draw from the same task-specific HDF5 file. The loader checks that all 50 episodes have positive terminal reward. [Pinned dataset directory][libero] · [Source loader][loader]

| Field | Value |
| --- | --- |
| Hugging Face repository | `yifengzhu-hf/LIBERO-datasets` |
| Revision | `f13aa24a3da8c43c7225569f28c562979fa0e35a` |
| File | `libero_goal/push_the_plate_to_the_front_of_the_stove_demo.hdf5` |
| File size | 762,855,139 bytes |
| SHA-256 | `36b4e1bced49d2f4ff6b2fce6b1596a63978e14199e2513cd0df71e127bf47a6` |
| Expected local path | `runs/vla_readiness_20261113/dataset/libero_goal/push_the_plate_to_the_front_of_the_stove_demo.hdf5` |

Each `data/demo_*` group supplies `model_file` (serialized MuJoCo scene), `states` (time, joint positions, and joint velocities), `actions` (7D Cartesian and gripper commands), and `rewards`. Selection uses plate motion from `states` and end-effector position from `obs/ee_pos`. The visual retrieval comparators also read `obs/agentview_rgb`, `obs/eye_in_hand_rgb`, `obs/ee_ori`, and `obs/gripper_states` from the Panda file. [Recorded protocol and checksum][protocol] · [Replay code][replay] · [Visual index code][retrieval]

## Selection

- **Initial selection.** The full method probes four evenly spaced frames in each Panda episode. Each probe must pass GR1 inverse kinematics (IK) within 15 mm and 0.15 rad, respect native joint limits, and pass the static arm/environment collision check. The selector takes the shortest eligible episode first and then maximizes diversity of starting plate positions, up to three episodes.
- **Feedback selection.** After a counted GR1 adaptation rollout, the full method ranks unused Panda segments by alignment with GR1's remaining push direction, plate displacement, rear approach, and motion-window length, with a penalty for episode length. It requests up to two segments and checks retargeted contact geometry before generating examples. GR1 rollouts supply contact and goal diagnostics. The action labels are derived offline from Panda data.
- **Measured GR1 smoke run.** Only `demo_5` passed the initial screen and produced **45 anchors**. The first feedback round added **31 anchors** from `demo_32` frames `[28, 115)` for **76 total** in `our_full`. [Source pool][smoke-pool] · [Feedback trace][smoke-feedback] · [Metrics][smoke-metrics]

## Offline generation and output schema

The generator restores every source frame of a selected episode, copies the recorded non-robot scene state into GR1, and solves for the target arm pose. Every valid even-indexed frame inside the selected interval can become an **anchor**, a two-camera observation paired with a future action chunk. Recorded Panda object motion drives the scene replay. The generator takes zero GR1 physics steps. [Generation code][loader] · [Policy preprocessing][preprocessing]

| Array in `data.npz` | Shape | Contents |
| --- | --- | --- |
| `images` | `[N, 2, 256, 256, 3]` | Rendered GR1 RGB, external `agentview` first and wrist `robot0_eye_in_hand` second |
| `states` | `[N, 8]` | GR1 tool-center position and rotation vector plus two gripper values |
| `actions` | `[N, 50, 7]` | A 50-step chunk with three Cartesian translation values, three rotation values, and one gripper command per step |
| `actions_id_pad` | `[N, 50]` | Boolean mask. `true` excludes out-of-episode or statically invalid labels from training. |

Initial chunks use Panda commands with a translation correction on the first command. In feedback rounds, the full method searches for a bounded contact offset, then recomputes Cartesian labels from solved GR1 poses using a response-dependent lookahead of two to five frames. Gripper commands come from Panda. Valid future labels may extend past the selected anchor interval within the same episode. A generated batch requires at least 20 anchors. The run saves `audit.json` beside the arrays under `runs/RUN_ID/shared/data/`, including each anchor's source demo, frame, generation mode, and triggering feedback episode when applicable. [Generation and lineage code][loader]

## Earlier experiments

- **Panda → UR5e plate pushing** used the same LIBERO-Goal file and checksum. The initial pilot selected `demo_5`, `demo_38`, and `demo_26`, generating 189 training anchors from offline UR5e rendering and retargeting. [Pilot selection][ur5-selection] · [Execution manifest][ur5-manifest] · [Pilot results][ur5-results]
- **Panda → UR5e can placement** used the Robomimic Can PH v1.5 low-dimensional HDF5 containing 200 human-operated Panda episodes. That baseline selected Panda records and trained on executed source-retargeted UR5e teachers. [Robomimic file][robomimic] · [Selection methods][can-selection] · [Fast run report][can-run]

[libero]: https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_goal
[robomimic]: https://huggingface.co/datasets/robomimic/robomimic_datasets/blob/main/v1.5/can/ph/low_dim_v15.hdf5
[loader]: ../src/cross_robot_real2sim/benchmark/data.py
[replay]: ../scripts/vla_pilot_processing.py
[retrieval]: ../src/cross_robot_real2sim/benchmark/retrieval.py
[preprocessing]: ../scripts/vla_pilot_learning.py
[protocol]: ../results/benchmark_smoke_20261119T191355Z_1340243/protocol.json
[smoke-pool]: ../results/benchmark_smoke_20261119T191355Z_1340243/source_pool.json
[smoke-feedback]: ../results/benchmark_smoke_20261119T191355Z_1340243/provenance/seed_0/our_full/feedback_01.json
[smoke-metrics]: ../results/benchmark_smoke_20261119T191355Z_1340243/metrics.csv
[ur5-selection]: ../results/vla_minimal_20261113T185314Z/selection.json
[ur5-manifest]: ../results/vla_minimal_20261113T185314Z/execution_manifest.json
[ur5-results]: ../results/vla_minimal_20261113T185314Z/README.md
[can-selection]: ../1_Data%20Selection/METHODS.md
[can-run]: ../results/fast_20261105T182127Z/FINAL_REPORT.md
