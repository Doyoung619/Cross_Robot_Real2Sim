# 1. Detailed implementation of the proposed methods

The proposed method adapts a pretrained vision-language-action policy to a new robot. It uses a small number of target rollouts to identify what the policy is struggling with, retrieves relevant successful source data, and retargets those examples offline using the target robot's geometry. The resulting examples train a LoRA adapter. The current common benchmark implements this loop as `our_full` for **Franka Panda → fixed-body GR1 with Robotiq85** on the LIBERO-Goal plate-pushing task. All supervised action labels come from Panda records or geometric transformations of those records. GR1 rollouts supply adaptation diagnostics. [Method registry][registry] · [Adaptation loop][adapt]

The repository also contains the earlier five-stage **Can** implementation and two stages of **Panda → UR5e plate pushing**. These runs establish how the project evolved and use different supervision and evaluation protocols. The code and result links in this document refer to repository revision [`5ecb9b4`][revision]. [Comparison with existing methods][comparison] · [Unified evaluation and reproduction][evaluation]

## Implemented paths

| Path | Task and robots | What trains the target policy | Where target execution is used |
| --- | --- | --- | --- |
| Five-stage state-based MVP | Pick, lift, transport, and place a can in a bin. Panda → UR5e in robosuite `PickPlaceCan`. | Successful target simulator teacher rollouts generated from Panda grasp/lift summaries and a target controller. | Teacher collection, learned-policy evaluation, and bounded teacher recollection after diagnosis. |
| UR5e source-only VLA pilot | Push the plate to the front of the stove. Panda → UR5e with Robotiq85 in LIBERO-Goal. | Statically simulated target RGB/proprioception paired with Panda-derived Cartesian action chunks. | Closed-loop target execution is reserved for evaluation. |
| UR5e VLA feedback prototype | Same plate task and UR5e. | Original source-derived data plus corrective windows from additional source episodes. | Two designated UR5e development starts inform interventions and checkpoint selection. Two reserved starts assess the selected checkpoint. |
| Fixed-GR1 common benchmark | Same plate task. Panda → fixed-body GR1 right arm with Robotiq85. | Shared Panda source pool, method-specific selection and offline label generation, and a common LoRA trainer. | A method-specific budget of autonomous adaptation episodes, followed by a disjoint evaluation bank after checkpoints are frozen. |

[Can technical report][can-report] · [UR5e source-only report][ur5-pilot] · [UR5e feedback report][ur5-feedback] · [Fixed-GR1 benchmark design][benchmark]

## Fixed-GR1 implementation

```mermaid
flowchart LR
    S[Successful Panda records] --> P[Static GR1 IK, rendering, and action labels]
    P --> L[SmolVLA LoRA updates]
    L --> A[Counted GR1 adaptation rollout]
    A --> D[Contact and goal diagnostics]
    D --> R[Retrieve Panda segments and correct contact geometry]
    S --> R
    R --> P
    L --> F[Freeze checkpoints at requested budgets]
    F --> E[Evaluate on sealed GR1 starts]
```

### 1. Define the task, embodiment, and policy interface

- **Task and source data.** The instruction is “Push the plate to the front of the stove.” The benchmark asserts that the pinned LIBERO-Goal HDF5 contains 50 recorded Panda demonstrations with positive terminal reward. The file supplies simulator states and MJCF, end-effector and gripper observations, RGB, and 7D Cartesian actions. Its demonstrations form the candidate pool for every method. A positive recorded reward indicates success of the demonstration. The earlier UR5e pilot separately measured closed-loop competence of the pretrained Panda policy. [Source pool and HDF5 checks][data] · [Published protocol and data hash][protocol] · [Source-policy trial][ur5-pilot]
- **Target model.** The code derives MJCF from the installed robosuite 1.5.2 GR1 model. It bakes the configured non-right-arm joint transforms into the model, removes those joints and their actuators, and preserves the native seven-joint right arm and its limits. The target uses a Robotiq85 gripper, a base position of `[-0.53, 0.23, 0.95]` m, and torso pitch of `0.45` rad. A guard checks that the fixed bodies' position and quaternion components drift by at most `1e-8` during task control. The experiment exercises tabletop manipulation with a welded body. Balance, locomotion, and dexterous-hand control are outside its scope. [GR1 model generation and drift guard][gr1] · [Static FK test][fk-test]
- **Calibration.** The code matches the GR1 TCP to the first pose of Panda `demo_5` offline and records a single calibration for the external and wrist cameras, the initial arm and gripper state, and the orientation convention. It reuses that calibration for target rendering and task resets. The 8D policy state comprises 3D TCP position, a 3D orientation vector in the source convention, and two gripper values. With a multi-joint target gripper the last two values encode signed half-distance between finger pads, clipped to 4 cm. [Calibration and reset][bank] · [TCP and state conversions][geometry]
- **Policy I/O.** The model starts from `lerobot/smolvla_libero@a24f1f380461b665158d52acd140152c79e8b36d`. The policy reads live external and wrist RGB, the instruction, and the 8D proprioceptive state. The wrapper renders 256 × 256 RGB, rotates both images by 180°, and uses the saved policy preprocessing and state/action normalizers. The controller receives 7D relative Cartesian commands (three translation values, three rotation values, and one gripper command) at 20 Hz. A prediction produces a chunk of 50 actions using ten flow-integration steps. The controller executes its first five, then replans. Simulator plate and goal poses and contact forces are available to diagnostics and are outside the policy's observation vector. [Shared input and output contract][input] · [Closed-loop policy execution][rollout]

### 2. Build the initial source-derived training set at K = 0

`SourcePool.inspect` restores four evenly spaced poses from each source episode. At each pose, it copies the recorded task scene into the target model and solves target-arm IK for the Panda gripper site's position and orientation. IK uses a damped least-squares Jacobian, per-step joint increments clipped to 0.18 rad, and native position limits with 0.002 rad margin. Feasible probes end below 15 mm position residual and 0.15 rad orientation residual and pass the static arm/environment penetration check. The GR1 path allows 160 iterations. The feasible selector chooses the shortest eligible recording first and then greedily maximizes the minimum initial plate-position distance to already selected episodes. The configured goal is three source episodes, bounded by feasibility. The published GR1 smoke source pool had **one eligible episode out of 50**, `demo_5`, which provided 45 initial anchors for the full method. [Source selection and probes][data] · [IK and penetration check][geometry] · [Measured source pool][smoke-pool] · [Smoke metrics][smoke-metrics]

`SourcePool.generate` restores the source model and copies recorded non-robot body and joint poses into the target scene. It then runs IK at each source frame with successive target-arm poses providing warm starts. At valid even-indexed frames in each selected interval, it renders both target cameras and stores the canonical target state. This is static synthesis with forward kinematics: objects follow their source records and the GR1 gripper geometry stays at its calibrated initialization during generation. Each anchor records its source demonstration, source frame, generation mode, and any adaptation episode that prompted it. [Static data generation][data] · [Scene copying and calibration][geometry]

In the initial `legacy` conversion, the first translation label at each anchor receives a clipped residual TCP correction. The rest of the chunk uses recorded source Cartesian actions. The common generator yields arrays of shape `[N, 2, 256, 256, 3]` for images, `[N, 8]` for state, `[N, 50, 7]` for action, and `[N, 50]` for the invalid/padding mask. Chunk positions outside the source episode or with invalid required poses are masked. Retrieval bounds determine which frames can become anchors, and their future labels can extend beyond the selected interval within the same episode. Fewer than 20 retained anchors makes a generated batch unavailable. The tests inspect the generator for calls to task physics stepping. [Synthesis and label masks][data] · [Protocol tests][protocol-tests]

### 3. Diagnose the current target policy on a counted adaptation start

At interaction `k`, the current checkpoint runs from adaptation state `k - 1`. The rollout ledger charges the episode immediately before the first physical `env.step`; an interrupted episode therefore still consumes budget if execution started. The trace records pose and goal error, grasp-tool/plate contact fraction and normal force, minimum surface distance and gap vector, direction alignment, plate response to commands, TCP tracking error, joint-limit margins, and arm/environment collisions. Goal success follows the native LIBERO predicate with a stability requirement of 20 consecutive control steps. [Target telemetry and success][rollout] · [Ledger and feedback gate][registry]

`diagnose` summarizes failed episodes when available and applies ordered rules. Examples include insufficient contact for contact fraction below 3% and mean near-surface gap above 3 mm, misaligned pushing below 0.45 direction cosine, and contact with weak response for contact fraction above 5% and response gain below 0.15. A remaining rule flags stalling when progress in the final window is below 5 mm. These are descriptive hypotheses. For `our_full`, the feedback values used by the intervention include the remaining planar goal vector, closest-surface vector, and plate response gain. The recorded commands remain trace evidence. The action targets come from the subsequent offline Panda data conversion. [Contact aggregation and diagnosis rules][diagnostics] · [Feedback call sites][adapt]

### 4. Retrieve successful Panda segments and correct contact geometry

For each unused source episode, the code finds an approximate pushing window from frames where the planar plate displacement per frame exceeds 0.3 mm. It expands the window around motion and uses the early end-effector position to estimate which side of the plate the source approached. Given the normalized remaining GR1 goal vector, the implemented ranking is

```text
score = 2 * alignment + 3 * displacement_m + 2 * rear_approach
        + 0.002 * contact_window_steps - 0.001 * episode_steps
```

`alignment` is the dot product between the Panda plate motion direction and the GR1 goal direction. `rear_approach` is the negative projection of the source end-effector-minus-plate planar vector onto that goal direction. Candidates are processed in score order with deterministic ties. The full method requests up to two unused segments per iteration and checks their corrected geometry. The smoke run found one additional segment, `demo_32` frames `[28, 115)`, retained 31 new anchors, and selected a zero offset for that segment. An enabled correction stage can therefore leave the chosen TCP offset unchanged. [Source motion features and offset objective][offset] · [Ranking and window extraction][data] · [Measured GR1 feedback record][smoke-feedback]

The correction tests a finite set of approach-direction, lateral, and vertical offsets, including zero and an offset derived from the observed near-contact gap. The search is bounded by 2 cm in position and 1 cm vertically. For each candidate, the code tests three poses within the source push window. It scores signed finger-pad/plate distance relative to a 1 mm gap, excess penetration beyond 3 mm, IK position residual, offset magnitude, and unintended arm contacts. Among feasible candidates it selects the smallest cost. Across the source sequence a blending window brings the chosen offset in and out near contact before the full-frame IK and rendering pass. This correction optimizes a static contact proxy. The collision filter checks penetrations between named arm and environment geometries and does not certify every self-collision, contact force, or pushing outcome. [Bounded search and blending][offset] · [Full-frame filter][data]

The corrected mode recomputes the translational and rotational labels from solved target poses. The lookahead `L = clip(round(1 / response_gain), 2, 5)` falls back to a gain of 0.25 when the measurement is missing or invalid. For each source time `t`, let `j = min(t + L, episode_length - 1)`. The translation is `clip((p[j] - p[t]) / 0.05, -1, 1)`; the rotation is `clip(rotvec(R[j] @ R[t].T) / 0.5, -1, 1)`. The source gripper command is retained. The validity mask checks both the current pose and the lookahead endpoint. These labels are a heuristic approximation of the OSC commands, with no learned or calibrated inverse dynamics. If the fixed feasibility checks yield too little new data, the method logs the shortfall and uses existing data for the scheduled update. [Action construction and mask][data] · [Fallback and feedback provenance][adapt]

### 5. Continue LoRA and freeze checkpoints for evaluation

Only 334,592 LoRA parameters are trainable. The common implementation uses rank 8 and alpha 16 on the action-expert query/value projections and the action input/output projections. It runs the native SmolVLA flow-matching objective with the per-action mask, AdamW at `1e-4`, batch size 4, gradient clipping at 1, and bfloat16 execution. The standard benchmark schedules 100 optimizer updates at K = 0 and 100 after each usable adaptation rollout. Updates count minibatches, so the number of passes over each example depends on sampling. When the full method adds a batch, each update samples two prior and two new anchors with replacement. Without an addition it samples uniformly from the current dataset. The benchmark carries forward adapter weights and the available AdamW state, seeds sampling by training seed and update round, and saves adapter, optimizer, and RNG records. [LoRA configuration and shared model][input] · [Common benchmark trainer][training] · [Full configuration][full-config]

The supervisor first prepares and fingerprints the protocol, then runs adaptation and records the last scheduled weights at each requested budget, then evaluates the frozen checkpoints. The GR1 benchmark has a zero development-rollout budget. Its adaptation API accepts only adaptation-role feedback, and its evaluator takes no part in source choice or model selection. Raw runs preserve feedback provenance, intermediate data, optimizer state, and traces. The result export publishes the common metrics and physical interaction ledger. [Supervisor and sealing][supervisor] · [Evaluation implementation][evaluator] · [Results and provenance][smoke]

## Earlier implementations and evidence

### Five-stage Can baseline

| Stage | Actual implementation |
| --- | --- |
| 1. Data selection | Validates episode consistency in robomimic Can / PH / v1.5 low-dimensional HDF5 (200 human-operated robot demonstrations). The metadata selector chooses a short coherent example and greedily seeks spread in initial can positions. The optional full branch ranks actual human clips using ordered frames and CLIP. [Stage 1][stage1] |
| 2. Task understanding | Bootstrap/fast validate the provided `can → inside → bin` task seed. The human-video branch samples frames for Qwen2.5-VL-3B-Instruct, preserves raw output, and validates the task schema and supported simulator label mapping. Mass, friction, and visual contact remain unknown unless supplied by appropriate evidence. The archived full run reached `requires_human_video`; the recorded experiments supply no real-clip validation. [Stage 2][stage2] · [Full run][can-full] |
| 3. Target teachers | Finds the closest EEF-to-can pose during positive source gripper commands (or uses the nearest pose if unavailable), then transfers the EEF-minus-can offset and maximum source lift. Target calibration clips XY to ±2.5 cm and Z to −1.5 to +4 cm and bounds lift clearance. A hand-written feedback controller runs approach, grasp, close, lift, transport, lower, open, and retreat in the UR5e simulator. Target OSC holds the initial grip orientation. Origin labels distinguish source-grounded teachers, independent scripted fallback, scripted Panda, and dataset replay. [Stage 3][stage3] |
| 4. Behavior cloning | Fits a 26D-to-4D MLP with two 128-unit ReLU layers on successful executed target teachers. Inputs include privileged EEF, object, goal, and grasp state plus an online phase tracker. Feature normalization is fitted on training data; the loss combines XYZ MSE with gripper BCE. The teacher and policy both use a named 4D-to-7D OSC adapter. Evaluation reloads the checkpoint in a separate process and rejects overlapping training/evaluation seeds. [Stage 4][stage4] |
| 5. Failure analysis | Uses saved simulator traces to label symptoms such as failure to lift, loss of grasp, and placement timeout. It runs one bounded collection and retraining pass with fresh teacher seeds and reuses the original held-out evaluation seeds for the paired report. The legacy `unreachable_waypoint` label identifies a timed-out waypoint. Kinematic infeasibility would require separate evidence. [Stage 5][stage5] |

Bootstrap executed 3/3 source-retargeted teachers and changed learned success from **0/3 to 1/3** after adding two teachers. Fast executed 10/10 source-retargeted teachers, trained on 1,620 samples with 2,000 updates, and stayed at **9/10** after adding three teachers. Mean fast final XY error increased from **8.15 to 8.46 cm**. These figures characterize privileged-state Can control with executed target supervision. [Bootstrap run][can-bootstrap] · [Fast run][can-fast]

### UR5e plate-pushing pilots

- The source-only pilot used Panda episodes `demo_5`, `demo_38`, and `demo_26` to produce 189 static training anchors and ran 100 LoRA updates. On reserved starts `demo_45` and `demo_46`, the pretrained Panda policy succeeded **1/2** and the UR5e policy succeeded **0/2 both before and after adaptation**. The UR5e mean error fell from **20.47 to 10.95 cm**. The ten-minute continuation kept those 189 anchors for 8,130 further updates and yielded **0/2** with **20.00 cm** mean error. Its optimizer started afresh from the original adapter weights. [Pilot report][ur5-pilot] · [Continuation report][ur5-extra]
- The feedback prototype reused `demo_40` and `demo_41` for development across three 100-update rounds. It ranked checkpoints by development success, breaking ties by lower mean XY error. Round 1 was selected at 200 total updates and 327 anchors. The original and selected adapters were then compared on reserved `demo_47` and `demo_48`. Success changed **0/2 → 1/2**, and mean XY error changed **24.54 → 14.38 cm**. The publicly reported no-feedback training control ran on the development pair. The reserved comparison therefore documents one successful UR5e rollout and combines changes to data selection, offline labels, and update count. [Feedback code][ur5-loop] · [Feedback results and trace index][ur5-feedback]
- Two corrections matter when reading those records. The initial VLA pilot fixed the required 180° image rotation for both learning and inference. The first feedback attempt omitted some invalid lookahead endpoints from the mask. The reported feedback trials use the corrected processing. The fixed-GR1 generator applies future-action validity checks across the common method interface. [Image correction][image-fix] · [Action-mask correction][mask-fix] · [GR1 generator][data]

The published fixed-GR1 result is a completed execution smoke test. The larger independent-start evaluation and evidence for broader robot, task, or physical-world transfer remain open in the reviewed record. [Execution record][experiment-record] · [Unified evaluation][evaluation]

[revision]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/commit/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf
[comparison]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/main/docs/02-comparison-with-existing-methods.md
[evaluation]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/main/docs/03-unified-evaluation.md
[benchmark]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/benchmark/README.md
[experiment-record]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/benchmark/EXPERIMENTS.md
[registry]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/core.py#L38-L120
[adapt]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/experiment.py#L23-L131
[data]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/data.py#L53-L198
[gr1]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/gr1.py#L20-L148
[fk-test]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/tests/test_benchmark_gr1.py
[bank]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/environment.py#L19-L116
[rollout]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/environment.py#L119-L194
[geometry]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/scripts/vla_pilot_processing.py#L49-L168
[input]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/scripts/vla_pilot_learning.py#L13-L70
[diagnostics]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/scripts/vla_feedback_rollouts.py
[offset]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/scripts/vla_feedback_processing.py#L48-L116
[training]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/learning.py
[full-config]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/configs/benchmark/full.json
[supervisor]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/__main__.py
[evaluator]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/evaluation.py
[protocol-tests]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/tests/test_benchmark_protocol.py
[smoke]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/README.md
[protocol]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/protocol.json
[smoke-pool]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/source_pool.json
[smoke-metrics]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/metrics.csv
[smoke-feedback]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/provenance/seed_0/our_full/feedback_01.json
[can-report]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/reports/english_technical_report_20261106/Cross_Robot_Real2Sim_Technical_Report.pdf
[stage1]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/1_Data%20Selection/METHODS.md
[stage2]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/2_Task%20Understanding/METHODS.md
[stage3]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/3_Cross-Robot-Retargeting/METHODS.md
[stage4]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/4_Policy%20Learning/METHODS.md
[stage5]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/5_Failure%20Analysis/METHODS.md
[can-bootstrap]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/bootstrap_20261105T181834Z/FINAL_REPORT.md
[can-fast]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/fast_20261105T182127Z/FINAL_REPORT.md
[can-full]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/full_20261105T182257Z/FINAL_REPORT.md
[ur5-pilot]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/vla_minimal_20261113T185314Z/README.md
[ur5-extra]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/vla_extra10m_20261113T193618Z/README.md
[ur5-feedback]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/vla_feedback_20261113T195522Z/README.md
[ur5-loop]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/scripts/run_vla_feedback.py
[image-fix]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/vla_minimal_20261113T185314Z/INPUT_CONTRACT_CORRECTION.md
[mask-fix]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/vla_feedback_20261113T195522Z/INPUT_CONTRACT_CORRECTION.md
