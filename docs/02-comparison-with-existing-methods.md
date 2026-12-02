# 2. How the current code compares with existing approaches

The current method uses target failures in two places. A measured failure can change **which successful Panda segment is selected**, and its contact and response measurements can change **how that segment is converted into target action labels**. CEI-inspired geometry alignment, STRAP-style subtrajectory retrieval, and FERT-inspired failure retrieval run in the same fixed-GR1 harness alongside this method and local ablations. They are implementations of selected mechanisms under a common data and policy contract. The published comparison verifies execution of all ten methods in a short smoke run. Whether the proposed method improves task success at the same target rollout budget remains an open question. [Method code and availability][registry] · [Measured smoke results][smoke]

Implementation and results refer to repository revision [`5ecb9b4`][revision]. [Detailed implementation][implementation] · [Common evaluation and commands][evaluation]

## What each in-repository method changes

All learned variants start from the same SmolVLA base and train LoRA through the same image, state, action, and loss interface. They can draw supervision from the same 50 successful Panda demonstrations. Every labeled action comes from source data or its offline conversion. They share the fixed-GR1 task, controller, bank of evaluation starts, and primary success metric. Methods that continue training after K = 0 receive the same optimizer-update ceiling and use the same indexed adaptation starts. Frozen references have zero target adaptation interactions at every requested K. [Shared method definitions][registry] · [Adaptation schedule][adapt] · [Benchmark protocol][benchmark]

| Method ID | At K = 0 | What happens after a counted target rollout |
| --- | --- | --- |
| `pretrained` | Frozen SmolVLA, no LoRA fit | Reuse the original policy. |
| `random_lora` | Uniform sample of up to three successful Panda episodes, then common static conversion and LoRA | Train further on the same samples. Target rollout measurements are discarded for learning. |
| `b_feasible_lora` | Four-pose feasibility screening, then short/diverse Panda episode selection, common static conversion, and LoRA | Keep the K = 0 adapter fixed. |
| `fixed_source_train` | Same feasible initial pipeline as `our_full` | Continue LoRA on that fixed initial source set, with the same rollout opportunity and update schedule as `our_full`. |
| `selection_only` | Same feasible initial pipeline as `our_full` | Use target failure geometry to rank unused Panda recordings. Apply the initial offline conversion to selected intervals and fit on the expanded data if they pass. |
| `retarget_only` | Same feasible initial pipeline as `our_full` | Keep the original source episode identities. Generate an additional corrected set from those episodes using target diagnostics and fit on the resulting data. |
| `our_full` | Same feasible initial pipeline as the fixed-source control | Rank unused Panda segments with goal and contact geometry, check candidate offsets, rebuild Cartesian labels from target IK, and continue LoRA. |
| `cei_inspired` | Feasible episodes with static point-and-normal alignment and a one-frame action conversion | Continue LoRA on the existing geometrically aligned data. Target rollout measurements are discarded for learning. |
| `strap_style` | Synthetic target observations query a Panda embedding index for source subsequences | Use the adaptation observation sequence as a query for additional source intervals. Use the initial action conversion and shared LoRA. |
| `fert_inspired` | Same feasible initial pipeline as `our_full` | Query around the end of a failed adaptation rollout, retrieve successful Panda subsequences, and increase the training sampling weight of overlapping source chunks. A successful GR1 rollout supplies no failure query. |

[Registered methods][registry] · [Selection, retargeting, and training branches][adapt]

The closest control for the adaptation claim is `fixed_source_train` at the same actual K and training seed. This comparison holds the starting dataset and update ceiling fixed and measures the combined effect of intervention-driven data and label changes. The `selection_only` and `retarget_only` rows help localize those changes. Their retained anchor counts, effective sampling, and candidate feasibility tests can still differ. For example, selection-only requires candidates to pass the original four-pose screen, while full feedback tests feasibility under the offset search. These rows compare the implemented interventions, with those accompanying differences. [Adaptation branches and feasibility checks][adapt] · [Training sampler][training]

## Fidelity to the published methods

### CEI by Wu et al.

CEI describes each end effector with functional surface points and normals, uses directional Chamfer distance to compare the two embodiments, and aligns trajectories through differentiable forward kinematics and gradient-based optimization. It synthesizes observations by augmenting point clouds with the target embodiment and uses target joint-position actions. The paper evaluates transfer across multiple arm and end-effector morphologies in simulation and on physical robots. [CEI paper, sections III–VI][cei-paper] · [Authors' project page][cei-project]

`cei_inspired` preserves the symmetric point-and-normal matching term. In the repository, each box finger pad supplies five position/normal pairs. Given pairs `(p_i, n_i)` and `(q_j, m_j)`, it computes the matrix `||p_i - q_j||₂ - 0.01 × dot(n_i, m_j)` and sums the mean best match in each direction. On eligible even frames it uses bounded L-BFGS-B with numerical gradients to minimize that term plus TCP and joint continuity penalties. It then applies the common pose and penetration checks. RGB and proprioception come from the static simulator, and actions are one-frame Cartesian pose differences plus the source gripper command. SmolVLA/LoRA consumes these examples. This implementation tests static functional alignment under the GR1 interface. [Local distance, pad geometry, and solver][cei-code] · [Action-label construction][label-code]

This is the closest geometry-oriented alternative to `our_full`. CEI-inspired alignment uses source/target pad similarity and receives no intervention signal from rollout diagnostics. The full method searches a bounded TCP offset based on remaining goal direction and target pad/plate gaps and uses measured response to set its action lookahead. A same-setting difference could reflect the alignment objective, the label conversion, the use of target feedback, or a combination. [Geometry and feedback branches][adapt] · [Offset objective][offset]

### STRAP by Memmel et al.

STRAP uses subsequence dynamic time warping (S-DTW) to retrieve reusable subtrajectories from a prior corpus given a small target demonstration set. It uses features from pretrained vision encoders and trains a task-specific policy on the retrieved data together with the target demonstrations. The authors explore visual representations including DINOv2 and CLIP and study retrieval from multi-task corpora. [STRAP paper, sections 4–5][strap-paper] · [Authors' retrieval code][strap-code] · [Authors' policy code][strap-policy]

`strap_style` keeps the subsequence search and standard horizontal, vertical, and diagonal DTW transitions. It swaps in features from the common frozen SmolVLA vision tower. Two camera features are pooled, projected to a fixed 64D space, and concatenated with an independently normalized 8D TCP/gripper state. The K = 0 query comes from statically synthesized target observations. The K > 0 query uses available features from the whole autonomous rollout, collected on replanning steps. Matched source frame bounds receive a margin before offline conversion. The search corpus is the single-task Panda dataset, and all training goes through the common LoRA path. [Feature encoder and S-DTW][retrieval] · [Query inputs and LoRA path][adapt]

The full method ranks Panda segments by task geometry including push direction, displacement, and rear approach. STRAP-style ranks them by sequence similarity to observed visual/proprioceptive behavior. Comparing the two tests different retrieval signals, alongside the action-correction stage in `our_full`. [Geometry ranking][rank] · [Visual/state retrieval][retrieval]

### FERT in Collective Experience Learning

FERT queries with observations preceding a failed robot episode. It aligns them with segments from successful fleet experience using visual and proprioceptive embeddings and a slope-constrained form of S-DTW, then increases the probability of sampling chunks that overlap the retrieved segment. Successful executions supply fleet action supervision. The paper also describes an expert-supervised initialization, human-intervention phase, and an asynchronous collection and training system. [FERT paper, section 3.1 and appendix C][fert-paper] · [Authors' project page][fert-project]

`fert_inspired` uses the same local 72D feature representation as STRAP-style, skips successful adaptation episodes as failure queries, and uses the window ending ten control steps before the trace finishes and extending up to 90 steps before that endpoint. Feature rows are taken at replanning time. Its S-DTW path advances one or two source feature frames per query feature. It requests up to two matches in the benchmark configuration, extends each source interval by 30 frames on either side where available, multiplies old priorities by 0.88, and adds the fraction of each 50-step chunk overlapping a retrieved interval. Successful Panda intervals converted offline supply all action labels. There are no target-fleet policy updates or fleet infrastructure in this experiment. [Retrieval window and slope rule][retrieval] · [Priority updates and data sources][adapt]

Both FERT-inspired and the full method use information from target execution. FERT-inspired uses the episode outcome plus the preterminal visual and state context to select and prioritize source examples. The full method uses privileged simulator geometry and contact-response summaries to select examples and also rebuild outgoing commands. The comparison therefore holds the rollout budget and policy interface fixed while the adaptation information and intervention differ. [Rollout observations and metrics][rollout] · [Common adaptation loop][adapt]

The three official entries `cei_official`, `strap_official`, and `fert_official` are explicitly unavailable in this harness. They have no benchmark scores. Official end-to-end comparisons would require their original interfaces and data assumptions or a clearly specified additional evaluation track with matched access to such inputs. [Method registry and availability reasons][registry]

## Relation to other transfer and imitation approaches

- **robomimic and behavior cloning.** The earlier Can experiment uses robomimic data and a repository-specific MLP trained on executed UR5e teachers. The published robomimic work studies offline learning from human robot demonstrations across tasks and algorithms. The Can MLP is a useful executed-teacher reference for this project. It supplies no GR1 plate-pushing row and its privileged policy observations and teacher labels are different from the VLA protocol. [robomimic study][robomimic] · [Can baseline][can-fast]
- **MimicGen.** MimicGen adapts object-relative segments from demonstrations, executes the transformed behavior in new scenes, and accepts successful executions as training data. That execution check resolves a different problem from the fixed-GR1 source-only label construction. The latter uses offline kinematics and rendering for each synthetic label, with static geometry checks and a separately counted adaptation allowance. [MimicGen paper][mimicgen] · [Local generator][label-code]
- **Mirage.** Mirage addresses deployment-time transfer of a frozen source policy through cross-painting and state/controller alignment. Here the target's appearance is rendered offline for LoRA fitting and the learned policy receives live target images at inference. Mirage is related context and has no row in the current harness. [Mirage paper][mirage] · [Shared policy contract][input]

## What has actually been measured

### Fixed-GR1 common-interface smoke

All ten implemented methods produced rows at allowed K = 0 and K = 1 for training seed 0. Each row has **0/2** successes, a **95% Wilson interval of [0, 0.658]**, and **24.81 cm** mean final XY goal error. The 20-step horizon and 20-step success hold give a policy one second total and require the native predicate throughout all 20 sampled steps to score a success. The method table represents 20 rows and 24 actual evaluation episodes because identical checkpoints share trials. These results establish that the common pathway reaches physical execution and reports its outcomes. They cannot resolve a performance ranking. [Metrics CSV][smoke-csv] · [Interaction counts][smoke-counts] · [Smoke config][smoke-config]

| Method | Actual K at allowed K = 1 | Cumulative optimizer updates | Training anchors at K = 1 | Success |
| --- | ---: | ---: | ---: | ---: |
| `pretrained` | 0 | 0 | 0 | 0/2 |
| `random_lora` | 1 | 4 | 81 | 0/2 |
| `b_feasible_lora` | 0 | 2 | 45 | 0/2 |
| `fixed_source_train` | 1 | 4 | 45 | 0/2 |
| `selection_only` | 1 | 4 | 45 | 0/2 |
| `retarget_only` | 1 | 4 | 90 | 0/2 |
| `our_full` | 1 | 4 | 76 | 0/2 |
| `cei_inspired` | 1 | 4 | 51 | 0/2 |
| `strap_style` | 1 | 4 | 164 | 0/2 |
| `fert_inspired` | 1 | 4 | 84 | 0/2 |

In this smoke run, all methods logged zero mean plate-contact fraction across their final rollouts. The fixed-source and selection-only rows at K = 1 share an evaluation cache key because selection-only fell back to the original data. Full feedback used 76 anchors, up from 45, and shared the same observed success and mean final error. The protocol counts eligible examples and actual optimizer updates so that differences in data processing remain visible even when success ties. [Measured metrics][smoke-csv] · [Selection-only trace][selection-trace] · [Full-feedback trace][full-trace]

### Earlier experiments

| Question | Direct evidence | What the evidence supports |
| --- | --- | --- |
| Does the historical Can implementation execute and learn? | Fast Can BC reached 9/10 before and after a bounded correction. Bootstrap moved 0/3 → 1/3. | The executed-teacher, privileged-state implementation can complete the Can task in simulation. Its success rate has no corresponding GR1 comparison row. [Fast Can][can-fast] · [Bootstrap Can][can-bootstrap] |
| Does source-derived data alone help the unadapted UR5e VLA? | Same two UR5e starts, 0/2 → 0/2; mean error 20.47 → 10.95 cm after 100 updates. | A reduced mean distance on two scenes. Native success stayed at zero. [Source-only pilot][ur5-pilot] |
| Do more updates on the same data help? | Same UR5e starts and 189 anchors, 100 → 8,230 total updates; 0/2 → 0/2 and 10.95 → 20.00 cm. | This fixed time-budget continuation produced worse mean distance. Its optimizer was reinitialized from the earlier adapter weights. [Ten-minute continuation][ur5-extra] |
| Does UR5e feedback produce a successful rollout? | On reserved UR5e scenes, original 100 updates versus the development-selected 200-update checkpoint gave 0/2 → 1/2 and 24.54 → 14.38 cm. | One successful simulator rollout. The no-feedback control was evaluated on development scenes with the full three-round extra-update budget, so a compute-matched reserved comparison remains unavailable. [Feedback report][ur5-feedback] · [Checkpoint and control logic][ur5-loop] |

A test of the main claim requires full-horizon evaluation at matched actual K on shared unseen starts, with the fixed-source control, both component ablations, and the paper-inspired comparators. Each training seed needs its own result. Anchor counts, input access, actual interaction cost, and incomplete rows affect interpretation alongside success. The repository provides the full-grid configuration and a launched 50-start pilot record. Published full-horizon comparison scores remain unverified at the reviewed revision. [Execution record][execution-record] · [Full-grid config][full-config]

[revision]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/commit/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf
[implementation]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/main/docs/01-method-implementation.md
[evaluation]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/main/docs/03-unified-evaluation.md
[registry]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/core.py#L38-L78
[adapt]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/experiment.py
[benchmark]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/benchmark/README.md
[training]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/learning.py
[cei-code]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/data.py#L22-L50
[label-code]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/data.py#L121-L198
[rank]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/data.py#L96-L119
[offset]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/scripts/vla_feedback_processing.py#L81-L116
[retrieval]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/retrieval.py
[input]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/scripts/vla_pilot_learning.py#L13-L70
[rollout]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/environment.py#L119-L194
[execution-record]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/benchmark/EXPERIMENTS.md
[smoke]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/README.md
[smoke-csv]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/metrics.csv
[smoke-counts]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/interaction_counts.json
[selection-trace]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/provenance/seed_0/selection_only/feedback_01.json
[full-trace]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/provenance/seed_0/our_full/feedback_01.json
[smoke-config]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/configs/benchmark/smoke.json
[full-config]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/configs/benchmark/full.json
[can-fast]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/fast_20261105T182127Z/FINAL_REPORT.md
[can-bootstrap]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/bootstrap_20261105T181834Z/FINAL_REPORT.md
[ur5-pilot]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/vla_minimal_20261113T185314Z/README.md
[ur5-extra]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/vla_extra10m_20261113T193618Z/README.md
[ur5-feedback]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/vla_feedback_20261113T195522Z/README.md
[ur5-loop]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/scripts/run_vla_feedback.py
[cei-paper]: https://arxiv.org/html/2601.09163
[cei-project]: https://cross-embodiment-interface.github.io/
[strap-paper]: https://arxiv.org/html/2412.15182v2
[strap-code]: https://github.com/WEIRDLabUW/STRAP
[strap-policy]: https://github.com/WEIRDLabUW/robomimic_strap
[fert-paper]: https://arxiv.org/html/2610.25736
[fert-project]: https://cel-robot-learning.github.io/
[robomimic]: https://robomimic.github.io/study/
[mimicgen]: https://proceedings.mlr.press/v229/mandlekar23a.html
[mirage]: https://arxiv.org/abs/2402.19249
