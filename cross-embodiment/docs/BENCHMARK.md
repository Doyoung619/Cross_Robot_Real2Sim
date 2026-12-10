# Benchmark protocol

## Common bowl-on-plate interface

The task is LIBERO-Goal `put_the_bowl_on_the_plate` with the prompt `put the bowl on the plate`. The shared SmolVLA checkpoint uses two 256 × 256 RGB views, an eight-component Panda-style state, and fixed task-language tokens. The state combines TCP position, axis-angle orientation, and two gripper readings. Policy inference predicts a 50-action chunk with ten flow steps and executes the first five actions before refreshing the observations.

Panda and GR1 use a 20 Hz OSC pose interface with six normalized Cartesian commands and one gripper command. GR1 uses its native seven right-arm joints and the Robotiq85. Its torso, legs, head, and left arm are fixed. The simulator checks the native LIBERO task predicate after each control interval. Success requires 20 consecutive positive steps within the 300-step horizon.

The Panda screen uses 20 validation scenes and must reach 16 successes. The source response fit uses five of the six default calibration episodes and measures fit error on the sixth. ECG collects its eligible source windows from successful source calibration episodes. The DCC/ECC runner obtains its source dynamics data through an independent Panda random rollout collection.

## Methods

| Method ID | Adapter and data consumption |
| --- | --- |
| `static_ours` | Executes the nominal frozen SmolVLA actions. GR1 adaptation cost is zero. |
| `ours_diag` | Learns independent gain and offset corrections for the six motion axes. |
| `ours_affine` | Learns a full affine correction for the six motion axes. |
| `ours_memory` | Adds the previous measured TCP response to the affine features. |
| `ours_posture` | Conditions the affine response on the measured right-arm joint posture. |
| `ecg_smolvla` | Fits an embodiment classifier to successful source and target windows. Uses its action gradient during the frozen VLA's flow inference. |
| `dcc_smolvla` | Learns state and command maps with a frozen Panda forward dynamics model and alternating adversarial and cycle objectives. |
| `ecc_smolvla` | Learns the maps with frozen Gaussian inverse dynamics models, state cycles, and directed effect KL objectives. |

The Ours methods fit only the residual around the Panda response model. The fit uses measured motion transitions from the method's own GR1 adaptation trials and commits the update after each episode. The controller solves a bounded correction for the Cartesian action to match the source response, with a regularizer on deviation from the nominal action. The seventh action remains the nominal gripper command. During evaluation, the committed model is reloaded as a frozen controller.

ECG uses 50 consecutive executed actions per window and takes windows every five actions. Its noise-conditioned classifier estimates the density ratio in normalized SmolVLA action coordinates. Guidance caps the change at 20% of the nominal velocity norm. Classifier checkpoints list the successful target episode IDs. The runner emits `insufficient_data` when it lacks eligible complete windows. [ECG reference](https://arxiv.org/html/2610.22576v1)

DCC and ECC share uniformly sampled random GR1 OSC trajectories. The collection is executed once and both methods are charged its full prefix. The learned state maps take the normalized TCP pose and the previous measured displacement and rotation, for 12 components. The command maps operate on six Cartesian components in the target OSC range. GR1 observations go to the Panda-side state interface before invoking SmolVLA. The translated action goes back to GR1. Both methods pass through the RGB views and gripper channels. The learners use proprioception and executed commands.

DCC first fits the forward model by L1 error on Panda triples and freezes it. The state phase combines a least-squares discriminator with the discrepancy between the predicted next Panda state and the translated following GR1 state. The action phase combines bidirectional action cycles, action discriminators, and that same dynamics cycle. The morphology reference uses action-only maps; this port applies them to the matched six-axis OSC channel. [DCC paper](https://arxiv.org/abs/2012.09811) · [Pinned morphology implementation](https://github.com/sjtuzq/Cycle_Dynamics/tree/994eaeeaaf3d29e0da46b1ae4a6228158a2bdcf3/cross_morphology/cycle_transfer)

ECC fits diagonal-Gaussian inverse dynamics models on each robot using reparameterized L1 samples. It freezes them and alternates the adversarial state-cycle update with the effect update. The latter minimizes `KL(inverse dynamics ‖ action map)` in both directions. At evaluation, the command map samples with an episode-local random stream. DCC and ECC are SmolVLA adaptations using fresh fits at each K and the small MLP architecture in `bowl_cycles.py`. [ECC paper](https://arxiv.org/html/2403.02018v1)

## Pairing, budgets, and timing

- **Sealed scenes.** The bank copies Panda scene object states to GR1 by identity, aligns the camera and TCP frames, and checks static feasibility. The adaptation and evaluation banks have distinct scenes and deterministic seeds. Each eligible method tests the same held-out scene hashes at a given budget.
- **Budget K.** K counts reserved physical GR1 adaptation attempts. The documented sweep uses `0, 10, …, 100`. Successful and unsuccessful exploration can contribute measured motion to Ours, DCC, and ECC. ECG uses its successful windows. DCC and ECC require target data before fitting.
- **Frozen validation.** Each checkpoint uses only the adaptation prefix available at its K. The runner evaluates that checkpoint on paired scenes. Supplemental validation adds trials to the same frozen K checkpoint. Its per-episode noise stream stays independent of batch scheduling.
- **Simulator interruption.** The runner detects discontinuities in simulated control time and retains the paid attempt. Valid pre-interruption intervals can contribute to fitting. Track the invalid-attempt fields alongside adaptation steps.
- **Acceleration.** The GPU receives batches of independent policy queries while each environment executes five actions per chunk. The runtime probe compares the rendered pixels and trajectories with the redundant camera rendering disabled, then measures single versus batched output differences and throughput. See the actual run's selected batch size and timing before comparing wall-clock costs.

## Read the outputs

| Output | Interpretation |
| --- | --- |
| `exitcode`, `stdout.log`, `stderr.log` | Process termination and diagnostics |
| `protocol.json`, `states/` | Configuration, seeds, initial states and state hashes |
| `rollouts.jsonl` | Started and terminal episode events, role, method, phase, success, physical steps, simulator time, and wall time |
| `adaptation/…/trajectory.npz` | Executed actions, TCP poses, joint postures, and simulation time samples |
| `shared/`, `ecg_training.json` | Frozen models, fit diagnostics, model digests and training episode identities |
| `metrics.json`, `completed.json` | Per-method and per-budget counts, scores, and runtime. The supplemental runner includes the added trial count and time. |
| `runtime_verification.json` | Camera/physics equivalence probe and batched inference measurements |

Report native task successes as `successes / evaluations` alongside the budget and the number of usable scenes. `mean_goal_distance_cm` is the terminal XY bowl-to-plate distance in centimetres, a continuous diagnostic. `insufficient_data` indicates a checkpoint without an eligible evaluation model. Treat it as missing success-rate data.

The separate plate pilot is exploratory. It uses a 220-step horizon, a four-scene Panda source screen, and three paired GR1 evaluation scenes at K=0 and K=1. Its STRAP-DINO comparison loads a pinned LoRA adapter from the prior reference run; the pilot charges that frozen comparator zero new GR1 adaptation attempts. [Plate protocol configuration](../first-pilot.json)
