# 3. Unified evaluation cases and how to run them

**Yes.** The fixed-GR1 benchmark runs ten methods through one target task and evaluator. Eight can continue training after K = 0, including `our_full`, CEI-inspired, STRAP-style, and FERT-inspired. Two serve as frozen references. Every method uses the same evaluation starts and scoring rule. Methods eligible for adaptation get the same series of indexed starts at the same budget. The full-horizon profiles are configured, while the published completed evidence covers the short smoke profile. [Benchmark][benchmark] · [Execution record][execution-record] · [Measured smoke export][smoke]

This document is based on repository revision [`5ecb9b4`][revision]. [Method implementation][implementation] · [Fidelity and measured comparison][comparison]

## The evaluation case

The common case is **Panda → fixed-body GR1 with a Robotiq85**, pushing a plate to the front of a stove in a MuJoCo/LIBERO-Goal tabletop scene. The GR1 right arm moves and the rest of the body is mounted in a fixed pose. The input interface is shared: the same pretrained SmolVLA weights, text instruction, external and wrist RGB, 8D TCP/gripper state, and saved preprocessing. The common 20 Hz controller consumes world-frame relative 7D Cartesian commands. A replanning step predicts 50 actions and queues five for execution. [Task definition in LIBERO][bddl] · [Target environment and controls][gr1] · [Input normalization][input] · [Shared rollout][rollout]

| Factor | Common protocol |
| --- | --- |
| Source supervision | The same pool of 50 successful Panda HDF5 demonstrations. The methods can select different subsets or intervals and generate different pseudo-labels. The label track is `A_only_action_supervision`. |
| Target interaction | K is the allowed number of physical **adaptation** episodes per method and per training seed. The ledger records actual K separately. Methods that train after K = 0 receive the same indexed starts. Frozen references keep actual K = 0. |
| Model checkpoint | Last scheduled weights at each allowed K. Standard profiles schedule 100 initial updates and 100 after each usable adaptation episode for continuing methods. |
| Final cases | Same sealed bank of native BDDL placements with the same initial GR1 pose, calibration, controller reset, and inference seed by training seed and case index. |
| Primary success | `On(plate_1, main_table_stove_front_region)` at 20 consecutive control steps (1 second at 20 Hz). A rollout can end as soon as it achieves the hold. |
| Other metrics | Final native predicate, ever-success, final planar plate-to-goal distance, plate displacement, contact, TCP tracking error, joint-limit and collision indicators, physical steps, update count, anchor count, and wall/CUDA timings. |

[Protocol implementation][protocol-code] · [State bank and rollout code][bank] · [Result export][export]

### How starts are generated and restored

- Preparation samples native LIBERO object and fixture placements. It stores serialized simulator state plus model `body_pos`, `body_quat`, and `site_pos`. It rejects duplicate full states, plate positions within 10 μm of a stored start, starts satisfying the goal, detected static arm/environment penetration, and nonfinite values. These checks use reset-state geometry and native predicates, with zero counted target action rollouts. [State-bank construction][bank]
- Adaptation and evaluation have different seed blocks. Evaluation starts use the configured state seed plus 100,000 and the sampling attempt index. The development bank is empty in these profiles. At evaluation the environment restores both its state and scene transforms, reapplies common calibration, resets the controller, and checks that the canonical initial state matches the stored record. The policy's inference RNG is seeded by `918273 + 10000 * training_seed + state_index` before each rollout. [State restoration and seeding][bank]
- The native plate sampling region is nominally 2 cm × 2 cm in the task's BDDL coordinates. The serialized cases below give the actual world coordinates used for the smoke run. Independently drawn native starts support an in-distribution scene comparison. Generalization to new tasks, larger pose shifts, new bodies, or hardware requires additional cases. Exposure to the task during the original VLA pretraining was not audited. [Native BDDL task][bddl] · [Benchmark state protocol][benchmark]

These are the exact case IDs from the published smoke run. The fixed-GR1 pilot and full profiles generate their own 50-case evaluation bank using the same `state_seed` setting as each other. The GR1 case IDs are unrelated to the Panda demo IDs that defined the earlier UR5e starts. [Smoke adaptation bank][smoke-adapt-bank] · [Smoke evaluation bank][smoke-eval-bank] · [Pilot config][pilot-config] · [Full config][full-config]

| Role | Case ID | Simulator seed | Recorded plate world XY (m) |
| --- | --- | ---: | --- |
| Adaptation | `adaptation_0000` | 76192026 | (0.056871, −0.005868) |
| Evaluation | `evaluation_0000` | 76292026 | (0.062396, −0.006784) |
| Evaluation | `evaluation_0001` | 76292027 | (0.046691, −0.022681) |

### How the comparison prevents feedback leakage and counts interactions

1. `prepare` writes the run config, source-pool audit, and state banks. It records hashes for the configuration, relevant code, state bank files, camera calibration, generated robot XML, source data, and pretrained weights. The protocol checks the configuration, code, bank, and camera/robot files again before evaluation. The source and pretrained hashes also serve as provenance for reproducing the environment. [Preparation and hash guard][protocol-code] · [Example recorded protocol][smoke-protocol]
2. During adaptation, `rollouts.jsonl` records a `started` event immediately before the first `env.step`. Every started episode counts, even if it fails, is interrupted, or does not yield a usable trace. A separate `finished` event records physical steps and outcome. Roles distinguish adaptation, development, evaluation, and smoke. The smoke profile itself uses normal adaptation and evaluation roles. Static source replays, FK/IK, and image generation contribute zero counted interactions. [Ledger and budget enforcement][ledger-code] · [Physical rollout boundary][rollout]
3. The runner writes `TRAINING_COMPLETE.json` after processing adaptation for the requested methods and budgets, including any missing or partial method status. Final evaluation requires this marker and writes `EVALUATION_STARTED.json`. Once this exists, the adaptation entry point rejects further updates. The feedback API accepts only adaptation-role envelopes. Final observations, scores, and videos are reserved for evaluation and post-run reporting. [Training and checkpoint creation][adapt] · [Final evaluation gate][eval-code]
4. The evaluator keys its cache by recorded checkpoint digest, training/inference seed settings, the full bank metadata, horizon, and success hold. Multiple rows can reference the same trials. The raw evaluation cache and adapter files should stay together. If restoring them from archived copies, verify each adapter against `checkpoints.json` before evaluation. This revision keys on the recorded digest and loads the adapter path without independently hashing its bytes in the evaluator. [Checkpoint digest recording][checkpoint] · [Cache and checkpoint loading][eval-code]

## Available profiles and publication status

| Profile | Methods | Allowed K | Starts and compute | Verified state |
| --- | --- | --- | --- | --- |
| [`smoke`][smoke-config] | All ten available implementations | 0, 1 | 1 adaptation start, 2 evaluation starts, 20-step horizon, 2 initial + 2 updates per adaptation episode, seed 0, one-hour supervisor limit | Completed and published. Execution validation. |
| [`pilot`][pilot-config] | `pretrained`, `fixed_source_train`, `our_full` | 0, 1 | 1 adaptation start, 50 evaluation starts, 220-step horizon, 100 initial + 100 per adaptation episode, seed 0, two-hour limit | Public launch snapshot only for `benchmark_pilot_20261120T041649Z_1451454`. Its completion and metrics could not be verified from the reviewed repository. |
| [`full`][full-config] | All ten available implementations | 0, 1, 2, 4, 8, 16 | 16 adaptation starts, 50 evaluation starts, 220-step horizon, 100 initial + 100 per adaptation episode, seed 0, twelve-hour limit | Configured. Full-grid results are absent from the reviewed repository. |

All three profiles use a 20-step success hold. With a 20-step horizon, smoke success requires a full 20-step qualifying sequence from the first post-step observation. The 220-step profiles allow up to eleven seconds of action. The published smoke completed with exit code 0, 20 logical method/budget rows, 12 distinct evaluation cache keys, eight started adaptation episodes, zero development episodes, and 24 actual evaluation episodes. Each row reported **0/2** successes and **24.81 cm** mean final XY error. The 20 rows are a matrix of policies and budgets on two cases, with cache reuse. They do not represent 40 independent evaluation rollouts. [Exit record][smoke-status] · [Measured metrics][smoke-csv] · [Physical ledger][smoke-ledger] · [Pilot launch snapshot][pilot-launch]

## Run the same case and compare methods

### Prerequisites and preflight

Run these commands from the repository root on a Linux host with the tested project environment or its equivalent. The published smoke used Python 3.10, CUDA PyTorch 2.6.0+cu124, an RTX 4090, EGL, and the GR1 assets from the base robosuite 1.5.2 install. At runtime, the VLA/LIBERO scripts load the local overlays under `runs/vla_readiness_20261113/`: LeRobot 0.4.3 and its dependencies in `deps/`, robosuite 1.4.0 in `sim_deps/`, and extracted `hf_libero-0.1.3/`. Required materials in the same directory are `model/`, `backbone/`, `assets/`, and the task's `dataset/libero_goal/push_the_plate_to_the_front_of_the_stove_demo.hdf5`. The base environment also needs plotting support for report export. A fresh checkout needs these local, gitignored materials before it can execute target rollouts. [Benchmark prerequisites][benchmark] · [Pinned package archives][package-archives] · [Dependency overlay lock][overlay-lock] · [Plotting requirement][plot-deps]

The earlier `scripts/setup.sh` prepares the base environment and Can data. `scripts/prepare_vla_transfer.py` downloads the pinned model, task data and assets. The latter script handles downloads and checksums. The overlays are provisioned separately in the locations above. The smoke tests did not validate clean installation on a different host. The plate HDF5 SHA-256 is `36b4e1bced49d2f4ff6b2fce6b1596a63978e14199e2513cd0df71e127bf47a6`. [Base setup][setup] · [Material preparation code][material-prep] · [Pinned model and data digests][smoke-protocol]

```bash
# Run from the repository root using the configured project environment.
.venv/bin/python -m cross_robot_real2sim.benchmark list
nvidia-smi
tmux list-sessions

# Confirm the benchmark's local runtime inputs are present.
materials=runs/vla_readiness_20261113
for entry in model/model.safetensors backbone assets deps sim_deps hf_libero-0.1.3 \
  dataset/libero_goal/push_the_plate_to_the_front_of_the_stove_demo.hdf5
do
  test -e "$materials/$entry" || printf 'Missing %s\n' "$materials/$entry"
done
test -f .venv/lib/python3.10/site-packages/robosuite/models/assets/robots/gr1/robot.xml
```

The method list can be read without starting the simulator. The launcher's GPU lease guards other benchmark supervisors in this checkout. Check for shared GPU users and existing project jobs before launch. The suite assumes the configured CUDA/EGL device is usable. [Method CLI][protocol-code] · [Detached launcher][launcher]

### Detached launch recipes

Choose one launch at a time and use a fresh run ID. The shell script starts a tmux supervisor with the profile's deadline and uses `.venv/bin/python`. Logs and a JSON status record persist over SSH disconnection. [Launcher source][launcher] · [Supervisor and deadline handling][protocol-code]

```bash
mkdir -p runs

# All ten methods, smallest executable validation.
bash scripts/launch_cross_embodiment_benchmark.sh smoke benchmark_smoke_review
```

```bash
# Full-horizon comparison of pretrained, fixed-source LoRA, and full feedback.
bash scripts/launch_cross_embodiment_benchmark.sh pilot benchmark_pilot_review
```

```bash
# Full budget grid, restricted to the proposal and the three adapted paper baselines.
bash scripts/launch_cross_embodiment_benchmark.sh full benchmark_comparison_review \
  our_full cei_inspired strap_style fert_inspired

# Run this instead to include local controls and ablations in the same run.
# bash scripts/launch_cross_embodiment_benchmark.sh full benchmark_full_review
```

Pass method IDs as positional arguments after the run ID. For a larger evidence study, the configuration supports multiple `training_seeds`, for example `[0, 1, 2]`, with a separate row for each trained checkpoint. The supplied profiles use only seed 0. To preserve comparability, put all methods that should share a state bank in the same run. Keep one fixed data track and checkpoint schedule in that run. [Launcher arguments][launcher] · [Config validation][ledger-code] · [Adaptation seed loops][adapt]

### Confirm completion and read the table

```bash
# Use the run ID from the launch command.
run_id=benchmark_comparison_review
cat "runs/$run_id/status.json"
tail -n 40 "runs/$run_id/worker.log"

# Inspect these after the corresponding files appear.
cat "runs/$run_id/TRAINING_COMPLETE.json" "runs/$run_id/EVALUATION_FINISHED.json"
cat "results/$run_id/interaction_counts.json"
head -n 12 "results/$run_id/metrics.csv"
```

The outer supervisor log is `runs/<run_id>_supervisor.log`. The status record includes `exit_code`, timestamps, and timeout/failure state. Check `method_status.json`, actual K, `evaluation_status`, and evaluated versus requested states even when the final marker exists. A supervisor with a deadline can export a partial matrix, and missing rows or unfinished physical episodes are part of the run record. An interrupted adaptation with prior physical starts must be preserved and rerun under a fresh ID. When a run already has frozen training artifacts and evaluation was interrupted, the evaluator can continue missing episode files. Use the project's detached execution arrangement for a long continuation. [Failure and deadline handling][protocol-code] · [Evaluation resume behavior][eval-code]

```bash
# Regenerate the summary from existing artifacts without collecting new rollouts.
.venv/bin/python -m cross_robot_real2sim.benchmark report --run-dir "runs/$run_id"
.venv/bin/python scripts/analyze_cross_embodiment_benchmark.py \
  --run-dir "runs/$run_id" --output-dir "results/$run_id"
```

| Output | What to check |
| --- | --- |
| `metrics.csv`, `metrics.json` | Pair methods at the same training seed and actual K on the same completed bank. Read successes/denominator, lower and upper Wilson bounds, XY error, number of source demonstrations, anchors, optimizer updates, and cache key. |
| `protocol.json`, `states/manifest.json`, the case-bank JSONs | Compare source/model hashes, config and assets, role counts, and case identities. Original state arrays and checkpoints are kept in the raw run directory. |
| `rollouts.jsonl`, `interaction_counts.json` | Count unique started episodes by role and match their completion events. Use these counts for interaction cost. Per-row physical counts may reference reused trials. |
| `method_status.json`, `status.json`, `EVALUATION_FINISHED.json` | Check skipped methods, runtime failures, deadline, requested checkpoint rows, and completed rows. The finish marker records evaluation bookkeeping; confirm per-row completion in the metrics. |
| `provenance/`, `failure_indicators.csv`, `stage_ablations.csv` | Inspect which adaptation episode prompted changed data, what was selected, whether the method fell back to existing data, and how post-hoc symptoms vary by checkpoint. The built-in ablation export matches allowed K; check actual K before interpreting a delta. |

For a performance claim, analyze paired outcomes by start with the same training seed. The per-row Wilson interval describes the binomial uncertainty of that checkpoint on its evaluation bank. Use independent training seeds to study training variability. Track selection/retargeting and updater wall times separately from physical rollout cost. CUDA events give elapsed device-timeline measurements, with actual cache savings and equivalent uncached compute recorded separately. Torch allocation covers its own allocator. [Metric and cost export][export] · [Analysis code][analyze] · [Published symptom and ablation results][smoke-analysis]

## Earlier matched cases

| Case set | What can be compared on matching starts | Scope and primary evidence |
| --- | --- | --- |
| Can bootstrap and fast | Learned UR5e BC before and after feedback, on the same evaluation seed list within each profile. Bootstrap uses 10000–10002 and fast uses 10000–10009. | Executed target teachers, hand-coded phase features, privileged simulator state, and robosuite's native Can success. **Bootstrap 0/3 → 1/3**, **fast 9/10 → 9/10**. [Bootstrap report][can-bootstrap] · [Fast report][can-fast] |
| UR5e source-only plate pushing | Pretrained and 100-update UR5e policies on `demo_45` and `demo_46`. The initial run also includes Panda on the source scenes. | **UR5e 0/2 → 0/2**. This evaluator records the final native success predicate and logs hold length separately. [Pilot report][ur5-pilot] · [UR5e evaluator][ur5-eval] |
| UR5e plate-pushing feedback | Paired development rollouts on `demo_40` and `demo_41`. Original and development-selected adapters on reserved `demo_47` and `demo_48`. | **Reserved 0/2 → 1/2**. The no-feedback continuation was evaluated on the development pair. These episodes use UR5e and a final native-success metric, distinct from the fixed-GR1 stability-based benchmark. [Feedback report][ur5-feedback] · [Feedback evaluator][ur5-feedback-code] |

The fixed-GR1 harness is the common case for comparing the proposed feedback method with implemented alternatives. Its prepared ten-method grid, completed short smoke, and published launch-only 50-start pilot provide three different levels of evidence. A full-horizon result for the three adapted paper comparators and any official end-to-end paper reproduction remain outstanding. [Execution record][execution-record] · [Available methods][comparison]

[revision]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/commit/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf
[implementation]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/main/docs/01-method-implementation.md
[comparison]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/main/docs/02-comparison-with-existing-methods.md
[benchmark]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/benchmark/README.md
[execution-record]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/benchmark/EXPERIMENTS.md
[pilot-launch]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/benchmark/PILOT_LAUNCH.json
[smoke-config]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/configs/benchmark/smoke.json
[pilot-config]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/configs/benchmark/pilot.json
[full-config]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/configs/benchmark/full.json
[protocol-code]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/__main__.py
[ledger-code]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/core.py#L67-L120
[gr1]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/gr1.py#L20-L148
[input]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/scripts/vla_pilot_learning.py#L13-L70
[bank]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/environment.py#L19-L127
[rollout]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/environment.py#L119-L194
[checkpoint]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/experiment.py#L14-L20
[adapt]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/experiment.py
[eval-code]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/evaluation.py
[export]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/src/cross_robot_real2sim/benchmark/report.py
[launcher]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/scripts/launch_cross_embodiment_benchmark.sh
[analyze]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/scripts/analyze_cross_embodiment_benchmark.py
[setup]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/scripts/setup.sh
[material-prep]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/scripts/prepare_vla_transfer.py
[package-archives]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/reports/vla_transfer_readiness_20261113/package_archives.json
[overlay-lock]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/reports/vla_transfer_readiness_20261113/isolated-overlay.lock
[plot-deps]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/requirements-review.txt
[smoke]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/README.md
[smoke-status]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/status.json
[smoke-csv]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/metrics.csv
[smoke-ledger]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/rollouts.jsonl
[smoke-protocol]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/protocol.json
[smoke-adapt-bank]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/states/adaptation.json
[smoke-eval-bank]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/states/evaluation.json
[smoke-analysis]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/benchmark_smoke_20261119T191355Z_1340243/ANALYSIS.md
[can-bootstrap]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/bootstrap_20261105T181834Z/FINAL_REPORT.md
[can-fast]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/fast_20261105T182127Z/FINAL_REPORT.md
[ur5-pilot]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/vla_minimal_20261113T185314Z/README.md
[ur5-feedback]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/results/vla_feedback_20261113T195522Z/README.md
[ur5-eval]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/scripts/vla_pilot_evaluate.py#L65-L135
[ur5-feedback-code]: https://github.com/Doyoung619/Cross_Robot_Real2Sim/blob/5ecb9b415c06b2dcc8ab06554bbe6f59184ababf/scripts/vla_feedback_rollouts.py#L90-L160
[bddl]: https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/bddl_files/libero_goal/push_the_plate_to_the_front_of_the_stove.bddl
