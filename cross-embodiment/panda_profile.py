#!/usr/bin/env python3
"""Profile the local task-trained SmolVLA on independent, native Panda starts."""
import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import random
import time

from run_storage import checked_output

TASK = "push_the_plate_to_the_front_of_the_stove"
SOURCE_SEED_BASE = 4172065
POLICY_SEED_BASE = 6172065
HORIZON = 220
CONTROL_HZ = 20
HOLD_STEPS = 20
CAMERAS = ("agentview", "robot0_eye_in_hand")
CHUNK_STEPS = 5


def reserve_output(path):
    run = checked_output(os.environ["CROSS_EMBODIMENT_RUN_DIR"])
    path = checked_output(path)
    if run not in path.parents:
        raise RuntimeError(f"Expected Panda output beneath the current run: {path}")
    if not path.exists():
        path.mkdir()
    if any(path.iterdir()):
        raise RuntimeError(f"Expected empty Panda output directory: {path}")
    return path


def dump(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def event(path, **data):
    line = json.dumps(data, allow_nan=False)
    with path.open("a") as log:
        log.write(line + "\n")
        log.flush()
        os.fsync(log.fileno())
    print(line, flush=True)


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def episode(env, policy, contract, reset_seed, policy_seed):
    import numpy as np
    import torch
    from vla_pilot_processing import canonical_state, raw_target

    wall_start = time.perf_counter()
    random.seed(reset_seed)
    np.random.seed(reset_seed)
    env.seed(reset_seed)
    env.reset()
    model, data = raw_target(env)
    robot = env.robots[0]
    robot.controller.update(force=True)
    robot.controller.update_initial_joints(data.qpos[robot._ref_joint_pos_indexes].copy())
    robot.controller.reset_goal()
    robot.gripper.current_action = np.array([1.0, -1.0])
    policy.reset()
    torch.manual_seed(policy_seed)
    if env.check_success():
        raise RuntimeError(f"Native Panda reset {reset_seed} starts in a successful state")

    reset_seconds = time.perf_counter() - wall_start
    native_hold = 0
    ever_success = False
    steps = 0
    queries = 0
    inference_seconds = 0.0
    render_seconds = 0.0
    physics_seconds = 0.0
    queue = deque()
    plate = model.body("plate_1_main").id
    goal = model.site("main_table_stove_front_region").id
    initial_xy = data.xpos[plate, :2].copy()
    start_sim_time = float(data.time)
    torch.cuda.reset_peak_memory_stats()

    for _ in range(HORIZON):
        if not queue:
            render_start = time.perf_counter()
            images = np.stack([
                env.sim.render(width=256, height=256, camera_name=camera) for camera in CAMERAS
            ])
            state = canonical_state(env)
            render_seconds += time.perf_counter() - render_start
            inference_start = time.perf_counter()
            batch = contract.batch(images[None], state[None])
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                chunk = policy.predict_action_chunk(batch)
            actions = contract.decode(chunk)[0, :CHUNK_STEPS]
            torch.cuda.synchronize()
            inference_seconds += time.perf_counter() - inference_start
            if actions.shape != (CHUNK_STEPS, 7) or not np.isfinite(actions).all():
                raise RuntimeError(f"Invalid source action chunk {actions.shape}")
            queue.extend(actions)
            queries += 1

        action = np.clip(queue.popleft(), -1.0, 1.0)
        physics_start = time.perf_counter()
        env.step(action)
        physics_seconds += time.perf_counter() - physics_start
        steps += 1
        native_success = bool(env.check_success())
        ever_success = ever_success or native_success
        native_hold = native_hold + 1 if native_success else 0
        if native_hold >= HOLD_STEPS:
            break

    elapsed = time.perf_counter() - wall_start
    simulated = float(data.time) - start_sim_time
    return {
        "reset_seed": reset_seed,
        "policy_seed": policy_seed,
        "success": native_hold >= HOLD_STEPS,
        "native_predicate_ever": ever_success,
        "native_predicate_at_end": bool(env.check_success()),
        "consecutive_success_steps": native_hold,
        "steps": steps,
        "policy_queries": queries,
        "initial_plate_xy_m": initial_xy.tolist(),
        "final_goal_error_m": float(np.linalg.norm(data.xpos[plate, :2] - data.site_xpos[goal, :2])),
        "simulated_seconds": simulated,
        "wall_seconds": elapsed,
        "real_time_factor": simulated / elapsed,
        "reset_wall_seconds": reset_seconds,
        "camera_and_state_wall_seconds": render_seconds,
        "inference_wall_seconds": inference_seconds,
        "env_step_wall_seconds": physics_seconds,
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=Path.cwd() / "source", type=Path)
    parser.add_argument("--episodes", type=int, default=4)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    destination = reserve_output(args.output_dir)
    ledger = destination / "source_episodes.jsonl"
    if not os.environ.get("LIBERO_CONFIG_PATH"):
        os.environ["LIBERO_CONFIG_PATH"] = str(destination / "libero-config")

    wall = time.perf_counter()
    from cross_robot_real2sim.benchmark.core import bootstrap
    bootstrap()
    import torch
    from vla_pilot_common import MATERIALS, make_env
    from vla_pilot_learning import InputContract, load_model

    checkpoint = MATERIALS / "model/model.safetensors"
    metadata = {
        "role": "source_validation",
        "source_robot": "Franka Panda",
        "task": TASK,
        "environment": "native LIBERO-Goal Panda seeded placements",
        "control_hz": CONTROL_HZ,
        "horizon": HORIZON,
        "native_success_hold_steps": HOLD_STEPS,
        "actions_per_query": CHUNK_STEPS,
        "denoising_steps": 10,
        "camera_names": CAMERAS,
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": checkpoint_digest(checkpoint),
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "reset_seeds": list(range(SOURCE_SEED_BASE, SOURCE_SEED_BASE + args.episodes)),
        "policy_seeds": list(range(POLICY_SEED_BASE, POLICY_SEED_BASE + args.episodes)),
        "learning_data": False,
    }
    dump(destination / "profile.json", metadata)
    started = time.perf_counter()
    policy = load_model()
    contract = InputContract(policy)
    torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    env = make_env("Panda", size=256)
    environment_setup_seconds = time.perf_counter() - started
    rows = []
    try:
        if env.env.control_freq != CONTROL_HZ:
            raise RuntimeError(f"Unexpected source control rate: {env.env.control_freq}")
        for reset_seed, policy_seed in zip(metadata["reset_seeds"], metadata["policy_seeds"]):
            event(ledger, event="source_episode_started", reset_seed=reset_seed, policy_seed=policy_seed)
            try:
                row = episode(env, policy, contract, reset_seed, policy_seed)
            except Exception as error:
                event(ledger, event="source_episode_error", reset_seed=reset_seed, error=repr(error))
                raise
            rows.append(row)
            event(ledger, event="source_episode_finished", **row)
            successes = sum(result["success"] for result in rows)
            gate_applicable = args.episodes == 20 and len(rows) == 20
            dump(destination / "results.json", {
                "planned_episodes": args.episodes,
                "completed_episodes": len(rows),
                "successes": successes,
                "attachment_gate_16_of_20": successes >= 16 if gate_applicable else None,
                "model_load_wall_seconds": model_load_seconds,
                "environment_setup_wall_seconds": environment_setup_seconds,
                "total_wall_seconds_so_far": time.perf_counter() - wall,
                "episodes": rows,
            })
    finally:
        env.close()


if __name__ == "__main__":
    main()
