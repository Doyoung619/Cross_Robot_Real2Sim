"""Native LIBERO-Goal bowl-on-plate task with the existing Panda and GR1 models."""
from collections import deque
from pathlib import Path
import random
import time

import numpy as np

TASK = "put_the_bowl_on_the_plate"
INSTRUCTION = "put the bowl on the plate"
PANDA = "Panda"
GR1 = "GR1FixedRightArm"
CAMERAS = ("agentview", "robot0_eye_in_hand")
HORIZON = 300
CONTROL_HZ = 20
HOLD_STEPS = 20
CHUNK_STEPS = 5


def make_env(robot, run_root, *, eager_camera_obs=False):
    import libero.libero as settings
    from libero.libero.envs import OffScreenRenderEnv
    from cross_robot_real2sim.benchmark import gr1
    from vla_pilot_common import MATERIALS

    settings._assets_path_cache = str(MATERIALS / "assets")
    if robot == GR1:
        gr1.GENERATED = Path(run_root) / "shared/gr1_model"
        gr1.register()
    bddl = MATERIALS / f"hf_libero-0.1.3/libero/libero/bddl_files/libero_goal/{TASK}.bddl"
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl), robots=[robot], camera_heights=256, camera_widths=256,
        control_freq=CONTROL_HZ, horizon=HORIZON, ignore_done=True, hard_reset=False,
        render_gpu_device_id=0, use_camera_obs=eager_camera_obs,
    )
    if env.env.control_freq != CONTROL_HZ:
        raise RuntimeError("Unexpected LIBERO control frequency")
    return env


def make_contract(policy):
    from vla_pilot_learning import InputContract

    contract = InputContract(policy)
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    tokens = tokenizer(
        [INSTRUCTION + "\n"], return_tensors="pt", padding="max_length",
        max_length=48, truncation=True,
    )
    contract.tokens = tokens["input_ids"].cuda()
    contract.mask = tokens["attention_mask"].bool().cuda()
    return contract


def reset_seeded(env, reset_seed):
    random.seed(reset_seed)
    np.random.seed(reset_seed)
    env.seed(reset_seed)
    # The wrapper retries RandomizationError internally. Issue a single reset
    # per reserved attempt so a failed reset stays visible to the caller.
    return env.env.reset()


def reset_controller(env):
    robot = env.robots[0]
    controller = robot.controller
    controller.update(force=True)
    controller.update_initial_joints(env.sim.data.qpos[robot._ref_joint_pos_indexes].copy())
    controller.reset_goal()
    robot.gripper.current_action = np.array([1., -1.]) if robot.gripper.current_action.size == 2 else np.array([-1.])


def install_robotiq_position_command(env):
    """Use binary jaw position goals with the native actuators and forces."""
    robot = env.robots[0]
    if type(robot.gripper).__name__ != "Robotiq85Gripper" or robot.gripper.dof != 1:
        raise RuntimeError("Expected the fixed GR1's installed one-DoF Robotiq85")

    def format_position_goal(action):
        if len(action) != 1:
            raise ValueError("Expected one signed jaw position goal")
        demand = float(action[0])
        if demand:
            robot.gripper.current_action = np.array([1. if demand > 0 else -1.])
        return robot.gripper.current_action

    robot.gripper.format_action = format_position_goal


def _frame(env, robot):
    import cv2

    cameras = ("robot0_humanoid_overview", *CAMERAS) if robot == GR1 else CAMERAS
    views = [env.sim.render(width=256, height=256, camera_name=camera)[::-1] for camera in cameras]
    return np.ascontiguousarray(cv2.hconcat(views))


def rollout(env, robot, policy, contract, policy_seed, episode_id, *,
            controller=None, video=None, horizon=HORIZON):
    """Execute a reserved VLA episode, or uniform exploration if policy is None."""
    import torch

    if policy is not None:
        policy.reset()
        torch.manual_seed(policy_seed)
    episode = rollout_steps(env, robot, policy_seed, episode_id, controller=controller, video=video,
                            horizon=horizon, exploration=policy is None)
    try:
        images, state = next(episode)
        while True:
            clock = time.monotonic()
            batch = contract.batch(images[None], state[None])
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = policy.predict_action_chunk(batch)
            chunk = contract.decode(prediction)[0, :CHUNK_STEPS]
            images, state = episode.send((chunk, time.monotonic() - clock))
    except StopIteration as finished:
        return finished.value
    finally:
        episode.close()


def rollout_steps(env, robot, policy_seed, episode_id, *,
                  controller=None, video=None, horizon=HORIZON, exploration=False):
    """Yield one observation at each policy query, keeping physics synchronous."""
    from cross_robot_real2sim.benchmark.gr1 import fixed_body_snapshot
    from vla_pilot_processing import canonical_state, raw_target

    started = time.monotonic()
    reset_controller(env)
    if env.check_success():
        raise RuntimeError("Initially solved scene is invalid")
    m, d = raw_target(env)
    bowl_id = m.body("akita_black_bowl_1_main").id
    plate_id = m.body("plate_1_main").id
    tcp = env.robots[0].eef_site_id
    initial_bowl = d.xpos[bowl_id].copy()
    last_bowl = initial_bowl.copy()
    last_plate = d.xpos[plate_id].copy()
    maximum_bowl_z = float(initial_bowl[2])
    pose = lambda: (d.site_xpos[tcp].copy(), d.site_xmat[tcp].reshape(3, 3).copy(), float(d.time))
    poses = [pose()]
    actions = []
    postures = []
    joint_ids = env.robots[0]._ref_joint_pos_indexes
    invalid_control = None
    queue = deque()
    hold = 0
    ever = False
    queries = 0
    inference_seconds = 0.0
    fixed_drift = 0.0
    correction = []
    reset_p, reset_q = fixed_body_snapshot(env)[1:] if robot == GR1 else (None, None)
    generator = np.random.default_rng(policy_seed)
    if controller is not None:
        controller.reset(env, episode_id=episode_id, policy_seed=policy_seed)
    writer = None
    if video is not None:
        import imageio.v2 as imageio

        writer = imageio.get_writer(str(video), fps=10, codec="libx264", macro_block_size=1)
    try:
        for step in range(horizon):
            if not queue:
                if exploration:
                    chunk = generator.uniform(-1.0, 1.0, size=(CHUNK_STEPS, 7))
                else:
                    images = np.stack([
                        env.sim.render(width=256, height=256, camera_name=camera) for camera in CAMERAS
                    ])
                    state = canonical_state(env)
                    if controller is not None:
                        state = controller.policy_state(state)
                    chunk, elapsed = yield images, state
                    inference_seconds += elapsed
                    queries += 1
                if chunk.shape != (CHUNK_STEPS, 7) or not np.isfinite(chunk).all():
                    raise RuntimeError("Invalid action chunk")
                queue.extend(chunk)
            nominal = np.clip(queue.popleft(), -1, 1)
            action = controller.select(env, nominal) if controller is not None else nominal
            if action.shape != (7,) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1 or action[6] != nominal[6]:
                raise RuntimeError("Command violates common bounds or changes the jaw command")
            posture = d.qpos[joint_ids].copy()
            env.step(action)
            updated = pose()
            elapsed = updated[2] - poses[-1][2]
            if not np.isclose(elapsed, 1.0 / CONTROL_HZ, rtol=0, atol=1e-7):
                invalid_control = {"reason": "simulator_control_time_discontinuity", "step_index": step,
                                   "time_before": poses[-1][2], "time_after": updated[2] if np.isfinite(updated[2]) else None}
                if controller is not None:
                    controller.reject_step()
                break
            last_bowl, last_plate = d.xpos[bowl_id].copy(), d.xpos[plate_id].copy()
            maximum_bowl_z = max(maximum_bowl_z, float(last_bowl[2]))
            actions.append(action.copy())
            postures.append(posture)
            poses.append(updated)
            if controller is not None:
                controller.observe(env, action, episode_id=episode_id)
                correction.append(float(np.linalg.norm(action[:6] - nominal[:6])))
            if robot == GR1:
                _, pos, quat = fixed_body_snapshot(env)
                fixed_drift = max(fixed_drift, float(np.abs(pos - reset_p).max()), float(np.abs(quat - reset_q).max()))
                if fixed_drift > 1e-8:
                    raise RuntimeError("Frozen GR1 body changed")
            success = bool(env.check_success())
            ever |= success
            hold = hold + 1 if success else 0
            if writer is not None and step % 2 == 0:
                writer.append_data(_frame(env, robot))
            if hold >= HOLD_STEPS:
                break
    finally:
        if writer is not None:
            writer.close()
    positions, rotations, sim_times = map(np.asarray, zip(*poses))
    wall = time.monotonic() - started
    result = {
        "success": hold >= HOLD_STEPS, "ever_native_success": ever,
        "consecutive_native_success_steps": hold, "steps": len(actions), "queries": queries,
        "attempted_control_steps": len(actions) + int(invalid_control is not None),
        "invalid_control": invalid_control,
        "wall_seconds": wall, "inference_wall_seconds": inference_seconds,
        "simulated_seconds": float(sim_times[-1] - sim_times[0]),
        "fixed_body_max_drift": fixed_drift,
        "mean_cartesian_correction": float(np.mean(correction)) if correction else 0.0,
        "bowl_lift_max_m": maximum_bowl_z - float(initial_bowl[2]),
        "final_bowl_xy_to_plate_m": float(np.linalg.norm(last_bowl[:2] - last_plate[:2])),
        "bowl_initial_xyz": initial_bowl.tolist(), "bowl_final_xyz": last_bowl.tolist(),
        "plate_final_xyz": last_plate.tolist(),
    }
    trajectories = {
        "actions": np.asarray(actions).reshape(-1, 7), "positions": positions, "rotations": rotations,
        "joint_postures": np.asarray(postures).reshape(-1, len(joint_ids)),
        "sim_times": sim_times,
    }
    return result, trajectories
