"""The benchmark environment as a method sees it (spec §5 observations, §6 actions).

`BenchEnv(task, robot)` gives the same observation dictionary and the same 7-D action on every
robot (panda, ur5e, gr1_fixed):

- `eef_pos` is the gripper tip (grip site), `eef_quat` the orientation in the Panda's convention.
  On the Panda both equal robosuite's `robot0_eef_pos` / `robot0_eef_quat`, so they match the
  released demos. A Robotiq gripper's tip frame is the Panda's turned 180 degrees about the
  approach axis (`kinematics.FLIP_Z`); that turn is undone so the same orientation means the same
  hand pose on every robot.
- `gripper_qpos` is two finger openings scaled to [0, 1], 1 = fully open, 0 = closed on nothing, on
  every gripper (Robotiq: the mean of its two sides in both slots).
- Images are upright (robosuite renders upside down) and 256x256.
- The wrist camera of every robot is put at the Panda's pose relative to the gripper tip, so
  wrist images are comparable (WRIST_CAMERA_IN_GRIP, spec §5 [freeze]).
"""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from . import banks, kinematics as kin, runtime as rt

IMAGE_SIZE = 256
HORIZON = 300  # control steps (15 s), spec §10
HOLD_STEPS = 20  # held success: goal true for 20 consecutive steps (1 s), spec §10
OBS_KEYS = ("agentview_rgb", "wrist_rgb", "eef_pos", "eef_quat", "gripper_qpos", "joint_pos",
            "joint_vel", "instruction", "robot")
WRIST_CAMERA = "robot0_eye_in_hand"
# Panda wrist camera in the Panda grip-site frame (measured, robosuite 1.4.0): 9.7 cm behind the tip,
# 5 cm to the side, looking along the fingers.
WRIST_CAMERA_IN_GRIP = (np.array([0.0, 0.05, -0.097]), np.diag([-1.0, 1.0, -1.0]))
# Panda hand body (robosuite's eef_quat frame) in the Panda grip-site frame: +90 degrees about z.
HAND_IN_GRIP = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
JOINT_LIMIT_TOL = 1e-3  # rad
# Robotiq85 driver angle when closed on nothing: the fingers meet at ~0.53 rad, not at the 0.8 rad
# joint limit (measured, mean of both drivers after 60 closing steps, UR5e 0.52 and GR1 0.54).
ROBOTIQ_CLOSED_RAD = 0.53


def _gripper_spec(model, gripper) -> tuple[list[int], tuple[float, float], bool]:
    """qpos addresses of the two finger joints, (qpos when open, qpos when closed), and whether the
    two readings are averaged (Robotiq: a linkage whose two sides close unevenly)."""
    kind = type(gripper).__name__
    if kind == "PandaGripper":  # two independent fingers, 0.04 m each when open, mirrored
        names, open_closed, mean = ["gripper0_finger_joint1", "gripper0_finger_joint2"], (0.04, 0.0), False
    elif kind == "Robotiq85Gripper":
        names, open_closed, mean = (["gripper0_finger_joint", "gripper0_right_outer_knuckle_joint"],
                                    (0.0, ROBOTIQ_CLOSED_RAD), True)
    else:
        raise NotImplementedError(f"no gripper_qpos scaling for {kind}")
    addr = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in names]
    return addr, open_closed, mean


class BenchEnv:
    """One (task, robot) cell. `start(entry)` puts a bank start in; `step(action)` runs one control step."""

    def __init__(self, task: str, robot: str, image_size: int | None = IMAGE_SIZE):
        """image_size=None: no cameras (faster; observations then lack the two image keys, for internal
        tools only: methods always get images)."""
        self.task, self.robot = task, robot
        self.cameras = image_size is not None
        self.env = rt.make_task_env(task, robot, camera_size=image_size)
        self.instruction = self.env.language_instruction
        gripper = self.env.robots[0].gripper
        self.flip = type(gripper).__name__ != "PandaGripper"  # Robotiq tip frame is the Panda's turned 180 deg
        self._gripper_type = gripper
        self.success_streak = 0
        self.steps = 0

    # ---- setup ---------------------------------------------------------------------------------

    def _bind(self) -> None:
        """Re-read model handles (env.reset() rebuilds the model) and place the wrist camera."""
        self.model, self.data = kin.raw(self.env)
        m, d = self.model, self.data
        robot = self.env.robots[0]
        self.arm_q, self.arm_v, _ = kin.arm_joint_ids(self.env)
        self.arm_jnt = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in robot.robot_joints])
        self.finger_addr, self.finger_open_closed, self.finger_mean = _gripper_spec(m, self._gripper_type)
        # Wrist camera: same pose relative to the grip site as on the Panda.
        cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, WRIST_CAMERA)
        site_pos, site_R = kin.grip_pose(m, d)
        if self.flip:
            site_R = site_R @ kin.FLIP_Z
        rel_pos, rel_R = WRIST_CAMERA_IN_GRIP
        world_pos, world_R = site_pos + site_R @ rel_pos, site_R @ rel_R
        body = m.cam_bodyid[cam]
        body_pos, body_R = d.xpos[body], d.xmat[body].reshape(3, 3)
        m.cam_pos[cam] = body_R.T @ (world_pos - body_pos)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (body_R.T @ world_R).ravel())
        m.cam_quat[cam] = quat
        m.cam_mode[cam] = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
        mujoco.mj_forward(m, d)

    def start(self, entry: dict) -> dict:
        """Apply a bank start (reset, scene layout, 0.5 s settle) and return the first observation."""
        banks.apply_start(self.env, entry)
        self._bind()
        self.success_streak, self.steps = 0, 0
        return self.observe()

    # ---- observation ----------------------------------------------------------------------------

    def eef_pose(self) -> tuple[np.ndarray, np.ndarray]:
        pos, R = kin.grip_pose(self.model, self.data)
        if self.flip:
            R = R @ kin.FLIP_Z
        return pos, R @ HAND_IN_GRIP

    def observe(self) -> dict:
        raw = self.env.env._get_observations(force_update=True) if self.cameras else {}
        pos, R = self.eef_pose()
        qpos = self.data.qpos
        fingers = np.abs(qpos[self.finger_addr])  # the Panda's second finger moves along -y
        if self.finger_mean:
            fingers = np.full(2, fingers.mean())
        opened, closed = self.finger_open_closed
        opening = (fingers - closed) / (opened - closed)
        images = {}
        if self.cameras:
            images = {"agentview_rgb": np.ascontiguousarray(raw["agentview_image"][::-1]),
                      "wrist_rgb": np.ascontiguousarray(raw[f"{WRIST_CAMERA}_image"][::-1])}
        return {
            **images,
            "eef_pos": pos.astype(np.float64),
            "eef_quat": Rotation.from_matrix(R).as_quat().astype(np.float64),  # x, y, z, w
            "gripper_qpos": np.clip(opening, 0.0, 1.0).astype(np.float64),
            "joint_pos": qpos[self.arm_q].astype(np.float64),
            "joint_vel": self.data.qvel[self.arm_v].astype(np.float64),
            "instruction": self.instruction,
            "robot": self.robot,
        }

    # ---- step -----------------------------------------------------------------------------------

    def step(self, action) -> tuple[dict, dict]:
        """One 20 Hz control step. Returns (observation, info); info holds the per-step metrics."""
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape != (7,) or not np.all(np.isfinite(action)):
            raise ValueError(f"action must be 7 finite numbers, got shape {action.shape}")
        clipped = bool(np.any(np.abs(action) > 1.0))
        self.env.step(np.clip(action, -1.0, 1.0))
        self.steps += 1
        success = bool(self.env.check_success())
        self.success_streak = self.success_streak + 1 if success else 0
        q = self.data.qpos[self.arm_q]
        lo, hi = self.model.jnt_range[self.arm_jnt].T
        limited = self.model.jnt_limited[self.arm_jnt].astype(bool)
        info = dict(
            success=success,
            held_success=self.success_streak >= HOLD_STEPS,
            clipped=clipped,
            collision=kin.arm_scene_contacts(self.env) > 0,
            joint_limit=bool(np.any(limited & ((q < lo - JOINT_LIMIT_TOL) | (q > hi + JOINT_LIMIT_TOL)))),
        )
        return self.observe(), info

    # ---- privileged channel (adaptation only, access_level=privileged; spec §7.3) ----------------

    def privileged(self) -> dict:
        m, d = self.model, self.data
        objects = {}
        for j in range(m.njnt):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and not kin._is_robot(name):
                a = m.jnt_qposadr[j]
                objects[name] = d.qpos[a:a + 7].copy()  # x, y, z, qw, qx, qy, qz
        controller = self.env.robots[0].controller
        return dict(object_poses=objects, contacts=int(d.ncon),
                    controller_pos_error=np.asarray(controller.goal_pos - controller.ee_pos, dtype=np.float64))
