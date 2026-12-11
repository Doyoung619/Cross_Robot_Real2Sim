"""Offline kinematics for calibration and reachability (spec §9.1, §9.3 check 2).

Ported from scripts/vla_pilot_processing.py (ik, unintended_contacts, copy_scene,
dataset_pose). Nothing here steps physics: only mj_forward is called.
"""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from . import runtime

GRIP_SITE = "gripper0_grip_site"
POS_TOL_M = 0.015
ORI_TOL_RAD = 0.15
# A two-finger gripper turned 180 degrees about its approach (site z) axis grasps the same way.
FLIP_Z = Rotation.from_euler("z", np.pi).as_matrix()


def raw(env):
    return env.sim.model._model, env.sim.data._data


# ---- recorded (Panda) scenes -------------------------------------------------------------

def source_model(model_xml: str):
    model = mujoco.MjModel.from_xml_string(runtime.resolve_model_xml(model_xml))
    return model, mujoco.MjData(model)


def restore(model, data, state) -> None:
    if len(state) != 1 + model.nq + model.nv:
        raise ValueError("recorded state does not match the recorded model")
    data.time = state[0]
    data.qpos[:] = state[1:1 + model.nq]
    data.qvel[:] = state[1 + model.nq:]
    mujoco.mj_forward(model, data)


def grip_pose(model, data) -> tuple[np.ndarray, np.ndarray]:
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, GRIP_SITE)
    return data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy()


def _is_robot(name: str) -> bool:
    return name.startswith(("robot", "gripper", "mount"))


def scene_snapshot(model, data) -> dict:
    """Non-robot scene layout: fixture/object body placement and object joint positions."""
    bodies, joints = {}, {}
    for i in range(1, model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        if name and not _is_robot(name):
            bodies[name] = (model.body_pos[i].tolist(), model.body_quat[i].tolist())
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        if name and not _is_robot(name):
            n = {0: 7, 1: 4}.get(int(model.jnt_type[j]), 1)
            a = model.jnt_qposadr[j]
            joints[name] = (int(model.jnt_type[j]), data.qpos[a:a + n].tolist())
    return dict(bodies=bodies, joints=joints)


def apply_snapshot(env, snapshot: dict) -> None:
    """Put a recorded scene layout into a target-robot env (robot untouched)."""
    model, data = raw(env)
    for name, (pos, quat) in snapshot["bodies"].items():
        i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if i >= 0:
            model.body_pos[i], model.body_quat[i] = pos, quat
    for name, (jtype, values) in snapshot["joints"].items():
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j >= 0 and int(model.jnt_type[j]) == jtype:
            a = model.jnt_qposadr[j]
            data.qpos[a:a + len(values)] = values
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)


# ---- target robot ------------------------------------------------------------------------

def robot_base_body(env) -> int:
    model, _ = raw(env)
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_base")


def set_robot_base(env, xpos) -> None:
    model, data = raw(env)
    model.body_pos[robot_base_body(env)] = xpos
    mujoco.mj_forward(model, data)


def arm_joint_ids(env):
    robot = env.robots[0]
    return (np.asarray(robot._ref_joint_pos_indexes), np.asarray(robot._ref_joint_vel_indexes),
            np.asarray(robot._ref_joint_indexes))


def set_arm(env, qpos) -> None:
    model, data = raw(env)
    qids, _, _ = arm_joint_ids(env)
    data.qpos[qids] = qpos
    mujoco.mj_forward(model, data)


def arm_scene_contacts(env) -> int:
    """Penetrating contacts between an arm link (not the gripper) and a non-robot geom."""
    model, data = raw(env)
    count = 0
    for contact in data.contact[:data.ncon]:
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in (contact.geom1, contact.geom2)]
        if any(n.startswith("robot0_") for n in names) and any(not _is_robot(n) for n in names) and contact.dist < -0.001:
            count += 1
    return count


STATIC_TOL_M = 0.001  # fixed robot parts may touch the table/fixtures, not go inside


def _moved_by_joint(model, body: int) -> bool:
    while body > 0:
        if model.body_jntnum[body] > 0:
            return True
        body = model.body_parentid[body]
    return False


def static_clearance(env, max_distance: float = 0.05) -> dict:
    """Smallest signed distance between fixed robot parts and the scene.

    Fixed parts are robot geoms on bodies that no joint moves (robot base, pedestal, the welded
    GR1 body). MuJoCo never generates contacts between two fixed bodies, so an overlap with the
    table would otherwise go unnoticed; both visual and collision geoms are checked here, with
    collision filters ignored. Negative = overlap (metres); max_distance means "at least that far".
    max_distance is kept small on purpose: with MuJoCo 3.3.7, mj_geomDistance at a 0.3 m search
    radius returned 0.0 for some mesh pairs that were clearly apart; at 0.05 m it did not.
    """
    model, data = raw(env)
    name = lambda g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""  # noqa: E731
    fixed = [g for g in range(model.ngeom)
             if name(g).startswith(("robot0_", "mount0_")) and not _moved_by_joint(model, model.geom_bodyid[g])]
    scene = [g for g in range(model.ngeom) if not _is_robot(name(g))]
    fromto = np.zeros(6)
    result = {"floor_m": max_distance, "scene_m": max_distance, "closest_scene_pair": None}
    for g in fixed:
        for s in scene:
            dist = mujoco.mj_geomDistance(model, data, g, s, max_distance, fromto)
            key = "floor_m" if "floor" in name(s) else "scene_m"
            if dist < result[key]:
                result[key] = float(dist)
                if key == "scene_m":
                    result["closest_scene_pair"] = (name(g), name(s))
    result["ok"] = result["scene_m"] >= -STATIC_TOL_M
    return result


def _solve(env, position, orientation, q0, iterations):
    model, data = raw(env)
    qids, vids, jids = arm_joint_ids(env)
    limited = model.jnt_limited[jids].astype(bool)
    lower = np.where(limited, model.jnt_range[jids, 0], -np.inf)
    upper = np.where(limited, model.jnt_range[jids, 1], np.inf)
    site = env.robots[0].eef_site_id
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    data.qpos[qids] = q0
    for _ in range(iterations):
        mujoco.mj_forward(model, data)
        ep = position - data.site_xpos[site]
        er = Rotation.from_matrix(orientation @ data.site_xmat[site].reshape(3, 3).T).as_rotvec()
        if np.linalg.norm(ep) < 0.002 and np.linalg.norm(er) < 0.035:
            break
        mujoco.mj_jacSite(model, data, jp, jr, site)
        jac = np.vstack([jp[:, vids], 0.2 * jr[:, vids]])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * 1e-4, np.r_[ep, 0.2 * er])
        data.qpos[qids] = np.clip(data.qpos[qids] + np.clip(dq, -0.18, 0.18), lower + 0.002, upper - 0.002)
    mujoco.mj_forward(model, data)
    ep = float(np.linalg.norm(position - data.site_xpos[site]))
    er = float(np.linalg.norm(Rotation.from_matrix(orientation @ data.site_xmat[site].reshape(3, 3).T).as_rotvec()))
    return ep, er, data.qpos[qids].copy()


def reach(env, position, orientation, q0, iterations: int = 100, twins: bool = True) -> dict:
    """IK to a grip pose (also trying the 180-degree twin unless twins=False); judge reachability. Leaves the
    arm at the solution. Home poses use twins=False with the exact target, so the hand's reported orientation
    (Panda convention, spec §5) matches the Panda's at the start."""
    best = None
    for target in ((orientation, orientation @ FLIP_Z) if twins else (orientation,)):
        ep, er, q = _solve(env, position, target, q0, iterations)
        score = ep / POS_TOL_M + er / ORI_TOL_RAD
        if best is None or score < best[0]:
            best = (score, ep, er, q)
    _, ep, er, q = best
    set_arm(env, q)
    contacts = arm_scene_contacts(env)
    return dict(reachable=bool(ep < POS_TOL_M and er < ORI_TOL_RAD and contacts == 0),
                position_error_m=ep, orientation_error_rad=er, arm_scene_contacts=contacts, qpos=q)
