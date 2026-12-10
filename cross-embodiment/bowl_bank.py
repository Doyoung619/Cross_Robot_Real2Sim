"""Calibrated GR1 bowl scene banks, with source-native object states."""
from pathlib import Path

import numpy as np

from bowl_task import GR1, PANDA, install_robotiq_position_command, make_env, reset_seeded


def _camera_and_start_pose(panda, gr1):
    import mujoco
    from scipy.spatial.transform import Rotation
    from vla_pilot_processing import camera_calibration, copy_scene, ik, raw_target, unintended_contacts

    reset_seeded(panda, 821999)
    reset_seeded(gr1, 821999)
    sm, sd = raw_target(panda)
    tm, td = raw_target(gr1)
    for camera in ("agentview", "robot0_eye_in_hand"):
        sm.camera(camera)
        tm.camera(camera)
    source_tcp = panda.robots[0].eef_site_id
    source_pos = sd.site_xpos[source_tcp].copy()
    source_rot = sd.site_xmat[source_tcp].reshape(3, 3).copy()
    copy_scene(sm, sd, tm, td)
    alignment = ik(gr1, source_pos, source_rot, max_iterations=200)
    collision_count = unintended_contacts(gr1)
    if not alignment["feasible"] or collision_count:
        raise RuntimeError(f"GR1 TCP initialization failed: {alignment}, collisions={collision_count}")
    camera_calibration(gr1, sm, sd)
    target_tcp = gr1.robots[0].eef_site_id
    tcp_error = float(np.linalg.norm(td.site_xpos[target_tcp] - source_pos))
    frame_error = float(np.linalg.norm(Rotation.from_matrix(
        source_rot @ td.site_xmat[target_tcp].reshape(3, 3).T).as_rotvec()))

    pose = {
        "positions": tm.cam_pos.copy(), "quaternions": tm.cam_quat.copy(),
        "fovy": tm.cam_fovy.copy(), "state_rotation_offset": gr1._pilot_state_rotation_offset.copy(),
        "robot_qpos": td.qpos[gr1.robots[0]._ref_joint_pos_indexes].copy(),
        "gripper_qpos": td.qpos[gr1.robots[0]._ref_gripper_joint_pos_indexes].copy(),
    }
    camera_errors = {}
    for camera in ("agentview", "robot0_eye_in_hand"):
        i, j = sm.camera(camera).id, tm.camera(camera).id
        position = float(np.linalg.norm(sd.cam_xpos[i] - td.cam_xpos[j]))
        angle = float(np.linalg.norm(Rotation.from_matrix(
            sd.cam_xmat[i].reshape(3,3) @ td.cam_xmat[j].reshape(3,3).T
        ).as_rotvec()))
        camera_errors[camera] = {"position_m": position, "angle_rad": angle}
        if max(position, angle) > 1e-5:
            raise RuntimeError(f"Camera calibration mismatch for {camera}: {camera_errors[camera]}")

    def probe(name, xyz):
        original_qpos = td.qpos.copy()
        outcome = ik(gr1, xyz, source_rot, max_iterations=200)
        outcome.update(scene_pose=name, tcp_goal_xyz_m=np.asarray(xyz).tolist(),
                       static_arm_object_contacts=unintended_contacts(gr1))
        td.qpos[:] = original_qpos
        mujoco.mj_forward(tm, td)
        return outcome

    bowl = sd.xpos[sm.body("akita_black_bowl_1_main").id].copy()
    plate = sd.xpos[sm.body("plate_1_main").id].copy()
    reach = [probe("bowl_approach", np.r_[bowl[:2], .99]),
             probe("bowl_low", np.r_[bowl[:2], .925]),
             probe("plate_approach", np.r_[plate[:2], .99])]
    return pose, {
        "tcp_alignment": alignment, "tcp_position_error_m": tcp_error, "tcp_frame_error_rad": frame_error,
        "camera_errors": camera_errors, "static_reachability_probes": reach,
        "gripper_mapping": "signed binary actuator position goals with native physics and force limits",
        "fixed_body": "original GR1 right arm; base, torso, left arm, head and legs fixed",
    }


def make_banks(root, adaptation_count, evaluation_count, seed):
    import mujoco
    from cross_robot_real2sim.benchmark.core import dump, object_hash
    from cross_robot_real2sim.benchmark.environment import apply_calibration
    from panda_profile import event
    from vla_pilot_processing import canonical_state, copy_scene, raw_target, unintended_contacts

    root = Path(root)
    states = root / "states"
    states.mkdir()
    shared = root / "shared"
    shared.mkdir()
    ledger = root / "infrastructure_resets.jsonl"
    panda = make_env(PANDA, root)
    target = make_env(GR1, root)
    used = set()
    summaries = {}
    try:
        event(ledger, event="started", phase="camera_calibration", reset_seed=821999)
        calibration, diagnostics = _camera_and_start_pose(panda, target)
        np.savez_compressed(shared / "camera_calibration.npz", **calibration)
        dump(shared / "geometry.json", diagnostics)
        event(ledger, event="finished", phase="camera_calibration", reset_seed=821999, steps=0)
        for role, count, offset in (("adaptation", adaptation_count, 0),
                                    ("evaluation", evaluation_count, 10000)):
            rows = []
            arrays = []
            max_attempts = max(20, count * 5)
            for attempt in range(max_attempts):
                if len(rows) == count:
                    break
                reset_seed = seed + offset + attempt
                event(ledger, event="started", phase=role, reset_seed=reset_seed)
                try:
                    reset_seeded(panda, reset_seed)
                    reset_seeded(target, reset_seed)
                    pm, pd = raw_target(panda)
                    gm, gd = raw_target(target)
                    copy_scene(pm, pd, gm, gd)
                    apply_calibration(target, calibration)
                    mujoco.mj_forward(gm, gd)
                except Exception as error:
                    event(ledger, event="failed", phase=role, reset_seed=reset_seed, error=repr(error))
                    raise
                bowl = gm.body("akita_black_bowl_1_main").id
                plate = gm.body("plate_1_main").id
                if not (np.allclose(gd.xpos[bowl], pd.xpos[pm.body("akita_black_bowl_1_main").id])
                        and np.allclose(gd.xpos[plate], pd.xpos[pm.body("plate_1_main").id])):
                    raise RuntimeError("Semantic copy changed the official object placement")
                scene_key = tuple(np.round(np.r_[gd.xpos[bowl], gd.xpos[plate]], 6))
                reason = None
                if scene_key in used:
                    reason = "duplicate_initial_layout"
                elif target.check_success():
                    reason = "initially_successful"
                elif unintended_contacts(target):
                    reason = "initial_arm_penetration"
                event(ledger, event="finished", phase=role, reset_seed=reset_seed, steps=0, rejection=reason)
                if reason:
                    continue
                used.add(scene_key)
                values = {
                    "state": target.get_sim_state().copy(), "body_pos": gm.body_pos.copy(),
                    "body_quat": gm.body_quat.copy(), "site_pos": gm.site_pos.copy(),
                }
                rows.append(dict(
                    id=f"{role}-{len(rows):03d}", reset_seed=reset_seed,
                    state_sha256=object_hash({k: v.tolist() for k, v in values.items()}),
                    canonical_state=canonical_state(target).tolist(),
                    bowl_xyz=gd.xpos[bowl].tolist(), plate_xyz=gd.xpos[plate].tolist(),
                ))
                arrays.append(values)
            if len(rows) != count:
                raise RuntimeError(f"Only prepared {len(rows)}/{count} {role} states")
            dump(states / f"{role}.json", rows)
            np.savez_compressed(states / f"{role}.npz", **{
                k: np.stack([entry[k] for entry in arrays]) for k in arrays[0]
            })
            summaries[role] = len(rows)
    finally:
        target.close()
        panda.close()
    dump(states / "manifest.json", {"counts": summaries, "unique_scene_layouts": len(used)})
    return diagnostics


class BowlBank:
    def __init__(self, root, role):
        import json

        self.rows = json.loads((root / f"states/{role}.json").read_text())
        with np.load(root / f"states/{role}.npz", allow_pickle=False) as saved:
            self.data = {name: saved[name] for name in saved.files}
        with np.load(root / "shared/camera_calibration.npz", allow_pickle=False) as saved:
            self.calibration = {name: saved[name] for name in saved.files}
        self.role = role

    def restore(self, env, index):
        import mujoco
        from cross_robot_real2sim.benchmark.environment import apply_calibration
        from vla_pilot_processing import canonical_state, raw_target

        row = self.rows[index]
        reset_seeded(env, row["reset_seed"])
        install_robotiq_position_command(env)
        m, d = raw_target(env)
        for name in ("body_pos", "body_quat", "site_pos"):
            getattr(m, name)[:] = self.data[name][index]
        apply_calibration(env, self.calibration)
        env.set_state(self.data["state"][index])
        mujoco.mj_forward(m, d)
        np.testing.assert_array_equal(canonical_state(env), row["canonical_state"])
        if env.check_success():
            raise RuntimeError("Initially successful sealed scene")
        return row
