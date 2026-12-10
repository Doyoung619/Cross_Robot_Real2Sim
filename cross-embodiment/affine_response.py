"""Controller-level Ours-Affine for the pinned Panda and GR1 OSC_POSE stacks."""
from dataclasses import dataclass
import json
import time

import numpy as np
from scipy.spatial.transform import Rotation

from reference.response_models import ResponseModel


CONTROL_HZ = 20
INTERVAL_SECONDS = 1.0 / CONTROL_HZ
MOTION_SCALE = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5])
COMMAND_LIMIT = np.ones(6)


def _validate_osc_box(input_min, input_max, output_min, output_max):
    for actual, expected in (
        (input_min, -COMMAND_LIMIT),
        (input_max, COMMAND_LIMIT),
        (output_min, -MOTION_SCALE),
        (output_max, MOTION_SCALE),
    ):
        if not np.allclose(np.broadcast_to(actual, (6,)), expected, rtol=1e-6, atol=1e-8):
            raise ValueError("Controller differs from the declared common OSC command box")


def _response(position, rotation, next_position, next_rotation):
    """World-frame TCP displacement and spatial SO(3) increment."""
    rotation_delta = next_rotation @ np.swapaxes(rotation, -1, -2)
    delta = np.concatenate(
        (next_position - position, Rotation.from_matrix(rotation_delta).as_rotvec()),
        axis=-1,
    )
    return delta / MOTION_SCALE


@dataclass(frozen=True)
class SourceReference:
    action: np.ndarray
    history: np.ndarray
    bias: np.ndarray
    diagnostics: dict

    def offset(self, previous_response):
        return self.history @ previous_response + self.bias

    def export(self):
        return {
            "action_matrix": self.action.tolist(),
            "history_matrix": self.history.tolist(),
            "bias": self.bias.tolist(),
            "command_and_response_scales": MOTION_SCALE.tolist(),
            "axis_order": ["x_m", "y_m", "z_m", "rx_rad", "ry_rad", "rz_rad"],
            "frame": "simulator world, TCP, spatial rotation Log(R_next @ R_current.T)",
            "interval_seconds": INTERVAL_SECONDS,
            "ridge": 1.0,
            "prior": "zero",
            **self.diagnostics,
        }


def _source_episode(group):
    import mujoco
    from vla_pilot_processing import source_model

    states = group["states"][:]
    actions = group["actions"][:]
    if actions.shape != (len(states), 7) or len(states) < 2:
        raise ValueError(f"Source action/state shape mismatch for {group.name}")
    if not np.allclose(np.diff(states[:, 0]), INTERVAL_SECONDS, rtol=0, atol=1e-8):
        raise ValueError(f"Unexpected source controller interval in {group.name}")
    if not np.isfinite(actions).all() or np.max(np.abs(actions)) > 1.000001:
        raise ValueError(f"Invalid or out-of-range recorded source action in {group.name}")
    model, data = source_model(group)
    if states.shape[1] != 1 + model.nq + model.nv:
        raise ValueError(f"Source simulator state differs from its model in {group.name}")
    site = model.site("gripper0_grip_site").id
    positions = np.empty((len(states), 3))
    rotations = np.empty((len(states), 3, 3))
    for index, state in enumerate(states):
        data.qpos[:] = state[1:1 + model.nq]
        # This reconstructs the recorded pose, without advancing source physics.
        mujoco.mj_kinematics(model, data)
        positions[index] = data.site_xpos[site]
        rotations[index] = data.site_xmat[site].reshape(3, 3)
    responses = _response(positions[:-1], rotations[:-1], positions[1:], rotations[1:])
    if not np.isfinite(responses).all():
        raise ValueError(f"Nonfinite source pose increment in {group.name}")
    previous = np.vstack((np.zeros(6), responses[:-1]))
    # State i is the pre-action state. The last action has no stored next state.
    features = np.column_stack((np.clip(actions[:-1, :6], -1, 1), previous, np.ones(len(previous))))
    return features, responses


def fit_source(dataset, excluded_demo_ids=()):
    """Freeze source-only F0 with a deterministic split by whole Panda demos."""
    import h5py

    start = time.monotonic()
    excluded = {
        str(value) if str(value).startswith("demo_") else f"demo_{value}"
        for value in excluded_demo_ids
    }
    with h5py.File(dataset, "r") as handle:
        episodes = handle["data"]
        setup = json.loads(episodes.attrs["env_args"])["env_kwargs"]
        controller = setup["controller_configs"]
        if setup["robots"] != ["Panda"] or controller["type"] != "OSC_POSE":
            raise ValueError("Recorded calibration data must use the Panda OSC_POSE source")
        if setup["control_freq"] != CONTROL_HZ or not controller["control_delta"]:
            raise ValueError("Recorded source controller is not the declared 20 Hz delta controller")
        if controller["position_limits"] is not None or controller["orientation_limits"] is not None:
            raise ValueError("The recorded source has additional Cartesian limits")
        _validate_osc_box(*(controller[key] for key in ("input_min", "input_max", "output_min", "output_max")))
        ordered = sorted(episodes, key=lambda name: int(name.split("_")[-1]))
        eligible = [name for name in ordered if name not in excluded and episodes[name]["rewards"][-1] > 0]
        if len(eligible) < 4:
            raise ValueError("Source response fitting and held-out evaluation require at least four successful demos")
        holdout_count = min(5, max(1, len(eligible) // 5))
        fit_names, validation_names = eligible[:-holdout_count], eligible[-holdout_count:]
        fit_features, fit_response = (
            np.concatenate(array, axis=0)
            for array in zip(*(_source_episode(episodes[name]) for name in fit_names))
        )
        validation_features, validation_response = (
            np.concatenate(array, axis=0)
            for array in zip(*(_source_episode(episodes[name]) for name in validation_names))
        )
    gram = fit_features.T @ fit_features + np.eye(fit_features.shape[1])
    theta = np.linalg.solve(gram, fit_features.T @ fit_response).T
    error = validation_features @ theta.T - validation_response
    heldout_rmse = np.sqrt(np.mean(error ** 2, axis=0)) * MOTION_SCALE
    heldout_zero_rmse = np.sqrt(np.mean(validation_response ** 2, axis=0)) * MOTION_SCALE
    return SourceReference(
        action=theta[:, :6],
        history=theta[:, 6:12],
        bias=theta[:, 12],
        diagnostics={
            "fit_demos": fit_names,
            "heldout_demos": validation_names,
            "excluded_demos": sorted(excluded),
            "fit_intervals": len(fit_response),
            "heldout_intervals": len(validation_response),
            "heldout_rmse_physical_by_axis": heldout_rmse.tolist(),
            "heldout_zero_prediction_rmse_physical_by_axis": heldout_zero_rmse.tolist(),
            "heldout_rmse_dimensionless": float(np.sqrt(np.mean(error ** 2))),
            "fit_wall_seconds": time.monotonic() - start,
        },
    )


def _target_measurement(env):
    robot = env.robots[0]
    data = env.sim.data._data
    site = robot.eef_site_id
    return (
        data.site_xpos[site].copy(),
        data.site_xmat[site].reshape(3, 3).copy(),
        float(data.time),
    )


class AffineControl:
    """Episode-wise learning and fixed-policy execution for one response variant."""

    def __init__(self, source_reference, learning=True, enabled=True, *, variant="affine", posture_dof=None):
        self.source = source_reference
        self.learning = learning
        self.enabled = enabled
        self.model = ResponseModel(6, variant=variant, posture_dof=posture_dof, ridge=1.0)
        self.previous = np.zeros(6)
        self.before = None
        self.selected = None
        self.context = {}
        self.episode_id = None
        self.updates = []

    def reset(self, env, episode_id=None, *, policy_seed=None):
        if self.model.pending_samples or self.before is not None:
            raise RuntimeError("Finish and commit the previous adaptation episode first")
        controller = env.robots[0].controller
        _validate_osc_box(controller.input_min, controller.input_max, controller.output_min, controller.output_max)
        if controller.position_limits is not None or controller.orientation_limits is not None:
            raise ValueError("Target controller has undeclared coupled Cartesian limits")
        self.previous.fill(0.0)
        self.episode_id = None if episode_id is None else str(episode_id)

    def policy_state(self, state):
        return state

    def reject_step(self):
        self.before = None

    def select(self, env, action):
        nominal = np.array(action, dtype=float, copy=True)
        if nominal.shape != (7,) or not np.isfinite(nominal).all() or np.any(np.abs(nominal) > 1):
            raise ValueError("Nominal command must be feasible before Ours-Affine correction")
        if self.before is not None:
            raise RuntimeError("Observe the previous physical step before selecting another action")
        self.before = _target_measurement(env)
        self.context = {"y_prev": self.previous}
        if self.model.variant == "posture":
            ids = env.robots[0]._ref_joint_pos_indexes
            self.context["q"] = env.sim.data.qpos[ids].copy()
        if self.enabled:
            offset = self.source.offset(self.previous)
            desired = self.source.action @ nominal[:6] + offset
            corrected, details = self.model.correct(
                desired, nominal[:6], -COMMAND_LIMIT, COMMAND_LIMIT,
                A0=self.source.action, b0=offset, **self.context,
            )
        else:
            corrected, details = nominal[:6], {"status": "static_nominal"}
        result = nominal.copy()
        result[:6] = corrected
        self.selected = {
            "status": details["status"],
            "correction_l2": float(np.linalg.norm(corrected - nominal[:6])),
        }
        for key in ("objective_nominal", "objective_corrected", "reason"):
            if key in details:
                self.selected[key] = details[key]
        return result

    def observe(self, env, action, episode_id=None):
        if self.before is None:
            raise RuntimeError("No pre-action TCP pose was recorded")
        executed = np.asarray(action, dtype=float)
        if executed.shape != (7,) or not np.isfinite(executed).all() or np.any(np.abs(executed) > 1):
            raise ValueError("Executed action must be the finite accepted OSC command")
        before_position, before_rotation, before_time = self.before
        self.before = None
        position, rotation, after_time = _target_measurement(env)
        if not np.isclose(after_time - before_time, INTERVAL_SECONDS, rtol=0, atol=1e-7):
            raise RuntimeError("Target elapsed simulation time differs from the source response interval")
        response = _response(before_position, before_rotation, position, rotation)
        if not np.isfinite(response).all():
            raise ValueError("Nonfinite measured TCP response")
        if self.enabled and self.learning:
            if episode_id is not None:
                current_id = str(episode_id)
                if self.episode_id is not None and self.episode_id != current_id:
                    raise ValueError("Changed episode identity during adaptation")
                self.episode_id = current_id
            self.model.observe(
                executed[:6], response,
                A0=self.source.action, b0=self.source.offset(self.previous), episode_id=self.episode_id,
                **self.context,
            )
        self.previous = response
        return {**self.selected, "pending_intervals": self.model.pending_samples}

    def commit(self, episode_id):
        if not (self.enabled and self.learning):
            raise RuntimeError("A frozen policy cannot commit evaluation data")
        if self.before is not None:
            raise RuntimeError("The final physical step has not been observed")
        start = time.monotonic()
        identity = str(episode_id)
        if self.episode_id is not None and self.episode_id != identity:
            raise ValueError("Adaptation commit identity differs from the observed episode")
        if any(update["episode_id"] == identity for update in self.updates):
            raise ValueError("Adaptation episode has already been committed")
        # A caller may supply the durable ledger identity after the rollout.
        record = self.model.commit_episode(self.episode_id)
        record.update(episode_id=identity, wall_seconds=time.monotonic() - start)
        self.updates.append(record)
        return record

    def export(self):
        return {
            "method": f"ours_{self.model.variant}" if self.enabled else "static_ours",
            "learnable_parameters": self.model.parameter_count if self.enabled else 0,
            "source_reference": self.source.export(),
            "residual_response": self.model.state_dict(),
            "updates": list(self.updates),
        }
