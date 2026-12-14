"""Inputs for smolvla_libero, which was trained on lerobot/libero:
- images: the raw (OpenGL) LIBERO frame turned 180 deg. The benchmark's upright image is the raw frame
  flipped vertically, so the model wants it mirrored left-right; a raw HDF5 demo frame is flipped both ways.
- state (8): eef pos (3), axis-angle of the eef quat (robosuite's quat2axisangle), Panda finger qpos (2, raw,
  second finger negative). The benchmark's gripper_qpos (0..1 = |q| / 0.04 on the Panda) is turned back into
  that raw form on every robot, so the pretrained normalization stats keep applying.
"""
import math

import numpy as np

PANDA_OPEN = 0.04
BASE = "lerobot/smolvla_libero"
BASE_REVISION = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"


def quat2axisangle(q):  # (x, y, z, w), as robosuite.utils.transform_utils.quat2axisangle
    q = np.asarray(q, dtype=np.float64).copy()
    q[3] = min(max(q[3], -1.0), 1.0)
    den = math.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return q[:3] * 2.0 * math.acos(q[3]) / den


def state_from_bench(eef_pos, eef_quat, gripper01):
    g = np.asarray(gripper01, dtype=np.float64) * PANDA_OPEN
    return np.concatenate([eef_pos, quat2axisangle(eef_quat), [g[0], -g[1]]]).astype(np.float32)


def image_from_bench(upright):  # benchmark upright HxWx3 -> model convention
    return np.ascontiguousarray(upright[:, ::-1])


def image_from_hdf5(raw):  # LIBERO HDF5 (raw OpenGL) HxWx3 -> model convention
    return np.ascontiguousarray(raw[::-1, ::-1])


def gripper01_from_hdf5(gripper_states):  # benchmark's Panda scaling of the raw finger qpos
    return np.clip(np.abs(gripper_states) / PANDA_OPEN, 0.0, 1.0)
