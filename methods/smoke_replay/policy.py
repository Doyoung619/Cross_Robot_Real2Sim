"""Smoke-test policy: open-loop replay of one released Panda demo per task (numpy + h5py).

Deterministic and CPU-only, so a smoke run gives exactly the same results every time. It ignores practice;
its only job is to drive every stage of the pipeline. The checkpoint is a JSON file written by train.py:
{"demo_paths": {task: hdf5}, "K": ..., ...}.
"""
import json

import h5py
import numpy as np


class DemoReplay:
    def __init__(self, checkpoint):
        self.ckpt = json.loads(open(checkpoint).read())
        self.cache = {}

    def reset(self, task_id, robot, instruction, seed):
        if task_id not in self.cache:
            with h5py.File(self.ckpt["demo_paths"][task_id], "r") as f:
                self.cache[task_id] = np.asarray(f["data/demo_0/actions"], dtype=np.float64)
        self.actions, self.t = self.cache[task_id], 0

    def act(self, obs):
        for k in ("agentview_rgb", "wrist_rgb"):
            assert obs[k].shape == (256, 256, 3), (k, obs[k].shape)
        a = self.actions[self.t] if self.t < len(self.actions) else np.array([0, 0, 0, 0, 0, 0, self.actions[-1][-1]])
        self.t += 1
        return np.clip(a, -1, 1)


def make_policy(checkpoint=None):
    return DemoReplay(checkpoint)
