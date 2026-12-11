"""Reference policy: replay a released Panda demo's recorded actions, open loop (spec §11 interface).

For evaluation start i it sends the actions of demo (i mod 50) of the task, step by step, ignoring the
observation; after the demo's last action it holds still with the demo's last gripper command. It uses
only the released LIBERO demos, so its score is a valid zero-shot benchmark result:
- on the Panda: how far simply copying the demos gets from new start layouts;
- on the UR5e and GR1: naive transfer, the same commands sent to a different arm.

The start index is read from the inference seed (spec §10: 1_000_000 × training seed + start index).
"""
import h5py
import numpy as np

from cross_robot_real2sim.standard_bench import runtime as rt


class DemoReplay:
    def __init__(self, checkpoint=None):
        self.cache = {}

    def _actions(self, task: str) -> list:
        if task not in self.cache:
            with h5py.File(rt.demo_path(task), "r") as handle:
                names = sorted(handle["data"], key=lambda s: int(s.split("_")[-1]))
                self.cache[task] = [handle["data"][n]["actions"][()] for n in names]
        return self.cache[task]

    def reset(self, task_id: str, robot: str, instruction: str, seed: int) -> None:
        demos = self._actions(task_id)
        self.actions = demos[(int(seed) % 1_000_000) % len(demos)]
        self.t = 0

    def act(self, obs: dict) -> np.ndarray:
        if self.t < len(self.actions):
            action = self.actions[self.t]
        else:
            action = np.r_[np.zeros(6), self.actions[-1][6]]
        self.t += 1
        return np.asarray(action, dtype=float)


def make_policy(checkpoint=None):
    return DemoReplay(checkpoint)
