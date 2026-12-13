"""Template policy for the benchmark (spec §11). Copy this folder for your method.

A placeholder: `act` sends no motion with the gripper open, only so the template runs. Replace the body
of the class with your model. `obs` keys (same on every robot, spec §5): agentview_rgb and wrist_rgb (uint8
256x256x3, upright), eef_pos (3), eef_quat (x,y,z,w), gripper_qpos (2, 1 = open), joint_pos,
joint_vel (length depends on the robot), instruction, robot.
Return one action [7] or a chunk [T, 7]: xyz translation, xyz rotation (axis-angle), gripper
(-1 open, +1 close), each in [-1, 1] (= 5 cm / 0.5 rad per step at full scale).
"""
import numpy as np


class MyPolicy:
    def __init__(self, checkpoint=None):
        self.checkpoint = checkpoint  # load your weights from here

    def reset(self, task_id: str, robot: str, instruction: str, seed: int) -> None:
        self.rng = np.random.default_rng(seed)  # use this seed for any sampling in your policy

    def act(self, obs: dict) -> np.ndarray:
        return np.array([0, 0, 0, 0, 0, 0, -1.0])


def make_policy(checkpoint=None):
    return MyPolicy(checkpoint)
