"""Submissions (spec §11) and the episode loop shared by evaluation (§10) and adaptation (§7.2)."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from . import policy_io
from .interface import HORIZON, OBS_KEYS, BenchEnv

INTERFACES = ("cartesian",)  # "joint" (spec §6 secondary interface) is not offered yet
ACCESS_LEVELS = ("obs", "privileged")
# Which practice a checkpoint learns from (spec §7.2): only its own task's, every task's on that robot, or none.
PRACTICE_SCOPES = ("per_task", "all_tasks", "none")
# Practice episodes save camera images at this size (2x2 mean of the 256 px observation) to keep them small;
# the policy itself always receives the full 256 px observation (spec §5, §7.2).
PRACTICE_IMAGE_SIZE = 128
IMAGE_KEYS = ("agentview_rgb", "wrist_rgb")
REQUIRED = ("method", "interface", "access_level", "pretrained_model", "extra_data", "checkpoint_rule",
            "actions_executed_per_query", "entrypoint", "python", "practice_scope")


@dataclass(frozen=True)
class Submission:
    method: str
    interface: str
    access_level: str
    pretrained_model: str
    extra_data: str
    checkpoint_rule: str
    actions_executed_per_query: int
    entrypoint: str
    python: str  # path to the method's Python, or "inprocess" (numpy-only policies)
    practice_scope: str
    workdir: str
    path: str

    @staticmethod
    def load(path) -> "Submission":
        import yaml

        path = Path(path).resolve()
        data = yaml.safe_load(path.read_text()) or {}
        missing = [k for k in REQUIRED if k not in data]
        if missing:
            raise ValueError(f"{path}: missing {missing}")
        unknown = set(data) - set(REQUIRED) - {"workdir"}
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
        if data["interface"] not in INTERFACES:
            raise ValueError(f"{path}: interface must be one of {INTERFACES}")
        if data["access_level"] not in ACCESS_LEVELS:
            raise ValueError(f"{path}: access_level must be one of {ACCESS_LEVELS}")
        if data["practice_scope"] not in PRACTICE_SCOPES:
            raise ValueError(f"{path}: practice_scope must be one of {PRACTICE_SCOPES}")
        n = data["actions_executed_per_query"]
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError(f"{path}: actions_executed_per_query must be a positive integer")
        if data["python"] != "inprocess" and not os.access(data["python"], os.X_OK):
            raise ValueError(f"{path}: python {data['python']!r} is not an executable")
        workdir = (path.parent / data.get("workdir", ".")).resolve()
        return Submission(**{k: (str(data[k]) if k != "actions_executed_per_query" else n) for k in REQUIRED},
                          workdir=str(workdir), path=str(path))

    def record(self) -> dict:
        return asdict(self)


def practice_image(image: np.ndarray) -> np.ndarray:
    """A camera image as saved in practice episodes: PRACTICE_IMAGE_SIZE px, mean of each pixel block."""
    h, w, c = image.shape
    f = h // PRACTICE_IMAGE_SIZE
    if f <= 1:
        return image
    small = image.reshape(h // f, f, w // f, f, c).mean(axis=(1, 3))
    return np.round(small).astype(np.uint8)


def open_policy(submission: Submission, checkpoint: str | None, log_path: Path):
    """The method's policy: in its own process (its own Python) unless python is "inprocess"."""
    if submission.python == "inprocess":
        import sys

        sys.path.insert(0, submission.workdir)
        return policy_io.load_entrypoint(submission.entrypoint, checkpoint)
    socket = Path(tempfile.gettempdir()) / f"xr2s-policy-{os.getpid()}-{time.monotonic_ns()}.sock"
    return policy_io.RemotePolicy(submission.python, submission.entrypoint, checkpoint, submission.workdir,
                                  socket, log_path)


def close_policy(policy) -> None:
    if hasattr(policy, "close"):
        policy.close()


def run_episode(env: BenchEnv, entry: dict, policy, seed: int, actions_per_query: int,
                record: bool = False, privileged: bool = False, horizon: int = HORIZON,
                frames: list | None = None) -> dict:
    """One episode from a bank start. Ends at held success or the horizon.

    Returns the metrics; with record=True also the per-step observations and actions (adaptation
    data), and privileged simulator state when privileged=True (access_level privileged, §7.3).
    """
    obs = env.start(entry)
    policy.reset(env.task, env.robot, env.instruction, int(seed))
    m = dict(start=entry["id"], seed=int(seed), held_success=False, success_any=False, success_final=False,
             steps=0, steps_to_held=None, steps_to_success=None, collision_steps=0, joint_limit_steps=0,
             clipped_steps=0, queries=0, inference_s=0.0, inference_s_max=0.0)
    trace = {k: [] for k in OBS_KEYS if k not in ("instruction", "robot")} if record else None
    actions, successes, extra = [], [], []
    queue = []
    for t in range(horizon):
        if not queue:
            began = time.perf_counter()
            chunk = policy_io.check_action(policy.act(obs))
            spent = time.perf_counter() - began
            m["queries"] += 1
            m["inference_s"] += spent
            m["inference_s_max"] = max(m["inference_s_max"], spent)
            queue = list(chunk[:actions_per_query])
        action = queue.pop(0)
        if record:
            for k in trace:
                trace[k].append(practice_image(obs[k]) if k in IMAGE_KEYS else obs[k])
            if privileged:
                extra.append(env.privileged())
        if frames is not None:
            frames.append(obs["agentview_rgb"])
        obs, info = env.step(action)
        m["steps"] = t + 1
        m["collision_steps"] += info["collision"]
        m["joint_limit_steps"] += info["joint_limit"]
        m["clipped_steps"] += info["clipped"]
        actions.append(np.clip(action, -1.0, 1.0))
        successes.append(info["success"])
        if info["success"] and m["steps_to_success"] is None:
            m["steps_to_success"] = t + 1
        m["success_any"] |= info["success"]
        m["success_final"] = info["success"]
        if info["held_success"]:
            m["held_success"], m["steps_to_held"] = True, t + 1
            break
    m["inference_s"] = round(m["inference_s"], 4)
    m["inference_s_max"] = round(m["inference_s_max"], 4)
    if record:
        data = {f"obs/{k}": np.stack(v) for k, v in trace.items()}
        data["actions"] = np.stack(actions)
        data["success"] = np.array(successes)
        if privileged:
            for name in extra[0]["object_poses"]:
                data[f"privileged/object_pose/{name}"] = np.stack([e["object_poses"][name] for e in extra])
            data["privileged/contacts"] = np.array([e["contacts"] for e in extra])
            data["privileged/controller_pos_error"] = np.stack([e["controller_pos_error"] for e in extra])
        m["data"] = data
    return m


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for a success rate."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(float(center - half), 4), round(float(center + half), 4))
