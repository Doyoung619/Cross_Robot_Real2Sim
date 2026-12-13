"""Counted adaptation rollouts (spec §7.2): the only way to get episodes on a target robot.

An AdaptationRun is one method's practice on one (task, robot) cell at one budget K. Its folder holds
a ledger (every started episode, written *before* the episode starts, so a crash still counts) and
one .npz per episode. The budget is fixed when the run is created and cannot change afterwards.
On the source robot (panda) episodes are counted and reported, with no budget (spec §7.2).

Budgets are nested (spec §7.2, v2): a method makes one run per (task, robot, training seed) with budget 100,
and the checkpoint it reports at K may learn only from that run's first K episodes (episodes/000..K-1.npz,
in ledger order). Camera images are saved at PRACTICE_IMAGE_SIZE px (episode.py) to keep runs small.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np

from . import banks
from .episode import Submission, close_policy, open_policy, run_episode
from .evaluate import K_VALUES, inference_seed, provenance
from .interface import BenchEnv

SOURCE_ROBOT = "panda"


class BudgetExhausted(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class AdaptationRun:
    def __init__(self, run_dir, task: str, robot: str, budget: int | None, submission: Submission):
        self.dir = Path(run_dir)
        self.ledger_path = self.dir / "ledger.json"
        self.task, self.robot, self.submission = task, robot, submission
        if robot == SOURCE_ROBOT:
            if budget is not None:
                raise ValueError("source-robot (panda) episodes have no budget; pass budget=None")
        elif budget not in K_VALUES:
            raise ValueError(f"budget must be one of {K_VALUES} on a target robot")
        cell = dict(task=task, robot=robot, budget=budget, method=submission.method,
                    access_level=submission.access_level)
        if self.ledger_path.exists():
            self.ledger = json.loads(self.ledger_path.read_text())
            fixed = {k: self.ledger[k] for k in cell}
            if fixed != cell:
                raise ValueError(f"{self.ledger_path} belongs to {fixed}, not {cell}")
        else:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.ledger = dict(cell, created_utc=_now(), submission=submission.record(),
                               provenance=provenance(), episodes=[])
            self._save()
        self.budget = budget
        self.env = None

    @property
    def used(self) -> int:
        return len(self.ledger["episodes"])

    def _save(self) -> None:
        temporary = self.ledger_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.ledger, indent=2) + "\n")
        os.replace(temporary, self.ledger_path)

    def adapt(self, start_index: int, policy, training_seed: int = 0) -> dict:
        """Run one counted episode from adaptation start `start_index`; returns its record
        (metrics plus `data`: per-step observations, actions, success, and privileged state if declared).
        The record is also saved to episodes/<n>.npz in the run folder."""
        if self.budget is not None and self.used >= self.budget:
            raise BudgetExhausted(f"budget K={self.budget} used up ({self.used} episodes) in {self.dir}")
        entries = banks.load_bank(self.task, "adaptation")
        if not 0 <= start_index < len(entries):
            raise IndexError(f"adaptation start {start_index} not in 0..{len(entries) - 1}")
        entry = entries[start_index]
        if entry["id"] in banks.excluded(self.task, self.robot):
            raise ValueError(f"{entry['id']} is excluded for {self.robot} (see the bank manifest)")
        if self.env is None:
            self.env = BenchEnv(self.task, self.robot)
        number = self.used
        self.ledger["episodes"].append(dict(episode=number, start=entry["id"], started_utc=_now(), finished=False))
        self._save()  # counted from here on, even if the episode crashes
        result = run_episode(self.env, entry, policy, inference_seed(start_index, training_seed),
                             self.submission.actions_executed_per_query, record=True,
                             privileged=self.submission.access_level == "privileged")
        data = result.pop("data")
        path = self.dir / "episodes" / f"{number:03d}.npz"
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **data)
        self.ledger["episodes"][number].update(finished=True, finished_utc=_now(), file=str(path.name), **result)
        self._save()
        return dict(result, data=data, file=str(path))


def adapt_once(run_dir, task: str, robot: str, budget: int | None, submission: Submission, start_index: int,
               checkpoint: str | None = None, training_seed: int = 0) -> dict:
    """One counted episode with the method's policy loaded from `checkpoint` (used by scripts/adapt.py)."""
    run = AdaptationRun(run_dir, task, robot, budget, submission)
    if budget is not None and run.used >= budget:
        raise BudgetExhausted(f"budget K={budget} used up ({run.used} episodes) in {run_dir}")
    policy = open_policy(submission, checkpoint, Path(run_dir) / "policy.log")
    try:
        result = run.adapt(start_index, policy, training_seed)
    finally:
        close_policy(policy)
    result.pop("data")
    return dict(result, used=run.used, budget=budget)
