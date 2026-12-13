"""Counted adaptation rollouts (spec §7.2): the only way to get episodes on a target robot.

An AdaptationRun is one method's practice on one (task, robot) cell at one budget K and one training seed.
Its folder holds a ledger (every started episode, written *before* the episode starts, so a crash still
counts) and one .npz per episode. The task, robot, budget, method, access level, training seed and benchmark
manifest are fixed when the run is created; a later call with any other value is refused.

Every call checks the benchmark manifest (spec §12), as evaluation does, and refuses if it fails, unless
allow_unsealed (a development run; its ledger then records sealed: false, and sealed and unsealed episodes
never share a run). Episodes use the adaptation starts in order: episode n runs from start n.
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

from . import banks, manifest
from .episode import Submission, close_policy, open_policy, run_episode
from .evaluate import K_VALUES, inference_seed, provenance
from .interface import BenchEnv

SOURCE_ROBOT = "panda"


class BudgetExhausted(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class AdaptationRun:
    def __init__(self, run_dir, task: str, robot: str, budget: int | None, submission: Submission,
                 training_seed: int = 0, allow_unsealed: bool = False):
        self.dir = Path(run_dir)
        self.ledger_path = self.dir / "ledger.json"
        self.task, self.robot, self.submission = task, robot, submission
        if robot == SOURCE_ROBOT:
            if budget is not None:
                raise ValueError("source-robot (panda) episodes have no budget; pass budget=None")
        elif budget not in K_VALUES:
            raise ValueError(f"budget must be one of {K_VALUES} on a target robot")
        seal = manifest.verify()
        if not seal["ok"] and not allow_unsealed:
            raise RuntimeError("benchmark manifest check failed (pass allow_unsealed for a development run): "
                               + "; ".join(seal["differences"][:10]))
        cell = dict(task=task, robot=robot, budget=budget, method=submission.method,
                    access_level=submission.access_level, training_seed=int(training_seed),
                    manifest_sha256=seal.get("sha256"), sealed=seal["ok"])
        if self.ledger_path.exists():
            self.ledger = json.loads(self.ledger_path.read_text())
            fixed = {k: self.ledger.get(k) for k in cell}
            if fixed != cell:
                raise ValueError(f"{self.ledger_path} belongs to {fixed}, not {cell}")
        else:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.ledger = dict(cell, created_utc=_now(), submission=submission.record(),
                               provenance=provenance(), episodes=[])
            self._save()
        self.budget, self.training_seed = budget, int(training_seed)
        self.env = None

    @property
    def used(self) -> int:
        return len(self.ledger["episodes"])

    def _save(self) -> None:
        temporary = self.ledger_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.ledger, indent=2) + "\n")
        os.replace(temporary, self.ledger_path)

    def check_next(self, start_index: int, count: int = 1) -> None:
        """Refuse, before anything runs, unless `count` episodes from `start_index` on are the run's next ones:
        within the budget, in order (episode n uses adaptation start n) and inside the bank."""
        if self.budget is not None and self.used + count > self.budget:
            raise BudgetExhausted(f"{count} episode(s) asked, {self.budget - self.used} left of K={self.budget} "
                                  f"in {self.dir}; nothing was run")
        if start_index != self.used:
            raise ValueError(f"starts are used in order: the next episode of {self.dir} is start {self.used}, "
                             f"not {start_index}")
        size = len(banks.load_bank(self.task, "adaptation"))
        if start_index + count > size:
            raise IndexError(f"adaptation starts {start_index}..{start_index + count - 1} not in 0..{size - 1}")

    def adapt(self, start_index: int, policy) -> dict:
        """Run one counted episode from adaptation start `start_index` (must be the run's next, see
        check_next); returns its record (metrics plus `data`: per-step observations, actions, success, and
        privileged state if declared). The record is also saved to episodes/<n>.npz in the run folder."""
        if self.budget is not None and self.used >= self.budget:
            raise BudgetExhausted(f"budget K={self.budget} used up ({self.used} episodes) in {self.dir}")
        self.check_next(start_index)
        entries = banks.load_bank(self.task, "adaptation")
        entry = entries[start_index]
        if entry["id"] in banks.excluded(self.task, self.robot):
            raise ValueError(f"{entry['id']} is excluded for {self.robot} (see the bank manifest)")
        if self.env is None:
            self.env = BenchEnv(self.task, self.robot)
        number = self.used
        self.ledger["episodes"].append(dict(episode=number, start=entry["id"], started_utc=_now(), finished=False))
        self._save()  # counted from here on, even if the episode crashes
        result = run_episode(self.env, entry, policy, inference_seed(start_index, self.training_seed),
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
               checkpoint: str | None = None, training_seed: int = 0, allow_unsealed: bool = False) -> dict:
    """One counted episode with the method's policy loaded from `checkpoint` (used by scripts/adapt.py)."""
    run = AdaptationRun(run_dir, task, robot, budget, submission, training_seed, allow_unsealed)
    run.check_next(start_index)
    policy = open_policy(submission, checkpoint, Path(run_dir) / "policy.log")
    try:
        result = run.adapt(start_index, policy)
    finally:
        close_policy(policy)
    result.pop("data")
    return dict(result, used=run.used, budget=budget)
