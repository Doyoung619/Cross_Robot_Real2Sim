"""Evaluation (spec §10): run a submission on every evaluation start of one (task, robot) cell.

Run by the benchmark, not by the method owner: scripts/evaluate.py.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import platform
import subprocess
from pathlib import Path

import numpy as np

from . import banks, manifest, runtime as rt
from .episode import Submission, close_policy, open_policy, run_episode, wilson
from .interface import HOLD_STEPS, HORIZON, BenchEnv

RESULTS_DIR = rt.REPO_ROOT / "results"
K_VALUES = tuple(range(0, 101, 10))  # practice-try budgets, spec §7.2 (matches Doyoung's current sweep)


def inference_seed(start_index: int, training_seed: int) -> int:
    """Fixed per (start, training seed), spec §10."""
    return 1_000_000 * int(training_seed) + int(start_index)


def provenance() -> dict:
    """What produced this result: code commit, package and data versions."""
    import mujoco
    import robosuite

    def git(*args):
        return subprocess.run(["git", *args], cwd=rt.REPO_ROOT, capture_output=True, text=True).stdout.strip()

    return dict(commit=git("rev-parse", "HEAD"), uncommitted_changes=bool(git("status", "--porcelain", "--", "src", "configs")),
                robosuite=robosuite.__version__, mujoco=mujoco.__version__, dataset=rt.DATASET_REVISION,
                assets=rt.ASSETS_REVISION, bank_version=banks.BANK_VERSION, host=platform.node())


def evaluate(task: str, robot: str, submission: Submission, checkpoint: str | None = None,
             training_seed: int = 0, budget: int | None = None, out_dir: Path | None = None,
             videos: int = 0, limit: int | None = None, log=print, allow_unsealed: bool = False) -> dict:
    """Score `submission` on the evaluation bank of (task, robot). Returns the summary.

    First checks the benchmark manifest (spec §12): if any pinned file differs, the run is refused, unless
    allow_unsealed (development runs; the result is then marked sealed: false and does not count)."""
    if budget is not None and budget not in K_VALUES:
        raise ValueError(f"budget must be one of {K_VALUES}")
    seal = manifest.verify()
    if seal["ok"] and dict(task=task, robot=robot) not in manifest.load_cells():
        seal = dict(seal, ok=False, differences=[f"({task}, {robot}) is not a benchmark cell"])
    if not seal["ok"] and not allow_unsealed:
        raise RuntimeError("benchmark manifest check failed (pass allow_unsealed for a development run): "
                           + "; ".join(seal["differences"][:10]))
    entries = banks.load_bank(task, "evaluation")  # checks the bank against its manifest hashes
    skip = banks.excluded(task, robot)
    entries = [e for e in entries if e["id"] not in skip][:limit]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(out_dir or RESULTS_DIR / f"eval_{submission.method}_{task.replace('/', '__')}_{robot}_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=False)
    meta = dict(task=task, robot=robot, budget=budget, training_seed=training_seed, checkpoint=checkpoint,
                submission=submission.record(), excluded_starts=sorted(skip), horizon=HORIZON,
                held_success_steps=HOLD_STEPS, started_utc=stamp, provenance=provenance(),
                manifest=dict(sealed=seal["ok"], version=seal["version"], sha256=seal.get("sha256"),
                              differences=seal["differences"]))
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2) + "\n")

    env = BenchEnv(task, robot)
    policy = open_policy(submission, checkpoint, out_dir / "policy.log")
    episodes = []
    try:
        with open(out_dir / "episodes.jsonl", "w") as handle:
            for n, entry in enumerate(entries):
                frames = [] if n < videos else None
                result = run_episode(env, entry, policy, inference_seed(entry["index"], training_seed),
                                     submission.actions_executed_per_query, frames=frames)
                episodes.append(result)
                handle.write(json.dumps(result) + "\n")
                handle.flush()
                if frames:
                    _write_video(out_dir / f"video_{entry['id']}.gif", frames)
                log(f"{entry['id']}: {'success' if result['held_success'] else 'fail'} in {result['steps']} steps")
    finally:
        close_policy(policy)

    n = len(episodes)
    held = sum(e["held_success"] for e in episodes)
    to_success = [e["steps_to_held"] for e in episodes if e["held_success"]]
    summary = dict(
        task=task, robot=robot, method=submission.method, budget=budget, training_seed=training_seed,
        episodes=n, held_success_rate=round(held / n, 4) if n else None, held_success_ci95=wilson(held, n),
        success_any_rate=round(sum(e["success_any"] for e in episodes) / n, 4) if n else None,
        success_final_rate=round(sum(e["success_final"] for e in episodes) / n, 4) if n else None,
        mean_steps_to_success=round(float(np.mean(to_success)), 1) if to_success else None,
        collision_steps=sum(e["collision_steps"] for e in episodes),
        joint_limit_steps=sum(e["joint_limit_steps"] for e in episodes),
        clipped_steps=sum(e["clipped_steps"] for e in episodes),
        inference_s_mean_per_query=round(sum(e["inference_s"] for e in episodes)
                                         / max(1, sum(e["queries"] for e in episodes)), 4),
        sealed=seal["ok"], manifest_sha256=seal.get("sha256"),
        out_dir=str(out_dir))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _write_video(path: Path, frames: list) -> None:
    import imageio

    imageio.mimsave(path, [f[::2, ::2] for f in frames[::2]], duration=0.1, loop=0)  # 128 px, 10 fps
