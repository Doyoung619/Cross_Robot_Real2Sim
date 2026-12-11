#!/usr/bin/env python3
"""Audit the downloaded LIBERO-Goal files (read-only) and write the dataset manifest.

Checks every task file for 50 successful demos, the fields the benchmark reads,
image/action shapes and episode lengths against the 300-step horizon, and
records the controller and task settings stored in the file. Writes
configs/benchmark/datasets/libero_goal_<revision[:12]>.json and exits non-zero
if any check fails.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
DEFAULT_ROOT = Path("/mnt/data-hdd/cross_robot_real2sim_data")
REPO_ROOT = Path(__file__).resolve().parents[1]
DEMOS = 50
HORIZON = 300
IMAGE_SHAPE = (128, 128, 3)
DATASETS = ("states", "actions", "rewards", "obs/agentview_rgb", "obs/eye_in_hand_rgb",
            "obs/ee_pos", "obs/ee_ori", "obs/gripper_states")


def decode(value):
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def audit(path: Path) -> tuple[dict, list[str]]:
    problems = []
    with h5py.File(path, "r") as handle:
        data = handle["data"]
        attrs = {k: decode(v) for k, v in data.attrs.items()}
        names = sorted(data, key=lambda s: int(s.split("_")[-1]))
        if len(names) != DEMOS:
            problems.append(f"{len(names)} demos, expected {DEMOS}")
        lengths, low, high, failed = [], np.full(7, np.inf), np.full(7, -np.inf), []
        for name in names:
            group = data[name]
            missing = [key for key in DATASETS if key not in group]
            if "model_file" not in group.attrs:
                missing.append("attrs/model_file")
            if missing:
                problems.append(f"{name}: missing {missing}")
                continue
            actions = group["actions"]
            steps = actions.shape[0]
            lengths.append(steps)
            if actions.shape[1:] != (7,):
                problems.append(f"{name}: action shape {actions.shape}")
            for key in ("obs/agentview_rgb", "obs/eye_in_hand_rgb"):
                if group[key].shape[1:] != IMAGE_SHAPE or group[key].shape[0] != steps:
                    problems.append(f"{name}: {key} shape {group[key].shape}")
            if float(group["rewards"][-1]) <= 0:
                failed.append(name)
            values = actions[()]
            low, high = np.minimum(low, values.min(0)), np.maximum(high, values.max(0))
        if failed:
            problems.append(f"unsuccessful demos: {failed}")
        too_long = [n for n, l in zip(names, lengths) if l > HORIZON]
    info = attrs.get("problem_info", {}) if isinstance(attrs.get("problem_info"), dict) else {}
    env_args = attrs.get("env_args", {}) if isinstance(attrs.get("env_args"), dict) else {}
    summary = dict(
        demos=len(names), successful=len(names) - len(failed),
        length_min=int(min(lengths)) if lengths else None,
        length_mean=round(float(np.mean(lengths)), 1) if lengths else None,
        length_max=int(max(lengths)) if lengths else None,
        demos_over_horizon=too_long,
        action_min=np.round(low, 4).tolist(), action_max=np.round(high, 4).tolist(),
        instruction=info.get("language_instruction"),
        env_args=env_args,
        other_attrs={k: v for k, v in attrs.items() if k not in ("env_args", "problem_info")},
        problem_info=info,
    )
    return summary, problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    base = args.root / "libero" / args.revision[:12]
    checksums = [line.split(maxsplit=1) for line in (base / "checksums.sha256").read_text().splitlines()]
    out = args.out or REPO_ROOT / f"configs/benchmark/datasets/libero_goal_{args.revision[:12]}.json"

    tasks, all_problems = [], {}
    for digest, relative in checksums:
        path = base / relative
        summary, problems = audit(path)
        task = Path(relative).name.removesuffix("_demo.hdf5")
        tasks.append(dict(task=task, file=relative, bytes=path.stat().st_size, sha256=digest, **summary))
        if problems:
            all_problems[task] = problems
        print(json.dumps(dict(task=task, demos=summary["demos"], successful=summary["successful"],
                              length_max=summary["length_max"], over_horizon=len(summary["demos_over_horizon"]),
                              problems=problems)), flush=True)

    manifest = dict(
        dataset="LIBERO-Goal Panda demonstrations",
        source=dict(repo="yifengzhu-hf/LIBERO-datasets", revision=args.revision, folder="libero_goal"),
        location=str(base),
        checks=dict(demos_per_task=DEMOS, horizon=HORIZON, image_shape=list(IMAGE_SHAPE),
                    required_datasets=list(DATASETS) + ["attrs/model_file"]),
        passed=not all_problems, problems=all_problems, tasks=tasks,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(manifest=str(out), passed=manifest["passed"])), flush=True)
    if all_problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
