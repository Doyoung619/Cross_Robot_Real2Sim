#!/usr/bin/env python3
"""Achievability gate (spec §9.3 check 3): can each task actually be completed on each robot?

Reference teacher, per (task, robot) cell and demo:
- the demo's object and fixture layout (recorded scene, frame 0) is put into the robot's task env; the
  robot starts at its own home pose;
- the teacher follows the Panda demo through the primary 7-D interface (spec §6): each step it sends the
  demo's own command for that step (the same command means the same hand motion on every robot) plus a
  correction toward the demo's hand pose at that step (the gap divided by the action scale), clipped to
  the action range. After the demo ends it holds still up to 60 steps, never past the task's time limit
  (300 steps);
- success = held success (goal true 20 consecutive steps, spec §10).
A cell passes with at least one held success in DEMOS demos. The Panda runs the same teacher as a
control. No evaluation starts are used.

Writes results/achievability_<UTC>/ (README.md, summary.json).
Run: /mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python -I scripts/check_achievability.py
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEMOS = 10
EXTRA_STEPS = 60
FEEDBACK = 1.0
ROBOTS = ("panda", "ur5e", "gr1_fixed")
POS_SCALE, ROT_SCALE = 0.05, 0.5  # metres / radians per step at full action (OSC_POSE output limits)


def run_cell(job: tuple) -> dict:
    robot, task, demos = job
    import h5py
    from scipy.spatial.transform import Rotation
    from cross_robot_real2sim.standard_bench import interface, kinematics as kin, runtime as rt

    rt.bootstrap()
    be = interface.BenchEnv(task, robot, image_size=None)
    results = []
    with h5py.File(rt.demo_path(task), "r") as handle:
        names = sorted(handle["data"], key=lambda s: int(s.split("_")[-1]))[:demos]
        for name in names:
            group = handle["data"][name]
            model, data = kin.source_model(group.attrs["model_file"])
            states, actions = group["states"][()], group["actions"][()]
            path = []
            for state in states:
                kin.restore(model, data, state)
                path.append(kin.grip_pose(model, data))
            kin.restore(model, data, states[0])
            be.env.reset()
            kin.apply_snapshot(be.env, kin.scene_snapshot(model, data))
            be._bind()
            be.success_streak, be.steps = 0, 0
            held, steps, worst_lag = False, 0, 0.0
            hold = np.r_[np.zeros(6), actions[-1][6]]
            for t in range(interface.HORIZON):  # same time limit as methods
                # Feedforward: the demo's own command at frame t (the same 7-D command means the same hand motion
                # on every robot, spec §6). Feedback: the gap between the hand and the demo's hand at frame t.
                command = actions[t] if t < len(actions) else hold
                target_pos, target_rot = path[min(t, len(path) - 1)]
                pos, rot = be.eef_pose()
                rot = rot @ interface.HAND_IN_GRIP.T  # back to the grip-site frame, Panda convention
                worst_lag = max(worst_lag, float(np.linalg.norm(target_pos - pos)))
                action = np.array(command, dtype=float)
                action[:3] += FEEDBACK * (target_pos - pos) / POS_SCALE
                action[3:6] += FEEDBACK * Rotation.from_matrix(target_rot @ rot.T).as_rotvec() / ROT_SCALE
                action[:6] = np.clip(action[:6], -1, 1)
                _, info = be.step(action)
                steps += 1
                if info["held_success"]:
                    held = True
                    break
                if t >= len(actions) + EXTRA_STEPS:
                    break
            results.append(dict(demo=name, held_success=held, steps=steps, worst_tracking_m=round(worst_lag, 4)))
    return dict(robot=robot, task=task, demos=results, successes=sum(r["held_success"] for r in results))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--demos", type=int, default=DEMOS)
    args = parser.parse_args()
    from cross_robot_real2sim.standard_bench import runtime as rt

    started = time.monotonic()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jobs = [(r, t, args.demos) for t in rt.TASKS for r in ROBOTS]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        cells = list(pool.map(run_cell, jobs))
    for c in cells:
        c["passed"] = c["successes"] >= 1
    out = ROOT / "results" / f"achievability_{stamp}"
    out.mkdir(parents=True)
    summary = dict(created_utc=stamp, demos_per_cell=args.demos, pass_rule=">= 1 held success", cells=cells,
                   all_passed=all(c["passed"] for c in cells if c["robot"] != "panda"),
                   seconds=round(time.monotonic() - started, 1))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [f"# Achievability gate ({stamp})", "",
             f"A reference teacher follows the Panda demo's hand path on each robot through the 7-D interface, in the demo's own "
             f"object layout, and copies its gripper commands ({args.demos} demos per cell; held success = goal true for 1 s). "
             "A cell passes with at least one success (spec §9.3 check 3). The Panda is the control. Script: "
             "`scripts/check_achievability.py`.", "", "| Task | " + " | ".join(ROBOTS) + " |", "|---|" + "---|" * len(ROBOTS)]
    for t in rt.TASKS:
        row = [next(c for c in cells if c["task"] == t and c["robot"] == r) for r in ROBOTS]
        lines.append(f"| {t.split('/')[-1]} | " + " | ".join(
            f"{c['successes']}/{len(c['demos'])}{'' if c['passed'] else ' FAIL'}" for c in row) + " |")
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(out=str(out), all_passed=summary["all_passed"], seconds=summary["seconds"])), flush=True)


if __name__ == "__main__":
    main()
