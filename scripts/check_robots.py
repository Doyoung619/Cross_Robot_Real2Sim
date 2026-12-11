#!/usr/bin/env python3
"""Robot checks with the final placements, on every benchmark task (spec §4, §5, §9.1).

Per (task, robot), through the benchmark interface (BenchEnv) at the robot's home pose:
- start hand pose vs the Panda's in the same task (position mm, angle degrees), Panda grip convention;
- hold-still drift: hand movement over 3 s of zero actions;
- gripper reading: open at the start, closed after 1 s of "close" commands (empty hand);
- arm touching the scene at home (contacts of robot parts with anything not the robot);
Pass: start pose within 5 mm and 2 degrees of the Panda's, drift < 1 mm, gripper > 0.9 open and < 0.1 closed,
no arm contact at home.

Writes results/robot_checks_<UTC>/ (README.md, summary.json).
Run: /mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python -I scripts/check_robots.py
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ROBOTS = ("panda", "ur5e", "gr1_fixed")


def check(job: tuple) -> dict:
    task, robot = job
    from cross_robot_real2sim.standard_bench import banks, interface, kinematics as kin, runtime as rt

    rt.bootstrap()
    be = interface.BenchEnv(task, robot, image_size=None)
    np.random.seed(0)
    be.env.reset()
    for _ in range(banks.SETTLE_STEPS):  # the 0.5 s settle every start includes (spec §8)
        be.env.step(banks.HOLD_ACTION)
    be._bind()
    obs = be.observe()
    pos, rot = be.eef_pose()
    touching = kin.arm_scene_contacts(be.env)
    for _ in range(60):
        be.env.step(np.zeros(7))
    drift = float(np.linalg.norm(be.eef_pose()[0] - pos))
    opened = float(obs["gripper_qpos"][0])
    for _ in range(20):
        be.env.step(np.r_[np.zeros(6), 1.0])
    closed = float(be.observe()["gripper_qpos"][0])
    return dict(task=task, robot=robot, scene=rt.scene_of(task), pos=pos.tolist(), rot=rot.tolist(), drift_m=drift,
                gripper_open=opened, gripper_closed=closed, touching_scene=touching)


def main() -> None:
    from cross_robot_real2sim.standard_bench import runtime as rt

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with ProcessPoolExecutor(24, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = list(pool.map(check, [(t, r) for t in rt.TASKS for r in ROBOTS]))
    for r in rows:
        panda = next(p for p in rows if p["task"] == r["task"] and p["robot"] == "panda")
        r["start_vs_panda_mm"] = float(np.linalg.norm(np.subtract(r["pos"], panda["pos"])) * 1000)
        cos = (np.trace(np.asarray(r["rot"]) @ np.asarray(panda["rot"]).T) - 1) / 2
        r["start_vs_panda_deg"] = float(np.degrees(np.arccos(np.clip(cos, -1, 1))))
        r["passed"] = bool(r["start_vs_panda_mm"] < 5 and r["start_vs_panda_deg"] < 2 and r["drift_m"] < 1e-3
                           and r["gripper_open"] > 0.9 and r["gripper_closed"] < 0.1 and not r["touching_scene"])
    out = ROOT / "results" / f"robot_checks_{stamp}"
    out.mkdir(parents=True)
    summary = dict(created_utc=stamp, all_passed=all(r["passed"] for r in rows), checks=rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [f"# Robot checks ({stamp})", "",
             "At home, through the benchmark interface. Pass: start hand pose within 5 mm / 2 deg of the Panda's, 3 s hold drift "
             "< 1 mm, gripper reads > 0.9 open and < 0.1 closed, arm not touching the scene. Measured after the 0.5 s settle "
             "every start includes. Script: `scripts/check_robots.py`.", "",
             "| Task | Robot | Start vs Panda | Drift | Gripper open / closed | Touching scene | Pass |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['task'].split('/')[-1]} | {r['robot']} | {r['start_vs_panda_mm']:.1f} mm / {r['start_vs_panda_deg']:.2f} deg | "
                     f"{r['drift_m'] * 1000:.2f} mm | {r['gripper_open']:.2f} / {r['gripper_closed']:.2f} | {r['touching_scene']} | "
                     f"{'yes' if r['passed'] else '**no**'} |")
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(out=str(out), all_passed=summary["all_passed"],
                          failed=[(r["task"], r["robot"]) for r in rows if not r["passed"]])), flush=True)


if __name__ == "__main__":
    main()
