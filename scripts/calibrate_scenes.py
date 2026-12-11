#!/usr/bin/env python3
"""Place the UR5e and GR1 in every scene layout of the benchmark tasks (spec §9.1).

Robots are placed per scene layout (runtime.scene_of): the tasks of one layout share a placement.
Per robot and layout:
- UR5e: pedestal on the floor (height fixed: base z = -bottom_offset z), forward/back/sideways searched
  around the Panda's base in that layout;
- GR1: feet on the floor (pelvis 0.95 m), waist leaning 26 degrees, forward/back/sideways searched around
  the spot the GR1 survey found for that layout (results/gr1_reach_survey_*);
- every candidate first passes the body check (no fixed robot part inside the table or fixtures);
- score: worst reach over the layout's tasks, then mean (scripts/calibrate_robots.py rules, reused);
- home angles: IK to the Panda's home grip pose in that layout (the exact orientation the interface reports
  as the Panda's, not its 180-degree twin), from the robot's default angles. For the
  GR1, IK is also run from many random starting angles and the postures furthest from the joint limits
  are recorded for scripts/choose_gr1_posture.py.
Panda (the reference) reaching its own poses is the control.

Writes results/scene_calibration_<UTC>/ and the `scenes` section of configs/benchmark/robots/<robot>.json
(an existing `controller` entry is kept).
Run: /mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python -I scripts/calibrate_scenes.py
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import itertools
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import calibrate_robots as cal  # noqa: E402  (sets XR2S_IGNORE_ROBOT_CALIBRATION=1 for all workers)

SURVEY = sorted((ROOT / "results").glob("gr1_reach_survey_*/summary.json"))[-1]
GR1_BASE_Z = 0.95
UR5E_COARSE = np.round(np.arange(-0.20, 0.2001, 0.05), 3)
GR1_COARSE = np.round(np.arange(-0.10, 0.1001, 0.05), 3)
FINE = cal.FINE
HOME_SEEDS = 60


def scene_info(job: tuple) -> dict:
    """Default base and bottom offset of `robot` in the task's layout, and the grip pose at home."""
    robot, task = job
    from cross_robot_real2sim.standard_bench import kinematics as kin, runtime as rt

    rt.bootstrap()
    env = rt.make_task_env(task, robot)
    env.reset()
    model, data = kin.raw(env)
    pos, rot = kin.grip_pose(model, data)
    return dict(base=data.xpos[kin.robot_base_body(env)].tolist(),
                bottom_offset=np.asarray(env.robots[0].robot_model.bottom_offset, dtype=float).tolist(),
                grip_pos=pos.tolist(), grip_rot=rot.tolist())


def home_candidates(job: tuple) -> dict:
    """IK to the Panda's home grip pose from the default angles and (n_seeds) random ones."""
    robot, task, base, grip_pos, grip_rot, n_seeds = job
    from cross_robot_real2sim.standard_bench import kinematics as kin, runtime as rt

    rt.bootstrap()
    env = rt.make_task_env(task, robot)
    env.reset()
    kin.set_robot_base(env, base)
    model, _ = kin.raw(env)
    _, _, joints = kin.arm_joint_ids(env)
    lo, hi = model.jnt_range[joints].T
    default = np.asarray(env.robots[0].init_qpos, dtype=float)
    # The exact twin the interface expects: Robotiq grip frame = Panda's turned 180 deg about z (spec §5).
    target = np.asarray(grip_rot) @ (kin.FLIP_Z if robot != "panda" else np.eye(3))
    rng = np.random.default_rng(0)
    starts = [("default", default)] + [(f"seed_{i}", rng.uniform(lo, hi)) for i in range(n_seeds)]
    found = []
    for name, q0 in starts:
        r = kin.reach(env, np.asarray(grip_pos), target, q0, iterations=200, twins=False)
        if not r["reachable"] or r["arm_scene_contacts"]:
            continue
        q = np.asarray(r["qpos"])
        margin = float(np.min(np.minimum(q - lo, hi - q) / (hi - lo)))
        found.append(dict(start=name, qpos=[round(float(v), 6) for v in q], limit_margin=round(margin, 4),
                          position_error_m=round(r["position_error_m"], 5),
                          orientation_error_rad=round(r["orientation_error_rad"], 5)))
    return dict(robot=robot, candidates=found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--robots", nargs="*", default=list(cal.TARGETS))
    args = parser.parse_args()
    from cross_robot_real2sim.standard_bench import runtime as rt

    started = time.monotonic()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "results" / f"scene_calibration_{stamp}"
    out.mkdir(parents=True)
    scenes = {}
    for task in rt.TASKS:
        scenes.setdefault(rt.scene_of(task), []).append(task)
    survey_bases = {g["group"]: g["base"] for g in json.loads(SURVEY.read_text())["groups"]}
    report = dict(created_utc=stamp, tasks=list(rt.TASKS), scenes=scenes, pass_fraction=cal.PASS_FRACTION,
                  survey=str(SURVEY.relative_to(ROOT)), robots={})

    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        all_poses = dict(zip(rt.TASKS, pool.map(cal.collect_poses, rt.TASKS)))
        rng = np.random.default_rng(0)
        subsample = {t: [p[i] for i in sorted(rng.choice(len(p), min(cal.SUBSAMPLE_PER_TASK, len(p)), replace=False))]
                     for t, p in all_poses.items()}
        panda = {s: scene_info(("panda", tasks[0])) for s, tasks in scenes.items()}
        control = list(pool.map(cal.evaluate, [("panda", t, [None], all_poses[t], False) for t in rt.TASKS]))
        report["robots"]["panda"] = dict(role="control", reachability={r["task"]: float(r["hits"][0].mean()) for r in control},
                                         base_by_scene={s: panda[s]["base"] for s in scenes})
        print(json.dumps(dict(stage="poses+control", poses=sum(map(len, all_poses.values())),
                              panda_worst=min(report["robots"]["panda"]["reachability"].values()),
                              seconds=round(time.monotonic() - started))), flush=True)

        for robot in args.robots:
            entry = {}
            for scene, tasks in scenes.items():
                info = scene_info((robot, tasks[0]))
                if robot == "ur5e":
                    z = -info["bottom_offset"][2]  # pedestal bottom on the floor
                    center = [panda[scene]["base"][0], panda[scene]["base"][1], z]
                    coarse_grid = (UR5E_COARSE, UR5E_COARSE, np.zeros(1))
                else:
                    center = list(survey_bases[scene][:2]) + [GR1_BASE_Z]
                    coarse_grid = (GR1_COARSE, GR1_COARSE, np.zeros(1))
                sub = {t: subsample[t] for t in tasks}
                coarse = list(itertools.product(*coarse_grid))
                c_base, c_off, c_score, c_excl = cal.search(pool, robot, center, coarse, sub)
                fine = list(itertools.product(FINE, FINE, np.zeros(1)))
                base, f_off, f_score, f_excl = cal.search(pool, robot, c_base, fine, sub)
                first = {t: [p["scene"] for p in all_poses[t] if p["frame"] == 0] for t in tasks}
                body = [r["clearance"][0] for r in pool.map(cal.clearance, [(robot, t, [base], first[t]) for t in tasks])]
                final = list(pool.map(cal.evaluate, [(robot, t, [base], all_poses[t], False) for t in tasks]))
                reach = {r["task"]: round(float(r["hits"][0].mean()), 4) for r in final}
                seeds = HOME_SEEDS if robot == "gr1_fixed" else 0
                homes = home_candidates((robot, tasks[0], base, panda[scene]["grip_pos"], panda[scene]["grip_rot"], seeds))
                default_home = next((c for c in homes["candidates"] if c["start"] == "default"), None)
                ranked = sorted(homes["candidates"], key=lambda c: -c["limit_margin"])
                entry[scene] = dict(
                    tasks=tasks, base_xpos=[round(float(v), 4) for v in base],
                    offset_from_center=[round(float(a - b), 4) for a, b in zip(base, center)], search_center=center,
                    coarse_best_offset=[float(v) for v in c_off], bases_excluded_by_body_check=dict(coarse=c_excl, fine=f_excl),
                    body_check=dict(ok=all(c["ok"] for c in body), worst_scene_m=round(min(c["scene_m"] for c in body), 4),
                                    worst_floor_m=round(min(c["floor_m"] for c in body), 4),
                                    closest_scene_pair=min(body, key=lambda c: c["scene_m"])["closest_scene_pair"]),
                    reachability=reach, passing=all(v >= cal.PASS_FRACTION for v in reach.values()),
                    home_qpos=(default_home or (ranked[0] if ranked else {})).get("qpos"),
                    home_default=default_home, home_by_margin=ranked[:5])
                print(json.dumps(dict(robot=robot, scene=scene, base=entry[scene]["base_xpos"], reach=reach,
                                      body_ok=entry[scene]["body_check"]["ok"], home_found=bool(entry[scene]["home_qpos"]),
                                      seconds=round(time.monotonic() - started))), flush=True)
            report["robots"][robot] = entry
            path = ROOT / "configs" / "benchmark" / "robots" / f"{robot}.json"
            previous = json.loads(path.read_text()) if path.exists() else {}
            config = dict(robot=robot, source=f"results/scene_calibration_{stamp}", created_utc=stamp,
                          scenes={s: dict(base_xpos=e["base_xpos"], home_qpos=e["home_qpos"], tasks=e["tasks"],
                                          reachability=e["reachability"], body_check=e["body_check"])
                                  for s, e in entry.items()})
            if "controller" in previous:
                config["controller"] = previous["controller"]
            path.write_text(json.dumps(config, indent=2) + "\n")

    report["seconds"] = round(time.monotonic() - started, 1)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [f"# Robot placement per scene layout ({stamp})", "",
             "Reach = share of the Panda's demo grip poses (every 10th frame, recorded scenes) the robot can reach by IK "
             "(15 mm / 0.15 rad, joint limits, no arm in the scene). Pass: at least 90%. UR5e pedestal and GR1 feet on the "
             "floor; no fixed robot part inside the table or fixtures. Script: `scripts/calibrate_scenes.py`.", "",
             "| Robot | Scene | Base (m) | Body check (worst, m) | Reach per task |", "|---|---|---|---|---|"]
    for robot in args.robots:
        for scene, e in report["robots"][robot].items():
            reach = "; ".join(f"{t.split('/')[-1]} {v:.0%}" for t, v in e["reachability"].items())
            lines.append(f"| {robot} | {scene} | {e['base_xpos']} | {'ok' if e['body_check']['ok'] else 'FAIL'} "
                         f"({e['body_check']['worst_scene_m']}, floor {e['body_check']['worst_floor_m']}) | {reach} |")
    lines += ["", "Panda control: " + "; ".join(f"{t.split('/')[-1]} {v:.0%}" for t, v in report["robots"]["panda"]["reachability"].items())]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(out=str(out), seconds=report["seconds"])), flush=True)


if __name__ == "__main__":
    main()
