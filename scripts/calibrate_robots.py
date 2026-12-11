#!/usr/bin/env python3
"""Place each target robot at the kitchen table and measure its reach (spec §9.1, §9.3 check 2).

Target grip poses: the Panda's gripper pose at every 10th frame of all 500 LIBERO-Goal demos,
each with its recorded scene (fixtures and objects). A pose is reachable if IK gets within
15 mm / 0.15 rad, inside joint limits, with no arm link penetrating the scene.

For each target robot (ur5e, gr1_fixed):
  1. coarse grid of base positions around its default base, on a fixed subsample of poses;
  2. finer grid around the best coarse base;
  3. all poses at the chosen base -> reachability per task (pass: >= 90%);
  4. home joint angles = IK to the Panda's home grip pose at the chosen base.
The Panda reaching its own poses is reported as a control (should be ~100%).

Writes configs/benchmark/robots/<robot>.json and results/robot_calibration_<UTC>/.
Run: /mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python -I scripts/calibrate_robots.py
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["XR2S_IGNORE_ROBOT_CALIBRATION"] = "1"  # inherited by spawned workers

FRAME_STRIDE = 10
SUBSAMPLE_PER_TASK = 30
PASS_FRACTION = 0.90
TARGETS = ("ur5e", "gr1_fixed")
COARSE_XY = np.round(np.arange(-0.20, 0.2001, 0.05), 3)
COARSE_Z = np.round(np.arange(-0.20, 0.2001, 0.10), 3)
FINE = np.round(np.arange(-0.05, 0.0501, 0.025), 3)
CHUNKS_PER_TASK = 2  # 10 tasks x 2 = 20 parallel jobs per search
BODY_CHECK_DEMOS = 5  # recorded scenes per task used by the body check during the search
# Search grid per robot: (x offsets, y offsets, z offsets) coarse, then the fine z offsets.
# GR1 keeps Doyoung's base height (feet on the floor): only forward/back/sideways.
GRIDS = {
    "ur5e": dict(coarse=(COARSE_XY, COARSE_XY, COARSE_Z), fine=(FINE, FINE, FINE)),
    "gr1_fixed": dict(coarse=(COARSE_XY, COARSE_XY, np.zeros(1)), fine=(FINE, FINE, np.zeros(1))),
}


# ---- workers (run in spawned processes) ----------------------------------------------------

def collect_poses(task: str) -> list[dict]:
    """Panda grip pose + scene snapshot at every FRAME_STRIDE-th frame of every demo of a task."""
    import h5py
    from cross_robot_real2sim.standard_bench import kinematics as kin, runtime as rt

    rt.bootstrap()
    poses = []
    with h5py.File(rt.demo_path(task), "r") as handle:
        names = sorted(handle["data"], key=lambda s: int(s.split("_")[-1]))
        for name in names:
            group = handle["data"][name]
            model, data = kin.source_model(group.attrs["model_file"])
            states = group["states"][()]
            for frame in range(0, len(states), FRAME_STRIDE):
                kin.restore(model, data, states[frame])
                pos, rot = kin.grip_pose(model, data)
                poses.append(dict(task=task, demo=name, frame=frame, pos=pos, rot=rot,
                                  scene=kin.scene_snapshot(model, data)))
    return poses


def evaluate(job: tuple) -> dict:
    """Reachability of `poses` from each base in `bases` for one robot and task."""
    robot, task, bases, poses, keep_detail = job
    from cross_robot_real2sim.standard_bench import kinematics as kin, runtime as rt

    rt.bootstrap()
    env = rt.make_task_env(task, robot)
    env.reset()
    home = np.asarray(env.robots[0].init_qpos, dtype=float)
    hits = np.zeros((len(bases), len(poses)), dtype=bool)
    detail = []
    for p, pose in enumerate(poses):
        kin.apply_snapshot(env, pose["scene"])
        for b, base in enumerate(bases):
            if base is not None:
                kin.set_robot_base(env, base)
            result = kin.reach(env, pose["pos"], pose["rot"], home)
            hits[b, p] = result["reachable"]
            if keep_detail:
                detail.append(dict(demo=pose["demo"], frame=pose["frame"], reachable=result["reachable"],
                                   position_error_m=round(result["position_error_m"], 4),
                                   orientation_error_rad=round(result["orientation_error_rad"], 4),
                                   arm_scene_contacts=result["arm_scene_contacts"]))
    return dict(robot=robot, task=task, hits=hits, detail=detail)


def clearance(job: tuple) -> dict:
    """Body check: fixed robot parts vs table/fixtures, for each base, worst over the given scenes."""
    robot, task, bases, scenes = job
    from cross_robot_real2sim.standard_bench import kinematics as kin, runtime as rt

    rt.bootstrap()
    env = rt.make_task_env(task, robot)
    env.reset()
    worst = [dict(scene_m=np.inf, floor_m=np.inf, closest_scene_pair=None) for _ in bases]
    for scene in scenes:
        kin.apply_snapshot(env, scene)
        for b, base in enumerate(bases):
            kin.set_robot_base(env, base)
            c = kin.static_clearance(env)
            if c["scene_m"] < worst[b]["scene_m"]:
                worst[b].update(scene_m=c["scene_m"], closest_scene_pair=c["closest_scene_pair"])
            worst[b]["floor_m"] = min(worst[b]["floor_m"], c["floor_m"])
    for w in worst:
        w["ok"] = bool(w["scene_m"] >= -kin.STATIC_TOL_M)
    return dict(task=task, clearance=worst)


def home_pose(job: tuple) -> dict:
    """Default base of a robot, and its home angles: IK to the Panda's home grip pose at `base`."""
    robot, base, panda_home = job
    from cross_robot_real2sim.standard_bench import kinematics as kin, runtime as rt

    rt.bootstrap()
    env = rt.make_task_env(rt.TASKS[0], robot)
    env.reset()
    default_base = kin.raw(env)[0].body_pos[kin.robot_base_body(env)].copy()
    if panda_home is None:
        return dict(default_base=default_base.tolist(), grip=None)
    kin.set_robot_base(env, base)
    result = kin.reach(env, np.asarray(panda_home[0]), np.asarray(panda_home[1]),
                       np.asarray(env.robots[0].init_qpos, dtype=float))
    return dict(default_base=default_base.tolist(), qpos=result["qpos"].tolist(), reachable=result["reachable"],
                position_error_m=result["position_error_m"], orientation_error_rad=result["orientation_error_rad"],
                arm_scene_contacts=result["arm_scene_contacts"])


def panda_home_grip() -> tuple:
    from cross_robot_real2sim.standard_bench import kinematics as kin, runtime as rt

    rt.bootstrap()
    env = rt.make_task_env(rt.TASKS[0], "panda")
    env.reset()
    pos, rot = kin.grip_pose(*kin.raw(env))
    return pos.tolist(), rot.tolist()


# ---- driver --------------------------------------------------------------------------------

def score(hits_by_task: dict, b: int) -> tuple:
    rates = [hits_by_task[t][b].mean() for t in sorted(hits_by_task)]
    return (min(rates), float(np.mean(rates)))


def search(pool, robot, center, offsets, poses_by_task) -> tuple:
    candidates = [list(np.asarray(center) + np.asarray(o)) for o in offsets]
    # Body check first, in the scenes of up to BODY_CHECK_DEMOS different demos per task (fixtures shift a
    # little between demos); only bases that pass get the reach test.
    scenes = {t: list({p["demo"]: p["scene"] for p in poses_by_task[t]}.values())[:BODY_CHECK_DEMOS] for t in poses_by_task}
    # list(): pool.map returns a one-shot iterator, and the check below reads it once per candidate.
    checks = list(pool.map(clearance, [(robot, t, candidates, scenes[t]) for t in sorted(poses_by_task)]))
    allowed = [all(r["clearance"][i]["ok"] for r in checks) for i in range(len(candidates))]
    if not any(allowed):
        raise SystemExit(f"{robot}: every candidate base puts a fixed robot part inside the table/fixtures")
    keep = [i for i, ok in enumerate(allowed) if ok]
    bases, offsets = [candidates[i] for i in keep], [offsets[i] for i in keep]
    excluded = len(candidates) - len(keep)
    chunks = np.array_split(np.arange(len(bases)), CHUNKS_PER_TASK)
    jobs = [(robot, t, [bases[i] for i in c], poses_by_task[t], False) for t in sorted(poses_by_task) for c in chunks]
    hits = {}
    for result in pool.map(evaluate, jobs):  # results come back in job order: task, then base chunk
        hits.setdefault(result["task"], []).append(result["hits"])
    hits = {t: np.concatenate(parts, axis=0) for t, parts in hits.items()}
    ranked = sorted(range(len(bases)), key=lambda b: (score(hits, b), -np.linalg.norm(offsets[b])), reverse=True)
    best = ranked[0]
    return bases[best], offsets[best], score(hits, best), excluded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--robots", nargs="*", default=list(TARGETS))
    args = parser.parse_args()

    from cross_robot_real2sim.standard_bench import runtime as rt

    started = time.monotonic()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "results" / f"robot_calibration_{stamp}"
    out.mkdir(parents=True)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        all_poses = {t: p for t, p in zip(rt.TASKS, pool.map(collect_poses, rt.TASKS))}
        rng = np.random.default_rng(0)
        subsample = {t: [p[i] for i in sorted(rng.choice(len(p), SUBSAMPLE_PER_TASK, replace=False))]
                     for t, p in all_poses.items()}
        print(json.dumps(dict(poses=sum(map(len, all_poses.values())), subsample=SUBSAMPLE_PER_TASK)), flush=True)
        panda_home = panda_home_grip()

        report = dict(created_utc=stamp, frame_stride=FRAME_STRIDE, subsample_per_task=SUBSAMPLE_PER_TASK,
                      pass_fraction=PASS_FRACTION, tolerances=dict(position_m=0.015, orientation_rad=0.15),
                      coarse_grid=dict(xy=COARSE_XY.tolist(), z=COARSE_Z.tolist()), fine_grid=FINE.tolist(),
                      poses_per_task={t: len(p) for t, p in all_poses.items()}, robots={})

        # Control: the Panda reaching its own recorded grip poses from its own base.
        control = list(pool.map(evaluate, [("panda", t, [None], all_poses[t], False) for t in rt.TASKS]))
        report["robots"]["panda"] = dict(role="control", reachability={r["task"]: float(r["hits"][0].mean()) for r in control})
        print(json.dumps(dict(robot="panda", worst=min(report["robots"]["panda"]["reachability"].values()))), flush=True)

        for robot in args.robots:
            default_base = np.asarray(home_pose((robot, None, None))["default_base"])
            grid = GRIDS[robot]
            coarse = [o for o in itertools.product(*grid["coarse"])]
            coarse_base, coarse_offset, coarse_score, coarse_excluded = search(pool, robot, default_base, coarse, subsample)
            on_edge = [axis for axis, v, g in zip("xyz", coarse_offset, grid["coarse"])
                       if len(g) > 1 and v in (g.min(), g.max())]
            fine = [o for o in itertools.product(*grid["fine"])]
            base, fine_offset, fine_score, fine_excluded = search(pool, robot, coarse_base, fine, subsample)
            # Re-check the body at the chosen base in every demo's recorded scene (fixtures shift a little).
            first_scenes = {t: [p["scene"] for p in all_poses[t] if p["frame"] == 0] for t in rt.TASKS}
            body = [r["clearance"][0] for r in pool.map(clearance, [(robot, t, [base], first_scenes[t]) for t in rt.TASKS])]
            body_check = dict(ok=all(c["ok"] for c in body), worst_scene_m=round(min(c["scene_m"] for c in body), 4),
                              worst_floor_m=round(min(c["floor_m"] for c in body), 4),
                              closest_scene_pair=min(body, key=lambda c: c["scene_m"])["closest_scene_pair"])
            final = list(pool.map(evaluate, [(robot, t, [base], all_poses[t], True) for t in rt.TASKS]))
            reach = {r["task"]: float(r["hits"][0].mean()) for r in final}
            home = home_pose((robot, base, panda_home))
            entry = dict(
                role="target", default_base_xpos=default_base.tolist(), base_xpos=[round(float(v), 4) for v in base],
                offset_from_default=[round(float(v), 4) for v in np.asarray(base) - default_base],
                coarse_best_offset=[float(v) for v in coarse_offset], coarse_best_on_grid_edge=on_edge,
                search_grid=dict(coarse=[g.tolist() for g in grid["coarse"]], fine=[g.tolist() for g in grid["fine"]]),
                bases_excluded_by_body_check=dict(coarse=coarse_excluded, fine=fine_excluded), body_check=body_check,
                coarse_score=dict(worst=coarse_score[0], mean=coarse_score[1]),
                fine_score=dict(worst=fine_score[0], mean=fine_score[1]),
                reachability=reach, passing_tasks=[t for t, v in reach.items() if v >= PASS_FRACTION],
                failing_tasks=[t for t, v in reach.items() if v < PASS_FRACTION],
                home_qpos=[round(float(v), 6) for v in home["qpos"]], home=home,
            )
            report["robots"][robot] = entry
            (out / f"{robot}_poses.json").write_text(json.dumps({r["task"]: r["detail"] for r in final}) + "\n")
            config = dict(robot=robot, base_xpos=entry["base_xpos"], home_qpos=entry["home_qpos"], body_check=body_check,
                          source=f"results/robot_calibration_{stamp}", created_utc=stamp,
                          reachability=reach, passing_tasks=entry["passing_tasks"], failing_tasks=entry["failing_tasks"])
            config_dir = ROOT / "configs" / "benchmark" / "robots"
            config_dir.mkdir(parents=True, exist_ok=True)
            previous = config_dir / f"{robot}.json"
            if previous.exists() and "controller" in json.loads(previous.read_text()):
                config["controller"] = json.loads(previous.read_text())["controller"]  # tuned gains (tune_controllers.py)
            (config_dir / f"{robot}.json").write_text(json.dumps(config, indent=2) + "\n")
            print(json.dumps(dict(robot=robot, base=entry["base_xpos"], offset=entry["offset_from_default"],
                                  edge=on_edge, body=body_check, excluded=entry["bases_excluded_by_body_check"],
                                  worst=min(reach.values()), failing=entry["failing_tasks"],
                                  home_reachable=home["reachable"])), flush=True)

    report["seconds"] = round(time.monotonic() - started, 1)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    robots = ["panda", *args.robots]
    rows = "\n".join(f"| {t} | " + " | ".join(f"{100 * report['robots'][r]['reachability'][t]:.0f}%" for r in robots) + " |"
                     for t in rt.TASKS)
    lines = [f"- **{r}**: base {report['robots'][r]['base_xpos']} (offset from default "
             f"{report['robots'][r]['offset_from_default']}); coarse best on grid edge: "
             f"{report['robots'][r]['coarse_best_on_grid_edge'] or 'no'}; body check (fixed parts vs table/fixtures, "
             f"every demo scene): {'pass' if report['robots'][r]['body_check']['ok'] else 'FAIL'}, closest "
             f"{1000 * report['robots'][r]['body_check']['worst_scene_m']:.0f} mm, floor "
             f"{1000 * report['robots'][r]['body_check']['worst_floor_m']:.0f} mm; candidate bases excluded by it: "
             f"{report['robots'][r]['bases_excluded_by_body_check']}; home pose reachable: "
             f"{report['robots'][r]['home']['reachable']}; tasks below {PASS_FRACTION:.0%}: "
             f"{', '.join(report['robots'][r]['failing_tasks']) or 'none'}" for r in args.robots]
    (out / "README.md").write_text(
        f"# Robot calibration and reachability ({stamp})\n\n"
        f"Target: the Panda's grip pose at every {FRAME_STRIDE}th frame of all 500 LIBERO-Goal demos, in each demo's "
        "recorded scene. Reachable = IK within 15 mm / 0.15 rad, inside joint limits, no arm link in the scene. "
        "Candidate base positions are first screened by a body check: no fixed robot part (base, pedestal, the welded "
        "GR1 body) may be inside the table or kitchen fixtures (touching allowed, 1 mm tolerance). The GR1 keeps its "
        "earlier base height (feet on the floor). "
        f"Pass: at least {PASS_FRACTION:.0%} per task (spec §9.3 check 2). The Panda column is a control: "
        "the Panda reaching its own poses.\n\n"
        "| Task | " + " | ".join(robots) + " |\n|---|" + "---|" * len(robots) + "\n" + rows + "\n\n" + "\n".join(lines) + "\n")
    print(json.dumps(dict(out=str(out), seconds=report["seconds"])), flush=True)


if __name__ == "__main__":
    main()
