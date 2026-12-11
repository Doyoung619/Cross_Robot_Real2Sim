#!/usr/bin/env python3
"""How much of each LIBERO task can the fixed-body GR1 reach? (task selection aid, not a calibration)

For every LIBERO task (130 over 5 suites), target grip poses are the Panda's gripper pose at every
10th demo frame, in each demo's recorded scene, as in scripts/calibrate_robots.py (same workers, same
reach rule: IK within 15 mm / 0.15 rad, joint limits, no arm link in the scene).

Tasks are grouped by scene layout (LIBERO-Goal, -Spatial, -Object each one group; LIBERO-10/90 by
KITCHEN_SCENE<n>, LIVING_ROOM_SCENE<n>, STUDY_SCENE<n>). For each group the GR1 base is searched
with its feet on the floor (z = 0.95, the GR1's 26-degree lean unchanged), around the Panda's base in
that room plus the GR1's default offset: coarse grid +-0.30 m step 5 cm, then +-5 cm step 2.5 cm.
Bases that put a GR1 body part inside the table/fixtures are excluded first. A base scores by the
number of group tasks with >= 90% of sampled poses reachable (tie: mean). At the chosen base every
pose of every task is tested.

Writes results/gr1_reach_survey_<UTC>/ (README.md, summary.json). Does not change robot configs.
Run: /mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python -I scripts/survey_gr1_reach.py
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import itertools
import json
import multiprocessing
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import calibrate_robots as cal  # noqa: E402  (sets XR2S_IGNORE_ROBOT_CALIBRATION for workers)

ROBOT = "gr1_fixed"
GR1_OFFSET_FROM_PANDA = np.array([0.13, 0.23])  # Doyoung's GR1 default (-0.53, 0.23) vs Panda (-0.66, 0)
GR1_BASE_Z = 0.95
COARSE = np.round(np.arange(-0.30, 0.3001, 0.05), 3)
FINE = cal.FINE
BASES_PER_JOB = 25


def group_of(task: str) -> str:
    suite, _, stem = task.rpartition("/")
    found = re.match(r"((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_", stem)
    return found.group(1) if found else (suite or "libero_goal")


def panda_base(task: str) -> list:
    from cross_robot_real2sim.standard_bench import kinematics as kin, runtime as rt

    rt.bootstrap()
    env = rt.make_task_env(task, "panda")
    env.reset()
    model, data = kin.raw(env)
    return data.xpos[kin.robot_base_body(env)].tolist()


def reach_hits(pool, tasks, bases_by_task, poses_by_task) -> dict:
    """task -> bool array [base, pose]."""
    jobs = []
    for t in tasks:
        bases = bases_by_task[t]
        for start in range(0, len(bases), BASES_PER_JOB):
            jobs.append((ROBOT, t, bases[start:start + BASES_PER_JOB], poses_by_task[t], False))
    parts = {}
    for result in pool.map(cal.evaluate, jobs):  # job order: task, then base chunk
        parts.setdefault(result["task"], []).append(result["hits"])
    return {t: np.concatenate(p, axis=0) for t, p in parts.items()}


def body_ok(pool, tasks, candidates_by_group, scenes_by_task, groups) -> dict:
    """group -> bool per candidate: no GR1 part inside table/fixtures in any checked scene of any task."""
    jobs = [(ROBOT, t, candidates_by_group[groups[t]], scenes_by_task[t]) for t in tasks]
    ok = {g: np.ones(len(c), dtype=bool) for g, c in candidates_by_group.items()}
    for t, result in zip(tasks, pool.map(cal.clearance, jobs)):
        ok[groups[t]] &= np.array([c["ok"] for c in result["clearance"]])
    return ok


def choose(group_tasks, hits, candidates, center) -> int | None:
    if not candidates:
        return None
    def key(b):
        rates = [hits[t][b].mean() for t in group_tasks]
        return (sum(r >= cal.PASS_FRACTION for r in rates), float(np.mean(rates)),
                -float(np.linalg.norm(np.asarray(candidates[b]) - center)))
    return max(range(len(candidates)), key=key)


def search_round(pool, tasks, groups, centers, offsets, scenes, sub_poses) -> dict:
    """One grid round for every group at once. Returns group -> (best base or None, excluded count)."""
    cands = {g: [list(np.asarray(c) + np.asarray(o)) for o in offsets] for g, c in centers.items()}
    ok = body_ok(pool, tasks, cands, scenes, groups)
    allowed = {g: [b for b, good in zip(cands[g], ok[g]) if good] for g in cands}
    hits = reach_hits(pool, tasks, {t: allowed[groups[t]] for t in tasks}, sub_poses)
    out = {}
    for g in cands:
        members = [t for t in tasks if groups[t] == g]
        b = choose(members, hits, allowed[g], np.asarray(centers[g]))
        out[g] = (None if b is None else allowed[g][b], int((~ok[g]).sum()))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--suites", nargs="*", default=None, help="default: all LIBERO suites")
    args = parser.parse_args()

    from cross_robot_real2sim.standard_bench import runtime as rt

    rt.bootstrap()
    suites = args.suites or list(rt.SUITES)
    tasks = [t for s in suites for t in rt.suite_tasks(s)]
    missing = [t for t in tasks if not rt.demo_path(t).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} demo file(s) missing, e.g. {rt.demo_path(missing[0])}")
    groups = {t: group_of(t) for t in tasks}
    rooms = {t: rt.room_type(t) for t in tasks}

    started = time.monotonic()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "results" / f"gr1_reach_survey_{stamp}"
    out.mkdir(parents=True)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        all_poses = dict(zip(tasks, pool.map(cal.collect_poses, tasks)))
        print(json.dumps(dict(stage="poses", tasks=len(tasks), poses=sum(map(len, all_poses.values())),
                              seconds=round(time.monotonic() - started))), flush=True)
        rng = np.random.default_rng(0)
        sub = {t: [p[i] for i in sorted(rng.choice(len(p), min(cal.SUBSAMPLE_PER_TASK, len(p)), replace=False))]
               for t, p in all_poses.items()}
        scenes = {t: list({p["demo"]: p["scene"] for p in all_poses[t]}.values())[:cal.BODY_CHECK_DEMOS]
                  for t in tasks}

        room_first = {}
        for t in tasks:
            room_first.setdefault(rooms[t], t)
        panda = dict(zip(room_first, pool.map(panda_base, room_first.values())))
        centers = {}
        for t in tasks:
            xy = np.asarray(panda[rooms[t]][:2]) + GR1_OFFSET_FROM_PANDA
            centers.setdefault(groups[t], [float(xy[0]), float(xy[1]), GR1_BASE_Z])

        coarse = search_round(pool, tasks, groups, centers, list(itertools.product(COARSE, COARSE, [0.0])),
                              scenes, sub)
        print(json.dumps(dict(stage="coarse", seconds=round(time.monotonic() - started))), flush=True)
        fine_centers = {g: b for g, (b, _) in coarse.items() if b is not None}
        fine_tasks = [t for t in tasks if groups[t] in fine_centers]
        fine = search_round(pool, fine_tasks, groups, fine_centers, list(itertools.product(FINE, FINE, [0.0])),
                            scenes, sub) if fine_tasks else {}
        print(json.dumps(dict(stage="fine", seconds=round(time.monotonic() - started))), flush=True)
        chosen = {g: (fine.get(g, (None, 0))[0] or coarse[g][0]) for g in coarse}

        final_tasks = [t for t in tasks if chosen[groups[t]] is not None]
        final = reach_hits(pool, final_tasks, {t: [chosen[groups[t]]] for t in final_tasks}, all_poses)
        first_scenes = {t: [p["scene"] for p in all_poses[t] if p["frame"] == 0] for t in final_tasks}
        body = dict(zip(final_tasks, pool.map(
            cal.clearance, [(ROBOT, t, [chosen[groups[t]]], first_scenes[t]) for t in final_tasks])))
        control = dict(zip(tasks, pool.map(cal.evaluate, [("panda", t, [None], sub[t], False) for t in tasks])))

    rows = []
    for t in tasks:
        g = groups[t]
        reach = float(final[t][0].mean()) if t in final else 0.0
        b = body[t]["clearance"][0] if t in body else None
        rows.append(dict(task=t, suite=t.rpartition("/")[0] or "libero_goal", group=g, room=rooms[t],
                         gr1_reach=round(reach, 4), passes=reach >= cal.PASS_FRACTION,
                         poses=len(all_poses[t]), panda_control=round(float(control[t]["hits"].mean()), 4),
                         body_ok_all_demos=None if b is None else b["ok"]))
    group_rows = []
    for g in sorted(set(groups.values())):
        members = [r for r in rows if r["group"] == g]
        group_rows.append(dict(group=g, room=members[0]["room"], tasks=len(members),
                               passing=sum(r["passes"] for r in members),
                               mean_reach=round(float(np.mean([r["gr1_reach"] for r in members])), 4),
                               base=chosen[g], excluded_by_body_check=dict(coarse=coarse[g][1], fine=fine.get(g, (0, 0))[1])))
    summary = dict(created_utc=stamp, robot=ROBOT, pass_fraction=cal.PASS_FRACTION, frame_stride=cal.FRAME_STRIDE,
                   subsample_per_task=cal.SUBSAMPLE_PER_TASK, gr1_base_z=GR1_BASE_Z,
                   coarse_offsets_m=COARSE.tolist(), fine_offsets_m=FINE.tolist(), panda_base_by_room=panda,
                   search_center_by_group=centers, groups=group_rows, tasks=rows,
                   seconds=round(time.monotonic() - started, 1))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_readme(out, stamp, rows, group_rows)
    print(json.dumps(dict(out=str(out), passing=sum(r["passes"] for r in rows), tasks=len(rows),
                          seconds=summary["seconds"])), flush=True)


def write_readme(out: Path, stamp: str, rows: list, group_rows: list) -> None:
    pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    lines = [
        f"# GR1 reach over all LIBERO tasks ({stamp})", "",
        "Task-selection aid. For every LIBERO task: the share of the Panda's demo grip poses (every 10th "
        "frame, recorded scene) the fixed-body GR1 can reach (IK within 15 mm / 0.15 rad, joint limits, no "
        "arm link in the scene), with the GR1 at the best legal floor spot for that scene layout (feet on the "
        "floor, no body part inside the table or fixtures, waist leaning 26 degrees as in Doyoung's setup). Pass: at least 90%. "
        "Panda column: the Panda reaching its own sampled poses (control; should be near 100%). "
        "Script: `scripts/survey_gr1_reach.py`; details in `summary.json`.", "",
        "## By scene layout", "",
        "| Scene | Room | Tasks | Passing (>=90%) | Mean reach | GR1 base (m) |", "|---|---|---|---|---|---|",
    ]
    for g in sorted(group_rows, key=lambda r: (-r["passing"], -r["mean_reach"])):
        base = "no legal spot" if g["base"] is None else str([round(v, 3) for v in g["base"]])
        lines.append(f"| {g['group']} | {g['room'].replace('LIBERO_', '').replace('_Manipulation', '')} | "
                     f"{g['tasks']} | {g['passing']} | {pct(g['mean_reach'])} | {base} |")
    lines += ["", "## All tasks, best first", "", "| # | Task | Scene | GR1 reach | Panda control |", "|---|---|---|---|---|"]
    for i, r in enumerate(sorted(rows, key=lambda r: -r["gr1_reach"]), 1):
        lines.append(f"| {i} | {r['task']} | {r['group']} | {pct(r['gr1_reach'])} | {pct(r['panda_control'])} |")
    (out / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
