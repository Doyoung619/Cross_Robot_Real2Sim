#!/usr/bin/env python3
"""Choose the GR1's home arm posture per scene layout (spec §9.1, §6).

The GR1 arm has 7 joints, so the same hand pose can be held with the elbow in different places.
scripts/calibrate_scenes.py records the IK posture from the default angles ("default") and the postures
furthest from the joint limits. For each scene layout and candidate posture this script measures:
- motion: the 14 test moves of scripts/tune_controllers.py from home, compared with the Panda's in the
  same layout (error = difference / Panda movement, larger of end-of-move and after 1 s hold);
- teacher: scripts/check_achievability.py's reference teacher on TEACHER_DEMOS demos of every task of the
  layout (held successes);
- safety: hold-still drift over 3 s, joint-limit hits during the moves, arm touching the scene at home.
Rule (agreed 2026-12-11, "adopt if clearly better"): a candidate replaces "default" only if it is closer to
the Panda on the motion tests (both worst and mean error), reaches a joint limit in no more test moves than
"default" (the default itself reaches limits in every scene, so "none" cannot be required), drifts < 1 mm,
does not touch the scene, and the teacher does at least as well. Among such candidates the one with most teacher successes, then lowest
worst error, wins. (Reach is unaffected: it is measured by IK, not from the home posture.)

Writes results/gr1_posture_<UTC>/ and, with --apply, the chosen home_qpos into configs/benchmark/robots/gr1_fixed.json.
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
sys.path.insert(0, str(ROOT / "scripts"))

TEACHER_DEMOS = 4
CANDIDATES = 5
CONFIG = ROOT / "configs" / "benchmark" / "robots" / "gr1_fixed.json"


def _with_home(qpos):
    """Make this process build the GR1 with home posture `qpos` (placement unchanged)."""
    from cross_robot_real2sim.standard_bench import robots

    original = robots.calibration

    def patched(robot):
        c = original(robot)
        if robot == "gr1_fixed" and c is not None and qpos is not None:
            c = dict(c, home_qpos=list(qpos))
        return c

    robots.calibration = patched


def measure(job: tuple) -> dict:
    robot, scene, tasks, label, qpos = job
    _with_home(qpos)
    import tune_controllers as tc
    import check_achievability as ca
    from scipy.spatial.transform import Rotation
    from cross_robot_real2sim.standard_bench import interface, kinematics as kin, runtime as rt

    rt.bootstrap()
    be = interface.BenchEnv(tasks[0], robot, image_size=None)

    def home():
        np.random.seed(0)
        be.env.reset()
        be._bind()

    home()
    touching = kin.arm_scene_contacts(be.env)
    tests, limit_hits = {}, []
    for name, (action, steps) in {**tc.TRANSLATION_TESTS, **tc.ROTATION_TESTS}.items():
        home()
        p0, R0 = be.eef_pose()
        hit = False
        for _ in range(steps):
            be.env.step(action)
            hit |= tc._joint_limit_hit(be)
        p1, R1 = be.eef_pose()
        for _ in range(tc.HOLD_STEPS):
            be.env.step(tc._move(0, 0.0))
            hit |= tc._joint_limit_hit(be)
        p2, R2 = be.eef_pose()
        rv = lambda A, B: Rotation.from_matrix(A @ B.T).as_rotvec().tolist()  # noqa: E731
        tests[name] = dict(d=(p1 - p0).tolist(), r=rv(R1, R0), d_hold=(p2 - p0).tolist(), r_hold=rv(R2, R0))
        if hit:
            limit_hits.append(name)
    home()
    p0, _ = be.eef_pose()
    for _ in range(60):
        be.env.step(tc._move(0, 0.0))
    drift = float(np.linalg.norm(be.eef_pose()[0] - p0))
    teacher = 0
    if robot != "panda":
        for task in tasks:
            teacher += ca.run_cell((robot, task, TEACHER_DEMOS))["successes"]
    return dict(robot=robot, scene=scene, label=label, qpos=qpos, tests=tests, joint_limit_tests=limit_hits,
                drift_m=drift, touching_scene=touching, teacher_successes=teacher,
                teacher_runs=len(tasks) * TEACHER_DEMOS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", default=None, help="results/scene_calibration_<UTC> (default: latest)")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    import tune_controllers as tc

    started = time.monotonic()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = Path(args.calibration) if args.calibration else sorted((ROOT / "results").glob("scene_calibration_*"))[-1]
    report = json.loads((folder / "summary.json").read_text())
    jobs = []
    for scene, e in report["robots"]["gr1_fixed"].items():
        jobs.append(("panda", scene, e["tasks"], "panda", None))
        seen = []
        for label, cand in [("default", e["home_default"])] + [(c["start"], c) for c in e["home_by_margin"][:CANDIDATES]]:
            if cand and cand["qpos"] not in seen:
                seen.append(cand["qpos"])
                jobs.append(("gr1_fixed", scene, e["tasks"], label, cand["qpos"]))
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(measure, jobs))

    chosen, table = {}, {}
    for scene in report["robots"]["gr1_fixed"]:
        panda = next(r for r in results if r["scene"] == scene and r["robot"] == "panda")["tests"]
        rows = []
        for r in (r for r in results if r["scene"] == scene and r["robot"] == "gr1_fixed"):
            errs = {**tc.errors({n: r["tests"][n] for n in tc.TRANSLATION_TESTS}, panda, "d"),
                    **tc.errors({n: r["tests"][n] for n in tc.ROTATION_TESTS}, panda, "r")}
            worst, mean = tc.worst_mean(errs)
            safe = r["drift_m"] < 1e-3 and not r["touching_scene"]
            rows.append(dict(label=r["label"], qpos=r["qpos"], worst=worst, mean=mean, safe=safe,
                             teacher=f"{r['teacher_successes']}/{r['teacher_runs']}", teacher_successes=r["teacher_successes"],
                             joint_limit_tests=r["joint_limit_tests"], drift_m=r["drift_m"], touching_scene=r["touching_scene"],
                             errors=errs))
        default = next(r for r in rows if r["label"] == "default")
        better = [r for r in rows if r["label"] != "default" and r["safe"] and r["worst"] < default["worst"]
                  and len(r["joint_limit_tests"]) <= len(default["joint_limit_tests"])
                  and r["mean"] < default["mean"] and r["teacher_successes"] >= default["teacher_successes"]]
        pick = max(better, key=lambda r: (r["teacher_successes"], -r["worst"])) if better else default
        chosen[scene] = pick
        table[scene] = rows
    summary = dict(created_utc=stamp, calibration=str(folder.relative_to(ROOT)), teacher_demos=TEACHER_DEMOS,
                   scenes={s: dict(chosen=chosen[s]["label"], qpos=chosen[s]["qpos"], candidates=table[s]) for s in table},
                   seconds=round(time.monotonic() - started, 1))
    out = ROOT / "results" / f"gr1_posture_{stamp}"
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [f"# GR1 home posture per scene ({stamp})", "",
             "Same hand pose, different elbow placement. Motion error vs the Panda in the same scene (14 test moves; worst and mean), "
             f"reference teacher successes ({TEACHER_DEMOS} demos per task), and safety (joint-limit hits, 3 s hold drift, arm touching "
             "the scene). A candidate replaces `default` only if it is closer to the Panda on both worst and mean, hits joint limits "
             "in no more test moves than `default`, does not drift or touch the scene, and the teacher does at least as well. Script: `scripts/choose_gr1_posture.py`.", "",
             "| Scene | Posture | Worst | Mean | Teacher | Joint-limit hits | Drift | Chosen |", "|---|---|---|---|---|---|---|---|"]
    for scene, rows in table.items():
        for r in rows:
            lines.append(f"| {scene} | {r['label']} | {r['worst']:.0%} | {r['mean']:.0%} | {r['teacher']} | "
                         f"{', '.join(r['joint_limit_tests']) or 'none'} | {r['drift_m'] * 1000:.1f} mm | "
                         f"{'**yes**' if r['label'] == chosen[scene]['label'] else ''} |")
    (out / "README.md").write_text("\n".join(lines) + "\n")
    if args.apply:
        config = json.loads(CONFIG.read_text())
        for scene, pick in chosen.items():
            config["scenes"][scene]["home_qpos"] = pick["qpos"]
            config["scenes"][scene]["home_posture"] = dict(choice=pick["label"], source=f"results/gr1_posture_{stamp}")
        CONFIG.write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(dict(out=str(out), applied=args.apply, chosen={s: c["label"] for s, c in chosen.items()},
                          seconds=summary["seconds"])), flush=True)


if __name__ == "__main__":
    main()
