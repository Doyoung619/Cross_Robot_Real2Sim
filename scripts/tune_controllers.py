#!/usr/bin/env python3
"""Tune the UR5e and GR1 arm controllers so the same command moves them like the Panda (spec §6, §9.1).

The demos are Panda commands, so the Panda is the reference and is never changed. For each target robot:
- test moves from the home pose (plain task reset with a fixed seed: never a bank start, spec §9.1):
  +-x, +-y, +-z and +-rx, +-ry, +-rz at half scale for 10 steps, +x at full scale for 5 steps and at
  0.2 scale for 10 steps, each followed by 1 s of holding still;
- error of a test = |robot hand movement - Panda hand movement| / |Panda hand movement|, at the end
  of the move and after the hold, whichever is larger (translation tests on position, rotation tests on
  orientation; sideways slip counts as error);
- search: position stiffness on the translation tests, rotation stiffness on the rotation tests (the
  controller treats them separately); damping ratio stays 1;
- rule: a robot keeps kp 150 if every test is already within PASS_MAX; otherwise it gets the pair with
  the smallest worst-test error. Pass: every test within PASS_MAX and mean within PASS_MEAN;
- checks for the result: hold-still drift, movement while holding after a move (overshoot), joint
  limits, and how closely the first 3 s of real demos (2 per task, open loop) follow the Panda's path.

Writes results/controller_tuning_<UTC>/ (README.md, summary.json). Changes no settings unless --apply.
Run: /mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python -I scripts/tune_controllers.py
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TASK = "turn_on_the_stove"
SEED = 0
TARGETS = ("ur5e", "gr1_fixed")
DEFAULT_KP = 150.0
CANDIDATES = [float(k) for k in range(100, 401, 10)]
PASS_MAX, PASS_MEAN = 0.10, 0.05
HOLD_STEPS = 20
CLIP_STEPS, CLIPS_PER_TASK = 60, 2


def _move(axis: int, scale: float) -> np.ndarray:
    a = np.zeros(7)
    a[axis] = scale
    a[6] = -1.0
    return a


TRANSLATION_TESTS = {f"{s}{n}": (_move(i, 0.5 * (1 if s == "+" else -1)), 10)
                     for i, n in enumerate("xyz") for s in "+-"}
TRANSLATION_TESTS["+x full"] = (_move(0, 1.0), 5)
TRANSLATION_TESTS["+x small"] = (_move(0, 0.2), 10)
ROTATION_TESTS = {f"{s}r{n}": (_move(3 + i, 0.5 * (1 if s == "+" else -1)), 10)
                  for i, n in enumerate("xyz") for s in "+-"}


def _env(robot: str, kp: tuple[float, float] | None):
    """BenchEnv without cameras, with the given (position, rotation) stiffness or the robot's setting."""
    if kp is None:
        os.environ.pop("XR2S_CONTROLLER_KP", None)
    else:
        os.environ["XR2S_CONTROLLER_KP"] = f"{kp[0]},{kp[1]}"
    from cross_robot_real2sim.standard_bench import interface, runtime as rt

    rt.bootstrap()
    return interface.BenchEnv(TASK, robot, image_size=None)


def _home(be) -> None:
    np.random.seed(SEED)
    be.env.reset()
    be._bind()


def _joint_limit_hit(be) -> bool:
    q = be.data.qpos[be.arm_q]
    lo, hi = be.model.jnt_range[be.arm_jnt].T
    limited = be.model.jnt_limited[be.arm_jnt].astype(bool)
    return bool(np.any(limited & ((q < lo - 1e-3) | (q > hi + 1e-3))))


def run_tests(job: tuple) -> dict:
    """Hand movement for each test move: translation (m) and rotation vector (rad), at the end of the
    move and after the 1 s hold."""
    from scipy.spatial.transform import Rotation

    robot, kp, tests = job
    be = _env(robot, kp)
    out = {}
    for name, (action, steps) in tests.items():
        _home(be)
        p0, R0 = be.eef_pose()
        hit = False
        for _ in range(steps):
            be.env.step(action)
            hit |= _joint_limit_hit(be)
        p1, R1 = be.eef_pose()
        for _ in range(HOLD_STEPS):
            be.env.step(_move(0, 0.0))
            hit |= _joint_limit_hit(be)
        p2, R2 = be.eef_pose()
        out[name] = dict(d=(p1 - p0).tolist(), r=Rotation.from_matrix(R1 @ R0.T).as_rotvec().tolist(),
                         d_hold=(p2 - p0).tolist(), r_hold=Rotation.from_matrix(R2 @ R0.T).as_rotvec().tolist(),
                         hold_m=float(np.linalg.norm(p2 - p1)), joint_limit=hit)
    return dict(robot=robot, kp=kp, tests=out)


def run_checks(job: tuple) -> dict:
    """Hold-still drift and demo-clip hand paths."""
    import h5py
    from cross_robot_real2sim.standard_bench import runtime as rt

    robot, kp = job
    be = _env(robot, kp)
    _home(be)
    p0, _ = be.eef_pose()
    for _ in range(60):
        be.env.step(_move(0, 0.0))
    drift = float(np.linalg.norm(be.eef_pose()[0] - p0))
    paths = {}
    for task in rt.TASKS:
        with h5py.File(rt.demo_path(task), "r") as handle:
            for name in list(handle["data"])[:CLIPS_PER_TASK]:
                actions = handle["data"][name]["actions"][:CLIP_STEPS]
                _home(be)
                path = []
                for a in actions:
                    be.env.step(a)
                    path.append(be.eef_pose()[0].tolist())
                paths[f"{task}/{name}"] = path
    return dict(robot=robot, kp=kp, drift_m=drift, paths=paths)


def errors(robot_tests: dict, panda_tests: dict, key: str) -> dict:
    """Per test, the larger of the error at the end of the move and after the 1 s hold (the hand coasts)."""
    def rel(n, k):
        return float(np.linalg.norm(np.subtract(robot_tests[n][k], panda_tests[n][k])) / np.linalg.norm(panda_tests[n][k]))
    return {n: max(rel(n, key), rel(n, f"{key}_hold")) for n in robot_tests}


def worst_mean(errs: dict) -> tuple[float, float]:
    values = list(errs.values())
    return max(values), float(np.mean(values))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--apply", action="store_true", help="write the chosen gains into the robot settings")
    args = parser.parse_args()
    started = time.monotonic()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    default = (DEFAULT_KP, DEFAULT_KP)

    jobs = [("panda", default, {**TRANSLATION_TESTS, **ROTATION_TESTS})]
    for robot in TARGETS:
        jobs += [(robot, (k, DEFAULT_KP), TRANSLATION_TESTS) for k in CANDIDATES]
        jobs += [(robot, (DEFAULT_KP, k), ROTATION_TESTS) for k in CANDIDATES]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(run_tests, jobs))
        print(json.dumps(dict(stage="search", jobs=len(jobs), seconds=round(time.monotonic() - started))), flush=True)
        panda = results[0]["tests"]

        chosen, search = {}, {}
        for robot in TARGETS:
            pos = {r["kp"][0]: worst_mean(errors(r["tests"], panda, "d")) for r in results
                   if r["robot"] == robot and "+x" in r["tests"]}
            ori = {r["kp"][1]: worst_mean(errors(r["tests"], panda, "r")) for r in results
                   if r["robot"] == robot and "+rx" in r["tests"]}
            search[robot] = dict(position={str(k): v for k, v in pos.items()}, rotation={str(k): v for k, v in ori.items()})
            keep = pos[DEFAULT_KP][0] <= PASS_MAX and ori[DEFAULT_KP][0] <= PASS_MAX
            chosen[robot] = default if keep else (min(pos, key=lambda k: pos[k]), min(ori, key=lambda k: ori[k]))

        final_jobs = [(r, kp, {**TRANSLATION_TESTS, **ROTATION_TESTS}) for r in TARGETS for kp in {default, chosen[r]}]
        final = {(r["robot"], tuple(r["kp"])): r["tests"] for r in pool.map(run_tests, final_jobs)}
        check_jobs = [("panda", default)] + [(r, kp) for r in TARGETS for kp in {default, chosen[r]}]
        checks = {(c["robot"], tuple(c["kp"])): c for c in pool.map(run_checks, check_jobs)}
    print(json.dumps(dict(stage="checks", seconds=round(time.monotonic() - started))), flush=True)

    panda_paths = checks[("panda", default)]["paths"]
    report = dict(task=TASK, seed=SEED, pass_max=PASS_MAX, pass_mean=PASS_MEAN, candidates=[CANDIDATES[0], CANDIDATES[-1]],
                  panda=dict(tests=panda, drift_m=checks[("panda", default)]["drift_m"]), robots={}, search=search)
    for robot in TARGETS:
        entry = {}
        for label, kp in (("default", default), ("tuned", chosen[robot])):
            tests = final[(robot, kp)]
            errs = {**errors({n: tests[n] for n in TRANSLATION_TESTS}, panda, "d"),
                    **errors({n: tests[n] for n in ROTATION_TESTS}, panda, "r")}
            paths = checks[(robot, kp)]["paths"]
            deviation = [float(np.mean(np.linalg.norm(np.subtract(paths[c], panda_paths[c]), axis=1))) for c in paths]
            worst, mean = worst_mean(errs)
            entry[label] = dict(kp=list(kp), tests=tests, errors=errs, worst=worst, mean=mean,
                                passes=worst <= PASS_MAX and mean <= PASS_MEAN, drift_m=checks[(robot, kp)]["drift_m"],
                                joint_limit_tests=[n for n, t in tests.items() if t["joint_limit"]],
                                demo_path_deviation_m=dict(mean=float(np.mean(deviation)), worst=float(np.max(deviation))))
        entry["changed"] = chosen[robot] != default
        report["robots"][robot] = entry
    report["seconds"] = round(time.monotonic() - started, 1)

    out = ROOT / "results" / f"controller_tuning_{stamp}"
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    write_readme(out, stamp, report)
    if args.apply:
        for robot in TARGETS:
            if report["robots"][robot]["changed"]:
                path = ROOT / "configs" / "benchmark" / "robots" / f"{robot}.json"
                config = json.loads(path.read_text())
                kp = report["robots"][robot]["tuned"]["kp"]
                config["controller"] = dict(kp=[kp[0]] * 3 + [kp[1]] * 3, damping_ratio=1.0,
                                            source=f"results/controller_tuning_{stamp}")
                path.write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(dict(out=str(out), applied=args.apply, seconds=report["seconds"],
                          **{r: dict(kp=report["robots"][r]["tuned"]["kp"], changed=report["robots"][r]["changed"],
                                     worst_before=round(report["robots"][r]["default"]["worst"], 3),
                                     worst_after=round(report["robots"][r]["tuned"]["worst"], 3))
                             for r in TARGETS})), flush=True)


def write_readme(out: Path, stamp: str, report: dict) -> None:
    def amount(test, t):
        return f"{np.linalg.norm(t['d']) * 1000:.0f} mm" if test in TRANSLATION_TESTS else f"{np.degrees(np.linalg.norm(t['r'])):.1f}°"

    lines = [f"# Controller tuning ({stamp})", "",
             f"How far each robot's hand moves for the same command, compared with the Panda (the reference: the demos are "
             f"Panda commands). Error = difference from the Panda's movement / the Panda's movement, at the end of the move or after 1 s of holding, whichever is larger; sideways slip counts. "
             f"Pass: every test within {PASS_MAX:.0%}, mean within {PASS_MEAN:.0%}. Tests start from the home pose after a "
             f"reset of `{TASK}` (seed {SEED}), never from a bank start. Script: `scripts/tune_controllers.py`.", "",
             "## Result", "", "| Robot | Stiffness (position, rotation) | Worst test | Mean | Pass | Demo path off the Panda's (mean / worst clip) | Hold-still drift |",
             "|---|---|---|---|---|---|---|"]
    for robot, entry in report["robots"].items():
        for label in ("default", "tuned"):
            e = entry[label]
            if label == "tuned" and not entry["changed"]:
                continue
            lines.append(f"| {robot} {'(now)' if label == 'default' else '(proposed)'} | {e['kp'][0]:.0f}, {e['kp'][1]:.0f} | "
                         f"{e['worst']:.0%} | {e['mean']:.0%} | {'yes' if e['passes'] else 'no'} | "
                         f"{e['demo_path_deviation_m']['mean'] * 1000:.1f} / {e['demo_path_deviation_m']['worst'] * 1000:.1f} mm | "
                         f"{e['drift_m'] * 1000:.1f} mm |")
    lines += ["", "## Each test", "", "Movement (and error vs the Panda).", ""]
    header = ["Test", "Panda"]
    for robot, entry in report["robots"].items():
        header += [f"{robot} now"] + ([f"{robot} proposed"] if entry["changed"] else [])
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for test in list(TRANSLATION_TESTS) + list(ROTATION_TESTS):
        row = [test, amount(test, report["panda"]["tests"][test])]
        for robot, entry in report["robots"].items():
            for label in ("default", "tuned") if entry["changed"] else ("default",):
                e = entry[label]
                row.append(f"{amount(test, e['tests'][test])} ({e['errors'][test]:.0%})")
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "Joint-limit hits during the tests: " + "; ".join(
        f"{r} {l}: {', '.join(e[l]['joint_limit_tests']) or 'none'}" for r, e in report["robots"].items()
        for l in (("default", "tuned") if e["changed"] else ("default",)))]
    (out / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
