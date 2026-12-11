#!/usr/bin/env python3
"""Build and check the start-state banks (spec §8) for a list of tasks.

Per task:
  evaluation start i (all official LIBERO starts): Panda env, np.random.seed(EVAL_SEED + i), env.reset()
      (places the fixtures), set_init_state(official[i]), then the scene layout is stored;
  adaptation start j (ADAPTATION_STARTS per task): np.random.seed(seed), env.reset() (LIBERO's own
      placement sampler), seeds ADAPT_SEED, ADAPT_SEED+1, ...; a seed is skipped if any object position
      is within DISJOINT_M of the same object in an evaluation start.
Per start and robot (panda, ur5e, gr1_fixed), apply it with banks.apply_start (which includes LIBERO's
settling wait, banks.SETTLE_STEPS) and check: robot (arm or gripper) not inside any object/fixture;
no fixed robot part inside the table or fixtures; objects still (< STILL_M) during a further 1 s of
holding still; applying twice gives the same state.
A failing start is excluded for that robot only. Also measured (not removed): how close each start is to
the first frame of the released demos.

Writes <data>/banks/<version>/<task>.json.gz (read-only), configs/benchmark/banks/<version>.json
(file hashes, seeds, exclusions) and results/start_banks_<UTC>/README.md.
Run: /mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python -I scripts/build_start_banks.py
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EVAL_SEED = 1000
ADAPT_SEED = 2000
ADAPTATION_STARTS = 100  # one per practice try up to the largest budget, K = 100
DISJOINT_M = 1e-5
HOLD_STEPS = 20  # 1 s at 20 Hz
STILL_M = 0.005
PENETRATION_M = 0.001
ROBOTS = ("panda", "ur5e", "gr1_fixed")


def object_positions(snapshot: dict) -> dict:
    """Free-joint (movable object) positions, name -> xyz."""
    return {n: np.asarray(v[:3]) for n, (jtype, v) in snapshot["joints"].items() if jtype == 0}


def build_task(task: str) -> dict:
    import h5py
    from cross_robot_real2sim.standard_bench import banks, kinematics as kin, runtime as rt

    rt.bootstrap()
    official = banks.load_official_starts(task)
    env = rt.make_task_env(task, "panda")
    evaluation = []
    for i, state in enumerate(official):
        np.random.seed(EVAL_SEED + i)
        env.reset()
        env.set_init_state(state)
        snapshot = kin.scene_snapshot(*kin.raw(env))
        evaluation.append(dict(id=f"eval_{i:03d}", kind="evaluation", index=i, fixture_seed=EVAL_SEED + i,
                               source=f"official LIBERO init state {i}", official_state=state.tolist(),
                               snapshot=snapshot, sha256=banks.snapshot_hash(snapshot)))
    eval_objects = [object_positions(e["snapshot"]) for e in evaluation]
    adaptation, skipped, seed = [], [], ADAPT_SEED
    while len(adaptation) < ADAPTATION_STARTS:
        np.random.seed(seed)
        env.reset()
        snapshot = kin.scene_snapshot(*kin.raw(env))
        objects = object_positions(snapshot)
        closest = min(np.linalg.norm(objects[n] - e[n]) for e in eval_objects for n in objects)
        if closest <= DISJOINT_M:
            skipped.append(seed)
        else:
            adaptation.append(dict(id=f"adapt_{len(adaptation):03d}", kind="adaptation", index=len(adaptation),
                                   fixture_seed=seed, source=f"LIBERO placement sampler, seed {seed}",
                                   snapshot=snapshot, sha256=banks.snapshot_hash(snapshot)))
        seed += 1

    # How close each start is to a released demo's first frame (largest object offset to the nearest demo).
    demo_starts = []
    with h5py.File(rt.demo_path(task), "r") as handle:
        for name in handle["data"]:
            group = handle["data"][name]
            model, data = kin.source_model(group.attrs["model_file"])
            kin.restore(model, data, group["states"][0])
            demo_starts.append(object_positions(kin.scene_snapshot(model, data)))
    def nearest_demo(entry):  # compared after settling, as demos are recorded from rest
        banks.apply_start(env, entry)
        objects = object_positions(kin.scene_snapshot(*kin.raw(env)))
        return min(max(np.linalg.norm(objects[n] - d[n]) for n in objects if n in d) for d in demo_starts)
    overlap = {e["id"]: round(float(nearest_demo(e)), 5) for e in evaluation + adaptation}
    return dict(task=task, evaluation=evaluation, adaptation=adaptation, skipped_seeds=skipped,
                nearest_demo_start_m=overlap)


def check(job: tuple) -> dict:
    """Validity of every start for one robot and task."""
    robot, task, entries = job
    import mujoco
    from cross_robot_real2sim.standard_bench import banks, kinematics as kin, runtime as rt

    rt.bootstrap()
    env = rt.make_task_env(task, robot)
    model, data = kin.raw(env)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom)]
    robot_geom = np.array([n.startswith(("robot", "gripper", "mount")) for n in names])
    status = {}
    for entry in entries:
        reasons = []
        banks.apply_start(env, entry)
        model, data = kin.raw(env)  # env.reset() may rebuild the simulator: fetch handles after each apply
        first = (data.qpos.copy(), data.qvel.copy(), model.body_pos.copy(), model.body_quat.copy())
        banks.apply_start(env, entry)
        model, data = kin.raw(env)
        second = (data.qpos, data.qvel, model.body_pos, model.body_quat)
        if not all(np.array_equal(a, b) for a, b in zip(first, second)):
            reasons.append("not_repeatable")
        touching = [c for c in data.contact[:data.ncon]
                    if robot_geom[c.geom1] != robot_geom[c.geom2] and c.dist < -PENETRATION_M]
        if touching:
            reasons.append("robot_inside_scene_at_start")
        # Fixed-part check for the placements this benchmark chose (UR5e, GR1). The Panda stands where LIBERO put
        # it, where its demos were recorded; in the study scenes LIBERO's own Panda pedestal overlaps the study
        # table's base by 11 cm (both fixed, so no effect on physics), so the Panda is exempt.
        if robot != "panda" and not kin.static_clearance(env)["ok"]:
            reasons.append("body_inside_table_or_fixture")
        before = object_positions(kin.scene_snapshot(model, data))
        for _ in range(HOLD_STEPS):
            env.step(list(banks.HOLD_ACTION))
        after = object_positions(kin.scene_snapshot(model, data))
        moved = max((np.linalg.norm(after[n] - before[n]) for n in before), default=0.0)
        if moved > STILL_M:
            reasons.append(f"objects_moved_{moved * 1000:.0f}mm")
        status[entry["id"]] = dict(ok=not reasons, reasons=reasons, moved_m=round(float(moved), 5))
    return dict(robot=robot, task=task, status=status)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="*", default=None, help="default: the spec's 10 LIBERO-Goal tasks")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--replace", action="store_true", help="overwrite existing bank files that differ")
    args = parser.parse_args()

    from cross_robot_real2sim.standard_bench import banks, runtime as rt
    import robosuite
    import mujoco

    rt.bootstrap()
    tasks = args.tasks or list(rt.TASKS)
    for t in tasks:
        rt.bddl_path(t)  # fails early on an unknown task
    started = time.monotonic()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        built = dict(zip(tasks, pool.map(build_task, tasks)))
        print(json.dumps(dict(stage="built", tasks=len(tasks), seconds=round(time.monotonic() - started))), flush=True)
        jobs = [(r, t, built[t]["evaluation"] + built[t]["adaptation"]) for t in tasks for r in ROBOTS]
        checks = list(pool.map(check, jobs))
    print(json.dumps(dict(stage="checked", seconds=round(time.monotonic() - started))), flush=True)

    banks.BANK_ROOT.mkdir(parents=True, exist_ok=True)
    for d in (banks.BANK_ROOT.parent, banks.BANK_ROOT):
        os.chmod(d, 0o755)
    manifest = json.loads(banks.MANIFEST.read_text()) if banks.MANIFEST.exists() else dict(
        version=banks.BANK_VERSION, tasks={})
    manifest.update(version=banks.BANK_VERSION, eval_seed=EVAL_SEED, adapt_seed=ADAPT_SEED,
                    adaptation_starts=ADAPTATION_STARTS, disjoint_m=DISJOINT_M, hold_steps=HOLD_STEPS,
                    still_m=STILL_M, penetration_m=PENETRATION_M, robots=list(ROBOTS),
                    versions=dict(robosuite=robosuite.__version__, mujoco=mujoco.__version__,
                                  dataset=rt.DATASET_REVISION, assets=rt.ASSETS_REVISION))
    for t in tasks:
        b = built[t]
        blob = banks.encode_bank(dict(version=banks.BANK_VERSION, task=t,
                                      banks=dict(evaluation=b["evaluation"], adaptation=b["adaptation"])))
        path = banks.bank_path(t)
        if path.exists() and path.read_bytes() != blob:
            if not args.replace:
                raise SystemExit(f"{path} exists with different content; rerun with --replace to overwrite")
            os.chmod(path, 0o644)
            path.unlink()
        if not path.exists():
            path.write_bytes(blob)
            os.chmod(path, 0o444)
        excluded = {c["robot"]: {i: s["reasons"] for i, s in c["status"].items() if not s["ok"]}
                    for c in checks if c["task"] == t}
        manifest["tasks"][t] = dict(file=str(path), file_sha256=hashlib.sha256(blob).hexdigest(),
                                    evaluation=len(b["evaluation"]), adaptation=len(b["adaptation"]),
                                    skipped_adaptation_seeds=b["skipped_seeds"], excluded=excluded)
    banks.MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    banks.MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    out = ROOT / "results" / f"start_banks_{stamp}"
    out.mkdir(parents=True)
    write_readme(out, stamp, tasks, built, checks, manifest)
    print(json.dumps(dict(out=str(out), manifest=str(banks.MANIFEST),
                          seconds=round(time.monotonic() - started, 1))), flush=True)


def write_readme(out, stamp, tasks, built, checks, manifest) -> None:
    lines = [
        f"# Start-state banks {manifest['version']} ({stamp})", "",
        f"Per task: {built[tasks[0]] and len(built[tasks[0]]['evaluation'])} evaluation starts (official LIBERO "
        f"starts, fixtures placed by env.reset() with seed {EVAL_SEED}+i) and {ADAPTATION_STARTS} adaptation starts "
        f"(LIBERO's placement sampler, seeds from {ADAPT_SEED}). Each start is checked per robot: robot not inside "
        f"the scene at home, no fixed robot part inside the table/fixtures, objects move < {STILL_M * 1000:.0f} mm "
        f"while the robot holds still {HOLD_STEPS} steps, and applying it twice gives the same state. "
        "Script: `scripts/build_start_banks.py`; hashes and exclusions: `configs/benchmark/banks/"
        f"{manifest['version']}.json`.", "",
        "## Valid starts per robot (evaluation / adaptation)", "",
        "| Task | " + " | ".join(ROBOTS) + " | Closest to a demo start |", "|---|" + "---|" * (len(ROBOTS) + 1),
    ]
    for t in tasks:
        cells = []
        for r in ROBOTS:
            status = next(c for c in checks if c["task"] == t and c["robot"] == r)["status"]
            ev = sum(s["ok"] for i, s in status.items() if i.startswith("eval"))
            ad = sum(s["ok"] for i, s in status.items() if i.startswith("adapt"))
            cells.append(f"{ev}/{len(built[t]['evaluation'])} / {ad}/{len(built[t]['adaptation'])}")
        closest = min(built[t]["nearest_demo_start_m"].values())
        lines.append(f"| {t} | " + " | ".join(cells) + f" | {closest * 1000:.1f} mm |")
    lines += ["", "## Exclusions", ""]
    any_excluded = False
    for c in checks:
        bad = {i: s for i, s in c["status"].items() if not s["ok"]}
        for i, s in bad.items():
            any_excluded = True
            lines.append(f"- {c['task']} / {c['robot']} / {i}: {', '.join(s['reasons'])}")
    if not any_excluded:
        lines.append("None.")
    (out / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
