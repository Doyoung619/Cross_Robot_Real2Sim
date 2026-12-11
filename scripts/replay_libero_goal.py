#!/usr/bin/env python3
"""Replay the benchmark tasks' Panda demos in the pinned benchmark build (spec §9.3, source check).

Default tasks: runtime.TASKS (any LIBERO task can be given with --tasks suite/stem). Also reports demo
lengths, used for the per-task horizon (spec §10).

For every demo: open the task from its BDDL file, set the recorded initial state, step
every recorded action, and record whether the task succeeds. Also checks that the
controller config the environment uses equals the one stored in the demo files, and that
replaying the same demo twice gives bitwise-identical simulator states.

Run with the shared environment:
    /mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python -I scripts/replay_libero_goal.py
Writes results/source_replay_<UTC>/ (per-task JSON, summary.json, README.md).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PASS_MARK = 40  # of 50 demos per task (spec §9.3)


def replay(env, group) -> dict:
    import numpy as np
    from cross_robot_real2sim.standard_bench import runtime as rt

    states, actions = group["states"][()], group["actions"][()]
    # Rebuild the recorded scene: fixture placement is in the model, not in the state vector.
    rt.restore_recorded_scene(env, group.attrs["model_file"], states[0])
    if env.get_sim_state().shape != states[0].shape:
        raise RuntimeError(f"state size {env.get_sim_state().shape} != recorded {states[0].shape}")
    trajectory, first_success, max_dev = [], None, 0.0
    for t, action in enumerate(actions):
        env.step(action)
        state = env.get_sim_state()
        trajectory.append(state.copy())
        if t + 1 < len(states):
            max_dev = max(max_dev, float(np.max(np.abs(state[1:] - states[t + 1][1:]))))
        if first_success is None and env.check_success():
            first_success = t + 1
    final_success = bool(env.check_success())
    env.set_init_state(states[-1])
    return dict(steps=len(actions), success=first_success is not None, first_success_step=first_success,
                final_step_success=final_success, max_state_deviation=max_dev,
                recorded_final_state_satisfies_goal=bool(env.check_success()),
                trajectory=np.stack(trajectory))


def run_task(task: str) -> dict:
    import h5py
    import numpy as np
    import robosuite as suite
    from cross_robot_real2sim.standard_bench import runtime as rt

    rt.bootstrap()
    started = time.monotonic()
    env = rt.make_task_env(task)
    with h5py.File(rt.demo_path(task), "r") as handle:
        data = handle["data"]
        stored = json.loads(data.attrs["env_args"])["env_kwargs"]
        used = suite.load_controller_config(default_controller="OSC_POSE")
        controller_match = json.loads(json.dumps(used)) == stored["controller_configs"]
        freq_match = stored["control_freq"] == rt.CONTROL_FREQ
        names = sorted(data, key=lambda s: int(s.split("_")[-1]))
        demos, first_trajectory = [], None
        for name in names:
            result = replay(env, data[name])
            if name == names[0]:
                first_trajectory = result["trajectory"]
            result.pop("trajectory")
            demos.append(dict(demo=name, **result))
        again = replay(env, data[names[0]])["trajectory"]
        deterministic = bool(np.array_equal(first_trajectory, again))
    successes = sum(d["success"] for d in demos)
    return dict(
        task=task, demos=len(demos), successes=successes, passed=successes >= PASS_MARK and controller_match,
        final_step_successes=sum(d["final_step_success"] for d in demos),
        recorded_final_states_satisfying_goal=sum(d["recorded_final_state_satisfies_goal"] for d in demos),
        controller_config_matches_dataset=controller_match, control_freq_matches_dataset=freq_match,
        controller_config_used=used, deterministic_repeat=deterministic,
        max_state_deviation_median=float(np.median([d["max_state_deviation"] for d in demos])),
        failed_demos=[d["demo"] for d in demos if not d["success"]],
        demo_length=dict(max=max(d["steps"] for d in demos), p98=float(np.percentile([d["steps"] for d in demos], 98)),
                         median=float(np.median([d["steps"] for d in demos]))),
        seconds=round(time.monotonic() - started, 1), per_demo=demos,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="*", help="tasks (default: runtime.TASKS)")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    from cross_robot_real2sim.standard_bench import runtime as rt

    tasks = args.tasks or list(rt.TASKS)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or ROOT / "results" / f"source_replay_{stamp}"
    (out / "tasks").mkdir(parents=True, exist_ok=True)

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)), mp_context=context) as pool:
        results = list(pool.map(run_task, tasks))

    for r in results:
        (out / "tasks" / f"{r['task'].replace('/', '__')}.json").write_text(json.dumps(r, indent=2) + "\n")
        print(json.dumps({k: r[k] for k in ("task", "successes", "demos", "passed", "controller_config_matches_dataset",
                                             "deterministic_repeat", "failed_demos")}), flush=True)

    import importlib.metadata as md
    summary = dict(
        created_utc=stamp, pass_mark=f">= {PASS_MARK}/50 per task", all_passed=all(r["passed"] for r in results),
        all_deterministic=all(r["deterministic_repeat"] for r in results),
        total_successes=sum(r["successes"] for r in results), total_demos=sum(r["demos"] for r in results),
        versions={p: md.version(p) for p in ("robosuite", "mujoco", "hf-libero", "numpy")},
        python=sys.executable, paths=rt.paths(),
        tasks=[{k: r[k] for k in ("task", "successes", "demos", "passed", "final_step_successes",
                                  "recorded_final_states_satisfying_goal", "controller_config_matches_dataset",
                                  "control_freq_matches_dataset", "deterministic_repeat",
                                  "max_state_deviation_median", "failed_demos", "demo_length", "seconds")} for r in results],
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    rows = "\n".join(
        f"| {r['task']} | {r['successes']}/{r['demos']} | {'pass' if r['passed'] else 'FAIL'} | "
        f"{'yes' if r['controller_config_matches_dataset'] else 'NO'} | {'yes' if r['deterministic_repeat'] else 'NO'} | "
        f"{r['max_state_deviation_median']:.2e} | {r['demo_length']['median']:.0f} / {r['demo_length']['p98']:.0f} / {r['demo_length']['max']} | "
        f"{', '.join(r['failed_demos']) or '-'} |" for r in results)
    (out / "README.md").write_text(
        f"# Source replay check ({stamp})\n\n"
        "Recorded Panda actions replayed from each demo's recorded initial state in the pinned build "
        f"(robosuite {summary['versions']['robosuite']}, MuJoCo {summary['versions']['mujoco']}, "
        f"hf-libero {summary['versions']['hf-libero']}). Success = LIBERO goal predicate true at any step. "
        f"Pass mark {PASS_MARK}/50 per task (spec §9.3).\n\n"
        f"**Total: {summary['total_successes']}/{summary['total_demos']}. "
        f"All tasks passed: {summary['all_passed']}. All deterministic: {summary['all_deterministic']}.**\n\n"
        "| Task | Replay success | Result | Controller matches data | Repeat identical | "
        "Median max state deviation | Demo length (median / 98th pct / max steps) | Failed demos |\n|---|---|---|---|---|---|---|---|\n" + rows + "\n")
    print(json.dumps(dict(out=str(out), all_passed=summary["all_passed"],
                          total=f"{summary['total_successes']}/{summary['total_demos']}")), flush=True)


if __name__ == "__main__":
    main()
