#!/usr/bin/env python3
"""Run ONE counted practice episode on a robot (spec §7.2) and save it to the run folder.

The run folder's task, robot, budget, method, access level, training seed and benchmark manifest are fixed
the first time it is used; a later call with any other value is refused, and so is a call once the budget
is used up. Practice is nested (spec §7.2): one budget-100 run per (task, robot, training seed); the
checkpoint for K learns only from its first K episodes. Starts are used in order: episode n runs from
adaptation start n (0, 1, 2, ...). Like evaluation, every call checks the benchmark manifest first.
Each call writes <run-dir>/episodes/<n>.npz (observations, actions, success; privileged state if the
submission declares it) for the method's own training code to read.

  /mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python -I scripts/adapt.py \
      --run-dir runs/my_method/turn_on_the_stove/ur5e/seed0 --budget 100 \
      --submission my_method/submission.yaml --task turn_on_the_stove --robot ur5e --start 0
  (--starts 0-9 runs ten episodes with the same checkpoint in one call)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--robot", required=True, choices=["panda", "ur5e", "gr1_fixed"])
    parser.add_argument("--budget", type=int, default=None, help="the run's budget, one of {0,10,20,50,100} (nested practice: 100); omit on panda")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--start", type=int, help="adaptation start index (0-99): the run's next episode number")
    where.add_argument("--starts", help="a range A-B (inclusive) starting at the run's next episode: several "
                                        "episodes with the same checkpoint, one policy process; refused if "
                                        "more than the budget left")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--training-seed", type=int, default=0, help="fixed per run folder")
    parser.add_argument("--allow-unsealed", action="store_true",
                        help="development run: go on if the benchmark manifest check fails (ledger marked "
                             "sealed: false; such a run never mixes with sealed episodes)")
    args = parser.parse_args()

    from cross_robot_real2sim.standard_bench.adapt import AdaptationRun, adapt_once
    from cross_robot_real2sim.standard_bench.episode import Submission, close_policy, open_policy

    submission = Submission.load(args.submission)
    if args.start is not None:
        result = adapt_once(args.run_dir, args.task, args.robot, args.budget, submission,
                            args.start, args.checkpoint, args.training_seed, args.allow_unsealed)
        print(json.dumps(result, indent=2))
        return
    first, _, last = args.starts.partition("-")
    starts = list(range(int(first), int(last or first) + 1))
    run = AdaptationRun(args.run_dir, args.task, args.robot, args.budget, submission, args.training_seed,
                        args.allow_unsealed)
    run.check_next(starts[0], len(starts))
    policy = open_policy(submission, args.checkpoint, Path(args.run_dir) / "policy.log")
    try:
        for start in starts:
            result = run.adapt(start, policy)
            result.pop("data")
            print(json.dumps(dict(result, used=run.used, budget=args.budget)), flush=True)
    finally:
        close_policy(policy)


if __name__ == "__main__":
    main()
