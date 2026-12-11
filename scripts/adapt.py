#!/usr/bin/env python3
"""Run ONE counted practice episode on a robot (spec §7.2) and save it to the run folder.

The run folder's budget K is fixed the first time it is used; once K episodes are used, this refuses.
Each call writes <run-dir>/episodes/<n>.npz (observations, actions, success; privileged state if the
submission declares it) for the method's own training code to read.

  /mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python -I scripts/adapt.py \
      --run-dir runs/my_method/put_the_bowl_on_the_plate/ur5e/K4_seed0 --budget 4 \
      --submission my_method/submission.yaml --task put_the_bowl_on_the_plate --robot ur5e --start 0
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
    parser.add_argument("--budget", type=int, default=None, help="K in {0,10,20,...,100}; omit on panda")
    parser.add_argument("--start", type=int, required=True, help="adaptation start index (0-99)")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--training-seed", type=int, default=0)
    args = parser.parse_args()

    from cross_robot_real2sim.standard_bench.adapt import adapt_once
    from cross_robot_real2sim.standard_bench.episode import Submission

    result = adapt_once(args.run_dir, args.task, args.robot, args.budget, Submission.load(args.submission),
                        args.start, args.checkpoint, args.training_seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
