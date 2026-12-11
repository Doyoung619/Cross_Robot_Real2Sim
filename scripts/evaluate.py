#!/usr/bin/env python3
"""Score a submission on one (task, robot) cell (spec §10).

Writes <data disk>/submissions/<method>/eval_<task>_<robot>_<UTC>/ (shared by everyone; --out to change).

Run with the benchmark's Python:
  /mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python -I scripts/evaluate.py \
      --submission examples/benchmark_policy/submission.yaml --task turn_on_the_stove --robot ur5e
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--submission", required=True, help="the method's submission.yaml")
    parser.add_argument("--task", required=True, help="benchmark task, e.g. turn_on_the_stove or libero_90/KITCHEN_SCENE6_close_the_microwave")
    parser.add_argument("--robot", required=True, choices=["panda", "ur5e", "gr1_fixed"])
    parser.add_argument("--checkpoint", default=None, help="passed to the method's factory")
    parser.add_argument("--training-seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=None, help="K the checkpoint was adapted with (label)")
    parser.add_argument("--videos", type=int, default=0, help="save GIFs of the first N episodes")
    parser.add_argument("--limit", type=int, default=None, help="only the first N starts (for testing)")
    parser.add_argument("--out", default=None, help="result folder (default: the shared submissions folder)")
    parser.add_argument("--allow-unsealed", action="store_true",
                        help="development run: go on if the benchmark manifest check fails (result marked sealed: false)")
    args = parser.parse_args()

    from datetime import datetime, timezone

    from cross_robot_real2sim.standard_bench import runtime as rt
    from cross_robot_real2sim.standard_bench.episode import Submission
    from cross_robot_real2sim.standard_bench.evaluate import evaluate

    submission = Submission.load(args.submission)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out or rt.DATA_ROOT / "submissions" / submission.method
               / f"eval_{args.task.replace('/', '__')}_{args.robot}_{stamp}")
    summary = evaluate(args.task, args.robot, submission, args.checkpoint,
                       args.training_seed, args.budget, out_dir=out, videos=args.videos, limit=args.limit,
                       allow_unsealed=args.allow_unsealed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
