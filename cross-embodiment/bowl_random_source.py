"""Collect unpaired Panda transitions for DCC and ECC using bounded random commands."""
import argparse
from pathlib import Path

import numpy as np

from bowl_task import HORIZON, PANDA, TASK, make_env, reset_seeded, rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("A positive source episode count is required")
    root = Path.cwd()
    if not (root / "stdout.log").is_file():
        raise RuntimeError("Expected the verified HDD run directory")
    from vla_pilot_common import bootstrap

    bootstrap()
    from panda_profile import dump, event
    data_path = root / "trajectories"
    data_path.mkdir()
    dump(root / "protocol.json", {
        "task": TASK, "source": PANDA, "horizon": HORIZON, "episodes": args.episodes,
        "collector": "independent uniform 7D OSC commands in [-1, 1]",
        "reset_seeds_begin": 824000, "action_seeds_begin": 3124000,
    })
    ledger = root / "source_random.jsonl"
    env = make_env(PANDA, root)
    try:
        for index in range(args.episodes):
            episode_id = f"source-random-{index:03d}"
            path = data_path / f"{episode_id}.npz"
            row = dict(episode_id=episode_id, reset_seed=824000 + index, policy_seed=3124000 + index,
                       trajectory=str(path.relative_to(root)))
            event(ledger, event="started", **row)
            try:
                reset_seeded(env, row["reset_seed"])
                metrics, trace = rollout(env, PANDA, None, None, row["policy_seed"], episode_id)
                np.savez_compressed(path, **trace)
            except Exception as error:
                event(ledger, event="failed", **row, error=repr(error))
                raise
            event(ledger, event="finished", **row, **metrics)
    finally:
        env.close()
    dump(root / "completed.json", {"episodes": args.episodes})


if __name__ == "__main__":
    main()
