"""Pre-registered Panda source screen and separate data collection for bowl-on-plate."""
import argparse
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=int, default=20)
    parser.add_argument("--calibration", type=int, default=6)
    parser.add_argument("--source-horizon", type=int, default=300)
    args = parser.parse_args()
    if args.validation < 1 or args.calibration < 1 or not 1 <= args.source_horizon <= 300:
        parser.error("Positive episode counts and a horizon at most 300 are required")
    start = time.monotonic()
    root = Path.cwd()
    if not (root / "stdout.log").is_file():
        raise RuntimeError("Expected the verified HDD run directory")
    from vla_pilot_common import bootstrap

    bootstrap()
    import numpy as np
    import torch
    from bowl_task import PANDA, TASK, make_env, make_contract, reset_seeded, rollout
    from cross_robot_real2sim.benchmark.core import digest
    from panda_profile import dump, event
    from vla_pilot_common import MATERIALS
    from vla_pilot_learning import load_model

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable for source policy")
    protocol = {
        "task": TASK, "source": PANDA, "control_hz": 20,
        "horizon": args.source_horizon, "success_hold_steps": 20,
        "source_checkpoint_sha256": digest(MATERIALS / "model/model.safetensors"),
        "validation_seeds": list(range(821600, 821600 + args.validation)),
        "calibration_seeds": list(range(821800, 821800 + args.calibration)),
        "gate": {"n": 20, "minimum_successes": 16},
        "source_calibration_role": "source-response fits and successful ECG chunks only",
    }
    dump(root / "protocol.json", protocol)
    stage = time.monotonic()
    policy = load_model()
    contract = make_contract(policy)
    model_load = time.monotonic() - stage
    env = make_env(PANDA, root)
    rows = []
    ledger = root / "source_episodes.jsonl"
    try:
        for role in ("validation", "calibration"):
            folder = root / role
            folder.mkdir()
            for index, seed in enumerate(protocol[f"{role}_seeds"]):
                row = {"role": role, "index": index, "reset_seed": seed, "policy_seed": seed + 100000}
                event(ledger, event="started", **row)
                try:
                    reset_seeded(env, seed)
                    result, trajectory = rollout(
                        env, PANDA, policy, contract, row["policy_seed"],
                        f"{role}-{index:03d}", horizon=args.source_horizon,
                        video=folder / "first.mp4" if index == 0 else None,
                    )
                except Exception as error:
                    event(ledger, event="failed", **row, error=repr(error))
                    raise
                row.update(result)
                if role == "calibration":
                    trace = folder / f"episode-{index:03d}.npz"
                    np.savez_compressed(trace, **trajectory)
                    row["trajectory"] = str(trace.relative_to(root))
                dump(folder / f"episode-{index:03d}.json", row)
                rows.append(row)
                event(ledger, event="finished", **row)
    finally:
        env.close()
    validation_successes = sum(row["success"] for row in rows if row["role"] == "validation")
    calibration_successes = sum(row["success"] for row in rows if row["role"] == "calibration")
    result = {
        "validation_successes": validation_successes, "validation_episodes": args.validation,
        "calibration_successes": calibration_successes, "calibration_episodes": args.calibration,
        "source_gate_passed": validation_successes >= 16 if args.validation == 20 else None,
        "model_load_seconds": model_load, "wall_seconds": time.monotonic() - start,
    }
    dump(root / "results.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
