#!/usr/bin/env python3
"""Write configs/benchmark/benchmark_manifest.json (spec §12): hashes of everything a score depends on.

Run after every setup gate has passed. Gate folders default to the latest results of each gate script.
  /mnt/data-hdd/cross_robot_real2sim_data/envs/bench-v1/bin/python -I scripts/build_manifest.py
Check only:  ... scripts/build_manifest.py --verify
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

GATES = {  # gate name -> results folder prefix
    "source_replay": "source_replay_",
    "robot_placement": "scene_calibration_",
    "gr1_posture": "gr1_posture_",
    "robot_checks": "robot_checks_",
    "start_banks": "start_banks_",
    "achievability": "achievability_",
}


def latest(prefix: str) -> str:
    found = sorted(p for p in (ROOT / "results").glob(f"{prefix}*") if (p / "summary.json").exists() or (p / "README.md").exists())
    if not found:
        raise SystemExit(f"no results/{prefix}*: run that gate first")
    return str(found[-1].relative_to(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    from cross_robot_real2sim.standard_bench import manifest

    if args.verify:
        print(json.dumps(manifest.verify(), indent=2))
        return
    built = manifest.build({name: latest(prefix) for name, prefix in GATES.items()})
    manifest.MANIFEST_PATH.write_text(json.dumps(built, indent=2) + "\n")
    print(json.dumps(dict(written=str(manifest.MANIFEST_PATH.relative_to(ROOT)), cells=len(built["cells"]),
                          files=sum(map(len, built["files"].values())), gates=built["gates"]), indent=2))


if __name__ == "__main__":
    main()
