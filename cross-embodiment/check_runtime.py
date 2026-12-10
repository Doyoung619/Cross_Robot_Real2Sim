"""Check a staged runtime and optional plate-pushing replay inputs without stepping physics."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

from bowl_experiment import WEIGHT_SHA
from cross_robot_real2sim.benchmark.core import digest, dump
from cross_robot_real2sim.benchmark.gr1 import ASSET
from vla_pilot_common import DATASET, MATERIALS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checksums", action="store_true")
    parser.add_argument("--plate-prior-run", type=Path, help="Also check the staged plate dataset and STRAP-DINO inputs")
    args = parser.parse_args()
    if not (Path.cwd() / "stdout.log").is_file():
        raise RuntimeError("Launch the runtime check with run.sh")
    libero = MATERIALS / "hf_libero-0.1.3/libero/libero"
    weights = MATERIALS / "model/model.safetensors"
    required = [
        MATERIALS / "assets",
        MATERIALS / "deps/lerobot/policies/smolvla/modeling_smolvla.py",
        MATERIALS / "sim_deps/robosuite",
        libero / "bddl_files/libero_goal/put_the_bowl_on_the_plate.bddl",
        MATERIALS / "model/config.json",
        weights,
        MATERIALS / "model/policy_preprocessor_step_5_normalizer_processor.safetensors",
        MATERIALS / "backbone/config.json",
        MATERIALS / "backbone/tokenizer.json",
        ASSET,
    ]
    expected = {weights: WEIGHT_SHA}
    if args.plate_prior_run:
        config = json.loads(Path(__file__).with_name("first-pilot.json").read_text())
        adapter = args.plate_prior_run / config["strap_dino_frozen"]["relative_path"]
        required.extend([
            DATASET, adapter,
            libero / "bddl_files/libero_goal/push_the_plate_to_the_front_of_the_stove.bddl",
            args.plate_prior_run / "protocol.json", args.plate_prior_run / "states/evaluation.json",
        ])
        expected.update({DATASET: config["source_hdf5_sha256"], adapter: config["strap_dino_frozen"]["sha256"]})
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing runtime inputs:\n" + "\n".join(missing))
    hashes = {str(ASSET): digest(ASSET)}
    if args.checksums:
        for path, checksum in expected.items():
            hashes[str(path)] = digest(path)
            if hashes[str(path)] != checksum:
                raise RuntimeError(f"Unexpected checksum for {path}")
    report = {
        "inputs_present": len(required),
        "runtime": str(MATERIALS),
        "asset_sha256": hashes,
        "base_packages": {name: version(name) for name in ("torch", "torchvision", "mujoco", "robosuite", "numpy", "scipy")},
    }
    dump(Path.cwd() / "runtime_check.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
