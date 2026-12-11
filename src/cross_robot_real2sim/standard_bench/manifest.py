"""Benchmark manifest: one file that pins everything a score depends on (spec §12).

configs/benchmark/benchmark_manifest.json holds SHA-256 hashes of
- the pinned package list (requirements-bench.lock);
- the benchmark code (src/cross_robot_real2sim/standard_bench/*.py);
- the robot models (GR1 source model, robosuite's UR5e/Panda/gripper files) and robot settings files;
- the task files (BDDL) of the benchmark tasks;
- the dataset (its checksums.sha256 list; each demo file is checked against it when downloaded);
- the start-bank manifest and every bank file;
- the setup-gate results (results/<gate>_<UTC>/summary.json, or README.md);
plus the list of scored cells (task x robot). evaluate() checks all of it before running (verify());
any difference refuses the run, unless the caller allows an unsealed (development) run.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import banks, runtime as rt

MANIFEST_PATH = rt.REPO_ROOT / "configs" / "benchmark" / "benchmark_manifest.json"
MANIFEST_VERSION = "1"
ROBOTS = ("panda", "ur5e", "gr1_fixed")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    path = Path(path)
    for root, name in ((rt.REPO_ROOT, "repo"), (rt.DATA_ROOT, "data")):
        try:
            return f"{name}:{path.relative_to(root)}"
        except ValueError:
            pass
    return str(path)


def _robosuite_models() -> list[Path]:
    import robosuite

    base = Path(robosuite.__file__).parent / "models" / "assets"
    return sorted([*(base / "robots" / "ur5e").glob("*.xml"), *(base / "robots" / "panda").glob("*.xml"),
                   base / "grippers" / "robotiq_gripper_85.xml", base / "grippers" / "panda_gripper.xml"])


def tracked_files() -> dict[str, list[Path]]:
    """The files the manifest pins, by group."""
    from . import robots

    code = sorted((Path(__file__).parent).glob("*.py"))
    return {
        "packages": [rt.REPO_ROOT / "requirements-bench.lock"],
        "code": code,
        "robot_models": [robots.GR1_SOURCE, *_robosuite_models()],
        "robot_settings": sorted(robots.CALIBRATION_DIR.glob("*.json")),
        "tasks": [rt.bddl_path(t) for t in rt.TASKS],
        "dataset": [rt.DATASET_DIR / "checksums.sha256"],
        "banks": [banks.MANIFEST, *(banks.bank_path(t) for t in rt.TASKS)],
    }


def gate_file(folder: str) -> Path:
    """The result file of a setup gate: summary.json, or README.md for gates whose numbers live elsewhere
    (the start banks: their hashes and exclusions are in the bank manifest, hashed under `banks`)."""
    folder = rt.REPO_ROOT / folder
    return folder / "summary.json" if (folder / "summary.json").exists() else folder / "README.md"


def build(gates: dict[str, str]) -> dict:
    """Manifest for the current files. `gates`: gate name -> results folder (relative to the repo)."""
    dataset_lines = (rt.DATASET_DIR / "checksums.sha256").read_text().splitlines()
    demo_hashes = {}
    for t in rt.TASKS:
        suite, stem = rt.split_task(t)
        name = f"{suite}/{stem}_demo.hdf5"
        demo_hashes[t] = next(line.split()[0] for line in dataset_lines if line.endswith(name))
    return dict(
        manifest_version=MANIFEST_VERSION, bank_version=banks.BANK_VERSION, versions=rt.VERSIONS,
        dataset_revision=rt.DATASET_REVISION, assets_revision=rt.ASSETS_REVISION,
        cells=[dict(task=t, robot=r) for t in rt.TASKS for r in ROBOTS],
        files={group: {_rel(p): _sha(p) for p in paths} for group, paths in tracked_files().items()},
        demo_files=demo_hashes,
        gates={name: dict(folder=folder, file=gate_file(folder).name, sha256=_sha(gate_file(folder)))
               for name, folder in gates.items()},
    )


def verify(path: Path = MANIFEST_PATH) -> dict:
    """Check the current files against the manifest. Returns {ok, version, differences}."""
    if not Path(path).exists():
        return dict(ok=False, version=None, differences=[f"no manifest at {path}"])
    stored = json.loads(Path(path).read_text())
    current = build({name: g["folder"] for name, g in stored["gates"].items()})
    differences = []
    for group in sorted(set(stored["files"]) | set(current["files"])):
        a, b = stored["files"].get(group, {}), current["files"].get(group, {})
        differences += [f"{group}: {name} changed" for name in sorted(set(a) | set(b)) if a.get(name) != b.get(name)]
    for key in ("bank_version", "versions", "dataset_revision", "assets_revision", "cells", "demo_files", "gates"):
        if stored.get(key) != current.get(key):
            differences.append(f"{key} changed")
    return dict(ok=not differences, version=stored.get("manifest_version"), sha256=_sha(path), differences=differences)


def load_cells(path: Path = MANIFEST_PATH) -> list[dict]:
    return json.loads(Path(path).read_text())["cells"]
