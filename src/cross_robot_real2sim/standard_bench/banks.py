"""Start-state banks (spec §8): the fixed starting scenes every method and robot is tested from.

A bank entry is a robot-independent scene layout (kinematics.scene_snapshot): where every fixture and
object body is placed and every object joint's position. Fixture placement is part of it because
LIBERO moves the stove/cabinet/rack at random on every env.reset().

Per task, one gzip-JSON file holds both banks:
  evaluation  - LIBERO's official starts (init_files/<suite>/<task>.pruned_init), each with a fixture
                layout from env.reset() under a fixed seed (LIBERO's own evaluation does reset + set state);
  adaptation  - LIBERO's own placement sampler under fixed seeds, disjoint from the evaluation starts.
Files live on the shared data disk (read-only); their SHA-256 values are in the manifest in the repo
(configs/benchmark/banks/<version>.json), and load_bank refuses a file that does not match.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path
import pickle
import zipfile

import mujoco

from . import kinematics as kin
from . import runtime as rt

BANK_VERSION = "v2"  # v1: the 10 LIBERO-Goal tasks, 16 adaptation starts (kept for history)
BANK_ROOT = rt.DATA_ROOT / "banks" / BANK_VERSION
MANIFEST = rt.REPO_ROOT / "configs" / "benchmark" / "banks" / f"{BANK_VERSION}.json"
KINDS = ("evaluation", "adaptation")
# LIBERO starts objects a few cm above their support; they drop when physics runs. Every episode first
# holds the robot still for SETTLE_STEPS control steps (0.5 s, as in common LIBERO evaluation scripts);
# these steps are part of the start, not of the episode. Measured: objects are still (0.0 mm) after 10.
SETTLE_STEPS = 10
HOLD_ACTION = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)  # no arm motion, gripper open


class _NumpyOnly(pickle.Unpickler):
    """The official init files are torch.save'd numpy arrays; allow nothing but numpy to load."""
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
               ("_codecs", "encode")}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from an init file")


def load_official_starts(task: str):
    """LIBERO's official starting states for a task: array [n_starts, panda_state_size]."""
    suite, stem = rt.split_task(task)
    path = rt._libero_package_dir() / "init_files" / suite / f"{stem}.pruned_init"
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith("data.pkl"))
        return _NumpyOnly(io.BytesIO(archive.read(name))).load()


def snapshot_hash(snapshot: dict) -> str:
    text = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def bank_path(task: str) -> Path:
    return BANK_ROOT / f"{task.replace('/', '__')}.json.gz"


def encode_bank(bank: dict) -> bytes:
    """Byte-stable gzip JSON (fixed mtime), so rebuilding gives identical files and hashes."""
    raw = json.dumps(bank, sort_keys=True, separators=(",", ":")).encode()
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, compresslevel=9) as stream:
        stream.write(raw)
    return buffer.getvalue()


def load_bank(task: str, kind: str) -> list[dict]:
    """Entries of one bank, after checking the file and every entry against the manifest."""
    if kind not in KINDS:
        raise KeyError(f"Unknown bank kind {kind!r}; expected one of {KINDS}")
    manifest = json.loads(MANIFEST.read_text())
    expected = manifest["tasks"][task]["file_sha256"]
    blob = bank_path(task).read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise RuntimeError(f"{bank_path(task)} does not match the bank manifest {MANIFEST}")
    entries = json.loads(gzip.decompress(blob))["banks"][kind]
    for entry in entries:
        if snapshot_hash(entry["snapshot"]) != entry["sha256"]:
            raise RuntimeError(f"bank entry {entry['id']} is corrupted")
    return entries


def excluded(task: str, robot: str) -> set[str]:
    """Entry ids not valid for this robot (listed in the manifest with reasons)."""
    manifest = json.loads(MANIFEST.read_text())
    return set(manifest["tasks"][task]["excluded"].get(robot, {}))


def apply_start(env, entry: dict, reset: bool = True, settle: bool = True) -> None:
    """Put a bank start into a task env: reset (robot to its home pose), the stored scene layout, then
    SETTLE_STEPS of holding still so objects come to rest. The episode starts after this.

    Strict: every stored body and joint must exist in the env with the same joint type.
    """
    if reset:
        env.reset()
    model, _ = kin.raw(env)
    snapshot = entry["snapshot"]
    for name in snapshot["bodies"]:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) < 0:
            raise KeyError(f"bank body {name!r} not in this env")
    for name, (jtype, _) in snapshot["joints"].items():
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j < 0 or int(model.jnt_type[j]) != jtype:
            raise KeyError(f"bank joint {name!r} missing or of another type in this env")
    kin.apply_snapshot(env, snapshot)
    if settle:
        for _ in range(SETTLE_STEPS):
            env.step(list(HOLD_ACTION))
