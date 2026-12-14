"""Smoke-test trainer: reads the first K practice episodes of every run that matches --runs (nested,
all_tasks) and writes a JSON checkpoint listing exactly what it read. Checks the v2 practice format
(128 px images, privileged keys). With K = 0 no runs are needed (base, Panda).

  python methods/smoke_replay/train.py --runs '<smoke>/runs/*/ur5e/seed0' --K 10 --out <smoke>/ckpts/ur5e/K10_seed0.json
"""
import argparse
import glob
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cross_robot_real2sim.standard_bench import runtime as rt  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--runs", default=None, help="glob of practice run folders, e.g. <smoke>/runs/*/ur5e/seed0")
p.add_argument("--K", type=int, required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
runs = sorted(glob.glob(a.runs)) if a.runs else []
if a.K > 0 and not runs:
    sys.exit(f"no practice runs match {a.runs}")
read = []
for run in runs:
    ledger = json.loads(Path(run, "ledger.json").read_text())
    assert ledger["budget"] == 100 and ledger["sealed"], (run, ledger["budget"], ledger.get("sealed"))
    eps = ledger["episodes"][: a.K]  # ledger order, first K only
    if len(eps) < a.K:
        sys.exit(f"{run}: only {len(eps)} episodes for K={a.K}")
    for i, e in enumerate(eps):
        assert e["episode"] == i and e["finished"], e
        f = Path(run, "episodes", e["file"])
        assert f.name == f"{i:03d}.npz"
        d = np.load(f)
        T = d["actions"].shape[0]
        for k in ("obs/agentview_rgb", "obs/wrist_rgb"):
            assert d[k].shape == (T, 128, 128, 3) and d[k].dtype == np.uint8, (k, d[k].shape, d[k].dtype)
        assert d["success"].shape == (T,)
        assert any(k.startswith("privileged/object_pose/") for k in d.files), d.files
        assert "privileged/contacts" in d.files and "privileged/controller_pos_error" in d.files
        read.append(dict(run=run, file=e["file"], steps=int(T), sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
ckpt = dict(K=a.K, runs=runs, episodes_read=read, demo_paths={t: str(rt.demo_path(t)) for t in rt.TASKS})
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(ckpt, indent=1))
print(f"{a.out}: K={a.K}, {len(read)} episodes from {len(runs)} runs")
