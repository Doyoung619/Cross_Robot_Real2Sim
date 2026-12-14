"""Fine-tune SmolVLA for smolvla_ft.

base:  python train.py --init pretrained --out ckpts/base_seed0 --seed 0 --steps 6000
K:     python train.py --init ckpts/base_seed0 --out ckpts/ur5e/K10_seed0 --seed 0 --steps 1500 \
           --practice 'runs/*/ur5e/seed0' --K 10

Data: the 500 released Panda demos of the 10 benchmark tasks (tasks.json), plus, with --practice, the
held-success episodes among the first K episodes (ledger order) of every matching practice run. With
practice data, each batch is half demos, half practice frames. Images are trained at 128 px, the resolution
of both sources; policy.py feeds 128 px at test time to such checkpoints (meta.json train_res). The
instruction is the benchmark's (tasks.json), the one the policy sees at test time.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import gripper01_from_hdf5, image_from_bench, image_from_hdf5, state_from_bench  # noqa: E402
from policy import _resolve  # noqa: E402

CHUNK = 50


def demo_episodes(tasks):
    eps = []
    for task, info in tasks.items():
        with h5py.File(info["demo"], "r") as f:
            for name in sorted(f["data"].keys(), key=lambda n: int(n.split("_")[1])):
                d = f["data"][name]
                o = d["obs"]
                g = gripper01_from_hdf5(o["gripper_states"][:]) * 0.04
                state = np.concatenate([o["ee_pos"][:], o["ee_ori"][:], g[:, :1], -g[:, 1:]], axis=1)
                eps.append(dict(
                    img1=np.stack([image_from_hdf5(x) for x in o["agentview_rgb"][:]]),
                    img2=np.stack([image_from_hdf5(x) for x in o["eye_in_hand_rgb"][:]]),
                    state=state.astype(np.float32), actions=d["actions"][:].astype(np.float32),
                    task=info["instruction"]))
    return eps


def practice_episodes(pattern, K, tasks):
    """Held-success episodes among the first K (ledger order) of each run; returns (episodes, record)."""
    eps, record = [], []
    runs = sorted(glob.glob(pattern))
    if not runs:
        sys.exit(f"no practice runs match {pattern}")
    for run in runs:
        ledger = json.loads(Path(run, "ledger.json").read_text())
        assert ledger["budget"] == 100 and ledger["sealed"], (run, ledger["budget"], ledger.get("sealed"))
        first = ledger["episodes"][:K]
        if len(first) < K:
            sys.exit(f"{run}: only {len(first)} episodes, K={K}")
        used = []; crashed = 0
        for i, e in enumerate(first):
            assert e["episode"] == i, e
            if not e["finished"]:  # crashed episode: counted against K, no data
                crashed += 1
                continue
            assert e["file"] == f"{i:03d}.npz", e
            if not e["held_success"]:
                continue
            f = Path(run, "episodes", e["file"])
            d = np.load(f)
            T = d["actions"].shape[0]
            assert d["obs/agentview_rgb"].shape == (T, 128, 128, 3)
            eps.append(dict(
                img1=np.stack([image_from_bench(x) for x in d["obs/agentview_rgb"]]),
                img2=np.stack([image_from_bench(x) for x in d["obs/wrist_rgb"]]),
                state=np.stack([state_from_bench(p, q, g) for p, q, g in
                                zip(d["obs/eef_pos"], d["obs/eef_quat"], d["obs/gripper_qpos"])]),
                actions=d["actions"].astype(np.float32), task=tasks[ledger["task"]]["instruction"]))
            used.append(dict(file=e["file"], steps=int(T), sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        record.append(dict(run=run, task=ledger["task"], read=len(first),
                           held_successes=sum(bool(e.get("held_success")) for e in first), crashed=crashed, used=used))
    return eps, record


class Sampler:
    def __init__(self, eps, rng):
        self.eps, self.rng = eps, rng
        self.index = np.array([(i, t) for i, e in enumerate(eps) for t in range(len(e["actions"]))])

    def sample(self, n):
        rows = self.index[self.rng.integers(len(self.index), size=n)]
        out = dict(img1=[], img2=[], state=[], action=[], pad=[], task=[])
        for i, t in rows:
            e = self.eps[i]
            T = len(e["actions"])
            idx = np.minimum(np.arange(t, t + CHUNK), T - 1)
            out["img1"].append(e["img1"][t]); out["img2"].append(e["img2"][t]); out["state"].append(e["state"][t])
            out["action"].append(e["actions"][idx]); out["pad"].append(np.arange(t, t + CHUNK) >= T)
            out["task"].append(e["task"])
        return out


def to_batch(parts, device):
    img = lambda k: torch.from_numpy(np.stack(parts[k])).permute(0, 3, 1, 2).float().div(255.0)
    return {"observation.images.image": img("img1"), "observation.images.image2": img("img2"),
            "observation.state": torch.from_numpy(np.stack(parts["state"])),
            "action": torch.from_numpy(np.stack(parts["action"])),
            "action_is_pad": torch.from_numpy(np.stack(parts["pad"])).to(device),
            "task": parts["task"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="'pretrained' or a checkpoint folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--practice", default=None, help="glob of practice run folders (one robot, one seed)")
    ap.add_argument("--K", type=int, default=None)
    ap.add_argument("--practice-frac", type=float, default=0.5)
    a = ap.parse_args()
    if Path(a.out).exists():
        sys.exit(f"{a.out} exists")
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    tasks = json.loads((HERE / "tasks.json").read_text())
    t0 = time.time()
    demos = Sampler(demo_episodes(tasks), rng)
    practice, record = None, []
    if a.practice:
        assert a.K, "--K is required with --practice"
        p_eps, record = practice_episodes(a.practice, a.K, tasks)
        practice = Sampler(p_eps, rng) if p_eps else None
    print(f"data: {len(demos.eps)} demos ({len(demos.index)} frames); practice: "
          f"{0 if practice is None else len(practice.eps)} successful episodes; {time.time() - t0:.0f}s", flush=True)

    init = _resolve(None if a.init == "pretrained" else a.init)
    policy = SmolVLAPolicy.from_pretrained(init).cuda()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=init,
                                         preprocessor_overrides={"device_processor": {"device": "cuda"}})
    policy.train()
    # SmolVLA's fine-tuning recipe: the VLM (vision + language) stays frozen; the action expert and the
    # state/action projections train. (smolvla_libero's own config trains everything; that does not fit 24 GB.)
    for name, p in policy.named_parameters():
        p.requires_grad = not name.startswith("model.vlm_with_expert.vlm.")
    policy.model.vlm_with_expert.vlm.eval()
    params = [p for p in policy.parameters() if p.requires_grad]
    print(f"trainable {sum(p.numel() for p in params) / 1e6:.0f}M of {sum(p.numel() for p in policy.parameters()) / 1e6:.0f}M", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) *
                                              (0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)) * 0.975 + 0.025))
    n_prac = int(round(a.batch * a.practice_frac)) if practice else 0
    t0, losses = time.time(), []
    for step in range(a.steps):
        parts = demos.sample(a.batch - n_prac)
        if n_prac:
            extra = practice.sample(n_prac)
            parts = {k: parts[k] + extra[k] for k in parts}
        batch = pre(to_batch(parts, "cuda"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = policy.forward(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step(); sched.step()
        losses.append(loss.item())
        if (step + 1) % 100 == 0 or step == 0:
            print(f"step {step + 1}/{a.steps} loss {np.mean(losses[-100:]):.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{(time.time() - t0) / (step + 1):.3f}s/step mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB",
                  flush=True)
    out = Path(a.out); out.mkdir(parents=True)
    policy.save_pretrained(out); pre.save_pretrained(out); post.save_pretrained(out)
    meta = dict(init=a.init, init_resolved=init, seed=a.seed, steps=a.steps, batch=a.batch, lr=a.lr,
                practice=a.practice, K=a.K, practice_frac=a.practice_frac if practice else 0.0, train_res=128, trained="action expert + projections (VLM frozen)",
                demos=len(demos.eps), practice_runs=record, final_loss=float(np.mean(losses[-100:])),
                train_s=round(time.time() - t0, 1))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {out} ({meta['train_s']}s)")


if __name__ == "__main__":
    main()
