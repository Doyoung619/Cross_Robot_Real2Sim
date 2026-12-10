"""Embodiment-classifier guidance for the frozen LIBERO SmolVLA flow sampler."""
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CHUNK = 50
ACTION_DIM = 7
STEPS = 10


class EmbodimentClassifier(nn.Module):
    """Noise-conditioned chunk logits, with the target as positive class."""

    def __init__(self):
        super().__init__()
        width = 128
        self.action_embedding = nn.Linear(ACTION_DIM, width)
        self.time_embedding = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.position = nn.Parameter(torch.zeros(1, CHUNK, width))
        self.blocks = nn.Sequential(*(
            nn.TransformerEncoderLayer(
                width, nhead=4, dim_feedforward=512, dropout=0,
                batch_first=True, norm_first=True, activation="gelu",
            ) for _ in range(4)
        ))
        self.logit = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, noisy, timestep):
        latent = self.action_embedding(noisy) + self.position
        latent = latent + self.time_embedding(timestep.reshape(-1, 1))[:, None]
        return self.logit(self.blocks(latent).mean(dim=1)).squeeze(-1)


def executed_chunks(episodes, *, query_stride=5):
    """Take only full committed windows from native-success episodes."""
    chunks = []
    for actions in episodes:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != ACTION_DIM or not np.isfinite(actions).all():
            raise ValueError("Expected finite executed 7D actions")
        chunks.extend(actions[i:i + CHUNK] for i in range(0, len(actions) - CHUNK + 1, query_stride))
    return np.asarray(chunks, dtype=np.float32).reshape(-1, CHUNK, ACTION_DIM)


def fit_classifier(source_actions, target_actions, contract, *, updates, seed, batch_per_class=32):
    """Fit equal-prior logits on separate successful A and B rollouts."""
    if not len(source_actions) or not len(target_actions):
        raise ValueError("ECG requires complete chunks from successful rollouts of both robots")
    if updates < 1 or batch_per_class < 1:
        raise ValueError("ECG requires a positive training budget")
    device = contract.mean["action"].device
    normalization = lambda actions: (
        torch.as_tensor(actions, device=device) - contract.mean["action"].float()
    ) / contract.std["action"].float()
    source = normalization(source_actions)
    target = normalization(target_actions)
    generator = torch.Generator(device=device).manual_seed(seed)
    with torch.random.fork_rng(devices=[device.index]):
        torch.manual_seed(seed)
        model = EmbodimentClassifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    labels = torch.cat((
        torch.zeros(batch_per_class, device=device), torch.ones(batch_per_class, device=device)
    ))
    losses = []
    for step in range(updates):
        positive = target[torch.randint(len(target), (batch_per_class,), device=device, generator=generator)]
        negative = source[torch.randint(len(source), (batch_per_class,), device=device, generator=generator)]
        clean = torch.cat((negative, positive))
        t = torch.rand(len(clean), device=device, generator=generator)
        epsilon = torch.randn(clean.shape, device=device, generator=generator)
        noisy = t[:, None, None] * epsilon + (1 - t[:, None, None]) * clean
        loss = F.binary_cross_entropy_with_logits(model(noisy, t), labels)
        if not torch.isfinite(loss).item():
            raise RuntimeError("ECG classifier loss is not finite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in {0, updates // 2, updates - 1}:
            losses.append({"update": step + 1, "bce": float(loss.detach())})
    model.eval().requires_grad_(False)
    return model, {
        "source_chunks": len(source), "target_chunks": len(target), "updates": updates,
        "parameters": sum(p.numel() for p in model.parameters()),
        "batch_per_class": batch_per_class, "seed": seed, "training_bce": losses,
    }


def guided_velocity(classifier, velocity, noisy, t, weight):
    """Apply Eq. (3) in normalized action space; leave padded coordinates alone."""
    if weight == 0:
        return velocity, None
    with torch.inference_mode(False), torch.enable_grad(), torch.autocast(noisy.device.type, enabled=False):
        active = noisy[..., :ACTION_DIM].detach().clone().float().requires_grad_(True)
        time = t.detach().clone().float()
        score = classifier(active, time)
        gradient, = torch.autograd.grad(score.sum(), active)
    delta = -weight * (t / (1 - t).clamp_min(0.05))[:, None, None] * gradient.detach()
    delta_norm = delta.flatten(1).norm(dim=1)
    baseline = velocity[..., :ACTION_DIM].float()
    baseline_norm = baseline.flatten(1).norm(dim=1)
    cap = (0.2 * baseline_norm / delta_norm.clamp_min(1e-12)).clamp_max(1)
    update = delta * cap[:, None, None]
    if not torch.isfinite(update).all().item():
        raise RuntimeError("ECG produced a nonfinite update")
    applied = update.flatten(1).norm(dim=1)
    ratios = applied / baseline_norm.clamp_min(1e-12)
    output = velocity.float().clone()
    output[..., :ACTION_DIM] = baseline + update
    return output, (ratios.detach(), cap.detach())


@dataclass
class GuidanceStats:
    calls: int = 0
    ratios: list = None
    caps: list = None

    def __post_init__(self):
        self.ratios = []
        self.caps = []

    def summary(self):
        if not self.ratios:
            return {"denoising_calls": self.calls, "max_relative_nudge": 0., "cap_fraction": 0.}
        ratios = torch.cat(self.ratios)
        caps = torch.cat(self.caps)
        return {
            "denoising_calls": self.calls,
            "max_relative_nudge": float(ratios.max().item()),
            "mean_relative_nudge": float(ratios.mean().item()),
            "cap_fraction": float((caps < 1).float().mean().item()),
        }


@contextmanager
def guide_policy(policy, classifier, weight=1.):
    """Wrap denoise_step on a single policy instance during frozen evaluation."""
    if weight < 0 or not np.isfinite(weight):
        raise ValueError("ECG guidance weight must be finite and nonnegative")
    model = policy.model
    if model.config.num_steps != STEPS or model.config.chunk_size != CHUNK:
        raise ValueError("Expected the project's pinned 50-action, 10-step SmolVLA sampler")
    if classifier.training:
        raise ValueError("ECG evaluation requires a frozen eval-mode classifier")
    original = model.denoise_step
    stats = GuidanceStats()

    def denoise_step(*, x_t, prefix_pad_masks, past_key_values, timestep):
        velocity = original(
            x_t=x_t, prefix_pad_masks=prefix_pad_masks, past_key_values=past_key_values,
            timestep=timestep,
        )
        result, trace = guided_velocity(classifier, velocity, x_t, timestep, weight)
        stats.calls += 1
        if trace is not None:
            ratios, cap = trace
            stats.ratios.append(ratios)
            stats.caps.append(cap)
        return result

    model.denoise_step = denoise_step
    try:
        yield stats
    finally:
        model.denoise_step = original
