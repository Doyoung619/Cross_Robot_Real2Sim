"""smolvla_ft: SmolVLA (lerobot) behind the benchmark interface. Returns a 50-step chunk; the submission
executes 10 of them per query (as smolvla_libero was trained)."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import image_from_bench, state_from_bench  # noqa: E402


def _resolve(checkpoint):
    if checkpoint and os.path.isdir(checkpoint):
        return os.path.realpath(checkpoint)
    from huggingface_hub import snapshot_download
    from common import BASE, BASE_REVISION
    return snapshot_download(BASE, revision=BASE_REVISION)  # checkpoint None/"pretrained": zero-shot


class SmolVLA:
    def __init__(self, checkpoint):
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        path = _resolve(checkpoint)
        self.device = "cuda"
        self.policy = SmolVLAPolicy.from_pretrained(path).to(self.device).eval()
        meta = os.path.join(path, "meta.json")
        self.res = json.load(open(meta)).get("train_res", 256) if os.path.exists(meta) else 256
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": self.device}})

    def reset(self, task_id, robot, instruction, seed):
        self.policy.reset()
        torch.manual_seed(int(seed))  # flow-matching noise: reproducible per episode

    def _tensor(self, img):
        if self.res == 128:  # trained on 128 px frames: same 2x2 mean as the benchmark's practice images
            img = np.round(img.reshape(128, 2, 128, 2, 3).mean(axis=(1, 3))).astype(np.uint8)
        return torch.from_numpy(image_from_bench(img)).permute(2, 0, 1).float().div(255.0)

    @torch.no_grad()
    def act(self, obs):
        batch = {
            "observation.images.image": self._tensor(obs["agentview_rgb"]),
            "observation.images.image2": self._tensor(obs["wrist_rgb"]),
            "observation.state": torch.from_numpy(state_from_bench(obs["eef_pos"], obs["eef_quat"], obs["gripper_qpos"])),
            "task": obs["instruction"],
        }
        batch = self.pre(batch)
        chunk = self.policy.predict_action_chunk(batch)  # (1, 50, 7), normalized
        chunk = self.post(chunk)
        return np.clip(chunk[0].float().cpu().numpy(), -1.0, 1.0)


def make_policy(checkpoint=None):
    return SmolVLA(checkpoint)
