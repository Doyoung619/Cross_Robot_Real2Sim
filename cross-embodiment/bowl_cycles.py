"""Proprioception/action ports of DCC and ECC for the frozen SmolVLA policy."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from affine_response import INTERVAL_SECONDS, _response


STATE = 12
ACTION = 6
POSE_SCALE = np.array([.20, .20, .20, 1., 1., 1.])
METHODS = ("dcc_smolvla", "ecc_smolvla")


@dataclass(frozen=True)
class PoseFeatures:
    center: np.ndarray
    site_to_hand: np.ndarray

    def encode(self, xyz, rotation, previous_response):
        quat = Rotation.from_matrix(rotation @ self.site_to_hand).as_quat()
        quat = np.where(quat[..., :1] < 0, -quat, quat)
        scalar = np.clip(quat[..., 3:4], -1., 1.)
        divisor = np.sqrt(1. - scalar ** 2)
        factor = np.divide(2 * np.arccos(scalar), divisor, out=np.zeros_like(scalar), where=divisor > 1e-8)
        pose = np.concatenate((xyz, quat[..., :3] * factor), axis=-1)
        return np.concatenate(((pose - self.center) / POSE_SCALE, previous_response), axis=-1).astype(np.float32)

    def transitions(self, trace):
        xyz, rotation = trace["positions"], trace["rotations"]
        action, times = trace["actions"], trace["sim_times"]
        if (action.shape != (len(xyz) - 1, 7) or rotation.shape != (len(xyz), 3, 3)
                or len(times) != len(xyz) or not np.allclose(np.diff(times), INTERVAL_SECONDS, rtol=0, atol=1e-7)):
            raise ValueError("Invalid ordered 20 Hz cycle-training trajectory")
        motions = _response(xyz[:-1], rotation[:-1], xyz[1:], rotation[1:]) if len(action) else np.empty((0, 6))
        features = self.encode(xyz, rotation, np.vstack((np.zeros(6), motions)))
        if not np.isfinite(features).all() or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError("Cycle-training trajectory has invalid states or actions")
        return features[:-1], action[:, :ACTION].astype(np.float32), features[1:]


def replay(episodes):
    return tuple(torch.from_numpy(np.concatenate(column, axis=0)) for column in zip(*episodes))


def minibatch(dataset, generator, size):
    indices = torch.randint(len(dataset[0]), (size,), generator=generator)
    return tuple(column[indices] for column in dataset)


def network(inputs, outputs, *, zero_output=False):
    layers = nn.Sequential(nn.Linear(inputs, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(),
                           nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, outputs))
    if zero_output:
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
    return layers


class StateMap(nn.Module):
    def __init__(self):
        super().__init__()
        self.residual = network(STATE, STATE, zero_output=True)

    def forward(self, state):
        return state + self.residual(state)


class ActionMap(nn.Module):
    def __init__(self):
        super().__init__()
        self.residual = network(ACTION, ACTION, zero_output=True)

    def forward(self, action):
        return (action + self.residual(action)).clamp(-1., 1.)


class ForwardDynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.change = network(STATE + ACTION, STATE, zero_output=True)

    def forward(self, state, action):
        stationary = torch.cat((state[..., :6], torch.zeros_like(state[..., 6:])), dim=-1)
        return stationary + self.change(torch.cat((state, action), dim=-1))


class GaussianActions(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.parameters_net = network(inputs, 2 * ACTION, zero_output=True)

    def forward(self, previous, other, *, nominal=None):
        mean, raw_std = self.parameters_net(torch.cat((previous, other), dim=-1)).chunk(2, dim=-1)
        if nominal is not None:
            mean = mean + nominal
        return mean.clamp(-1., 1.), .05 + .95 * torch.sigmoid(raw_std - 2.2)


class Transfer(nn.Module):
    """Deploy only G (GR1 -> Panda state) and P (Panda -> GR1 command)."""

    def __init__(self, method):
        super().__init__()
        self.method = method
        self.state = StateMap()
        self.action = ActionMap() if method == METHODS[0] else GaussianActions(STATE + ACTION)

    def action_distribution(self, source_state, nominal):
        if self.method == METHODS[0]:
            return self.action(nominal), None
        return self.action(source_state, nominal, nominal=nominal)


def update(optimizer, loss):
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Nonfinite cycle objective")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def losses_for_discriminator(discriminator, real, fake, *, least_squares):
    real_score, fake_score = discriminator(real), discriminator(fake.detach())
    if least_squares:
        return .5 * ((real_score - 1).square().mean() + fake_score.square().mean())
    return .5 * (F.softplus(-real_score).mean() + F.softplus(fake_score).mean())


def generator_loss(discriminator, fake, *, least_squares):
    logits = discriminator(fake)
    return (logits - 1).square().mean() if least_squares else F.softplus(-logits).mean()


def dcc(source, target, generator, *, auxiliary_steps, phases, phase_steps, batch_size):
    """Fit Eq. (4), then alternate state and action objectives (Eq. (3)/(5))."""
    model = Transfer(METHODS[0])
    to_panda_action = ActionMap()
    dynamics = ForwardDynamics()
    state_d = network(STATE, 1)
    action_ds = nn.ModuleList(network(ACTION, 1) for _ in range(2))
    auxiliary = torch.optim.Adam(dynamics.parameters(), lr=1e-3)
    state_opt = torch.optim.Adam(model.state.parameters(), lr=1e-4)
    action_opt = torch.optim.Adam([*model.action.parameters(), *to_panda_action.parameters()], lr=1e-4)
    state_disc = torch.optim.Adam(state_d.parameters(), lr=1e-3)
    action_disc = torch.optim.Adam(action_ds.parameters(), lr=1e-3)

    for _ in range(auxiliary_steps):
        panda, command, panda_next = minibatch(source, generator, batch_size)
        forward_loss = F.l1_loss(dynamics(panda, command), panda_next)
        update(auxiliary, forward_loss)
    dynamics.requires_grad_(False).eval()

    for _ in range(phases):
        model.state.requires_grad_(True)
        model.action.requires_grad_(False)
        to_panda_action.requires_grad_(False)
        for _ in range(phase_steps):
            panda, _, panda_next = minibatch(source, generator, batch_size)
            gr1, command, gr1_next = minibatch(target, generator, batch_size)
            mapped = model.state(gr1)
            predicted = dynamics(mapped, to_panda_action(command))
            state_d.requires_grad_(True)
            state_adversary = losses_for_discriminator(
                state_d, torch.cat((panda, panda_next)), torch.cat((mapped, predicted)), least_squares=True,
            )
            update(state_disc, state_adversary)
            state_d.requires_grad_(False)
            dynamics_cycle = F.l1_loss(predicted, model.state(gr1_next))
            state_loss = 20 * generator_loss(state_d, torch.cat((mapped, predicted)), least_squares=True)
            update(state_opt, 100 * dynamics_cycle + state_loss)

        model.state.requires_grad_(False)
        model.action.requires_grad_(True)
        to_panda_action.requires_grad_(True)
        for _ in range(phase_steps):
            _, panda_action, _ = minibatch(source, generator, batch_size)
            gr1, gr1_action, gr1_next = minibatch(target, generator, batch_size)
            in_panda = to_panda_action(gr1_action)
            in_gr1 = model.action(panda_action)
            action_ds.requires_grad_(True)
            action_adversary = (
                losses_for_discriminator(action_ds[0], panda_action, in_panda, least_squares=True)
                + losses_for_discriminator(action_ds[1], gr1_action, in_gr1, least_squares=True)
            )
            update(action_disc, action_adversary)
            action_ds.requires_grad_(False)
            action_cycle = F.l1_loss(model.action(in_panda), gr1_action) + F.l1_loss(to_panda_action(in_gr1), panda_action)
            action_loss = (generator_loss(action_ds[0], in_panda, least_squares=True)
                           + generator_loss(action_ds[1], in_gr1, least_squares=True))
            predicted = dynamics(model.state(gr1), in_panda)
            dynamics_cycle = F.l1_loss(predicted, model.state(gr1_next))
            update(action_opt, 100 * dynamics_cycle + 30 * action_cycle + 10 * action_loss)

    return model, {"forward_l1": float(forward_loss.detach()), "dynamics_cycle_l1": float(dynamics_cycle.detach()),
                   "action_cycle_l1": float(action_cycle.detach())}


def gaussian_kl(reference, mapped):
    """Directed diagonal-Gaussian KL, inverse-dynamics distribution first."""
    ref_mean, ref_scale = reference
    map_mean, map_scale = mapped
    return (torch.log(map_scale / ref_scale)
            + (ref_scale.square() + (ref_mean - map_mean).square()) / (2 * map_scale.square()) - .5).sum(-1).mean()


def inverse_loss(inverse, states, actions, next_states, generator):
    mean, scale = inverse(states, next_states)
    draw = mean + scale * torch.randn(mean.shape, generator=generator)
    return F.l1_loss(draw, actions)


def ecc(source, target, generator, *, auxiliary_steps, phases, phase_steps, batch_size):
    """Fit inverse models (Eq. (8)/(9)), then alternate Eq. (4)–(6) and Eq. (7)."""
    model = Transfer(METHODS[1])
    to_gr1_state = StateMap()
    to_panda_action = GaussianActions(STATE + ACTION)
    inverse = nn.ModuleList(GaussianActions(2 * STATE) for _ in range(2))
    discs = nn.ModuleList(network(STATE, 1) for _ in range(2))
    auxiliary = torch.optim.Adam(inverse.parameters(), lr=1e-3)
    states = [*model.state.parameters(), *to_gr1_state.parameters()]
    state_opt = torch.optim.Adam(states, lr=3e-4)
    effect_opt = torch.optim.Adam([*states, *model.action.parameters(), *to_panda_action.parameters()], lr=3e-4)
    disc_opt = torch.optim.Adam(discs.parameters(), lr=3e-4)

    for _ in range(auxiliary_steps):
        source_l1 = inverse_loss(inverse[0], *minibatch(source, generator, batch_size), generator)
        target_l1 = inverse_loss(inverse[1], *minibatch(target, generator, batch_size), generator)
        update(auxiliary, source_l1 + target_l1)
    inverse.requires_grad_(False).eval()

    for _ in range(phases):
        for _ in range(phase_steps):
            panda, _, _ = minibatch(source, generator, batch_size)
            gr1, _, _ = minibatch(target, generator, batch_size)
            as_gr1, as_panda = to_gr1_state(panda), model.state(gr1)
            discs.requires_grad_(True)
            state_adversary = (
                losses_for_discriminator(discs[0], panda, as_panda, least_squares=False)
                + losses_for_discriminator(discs[1], gr1, as_gr1, least_squares=False)
            )
            update(disc_opt, state_adversary)
            discs.requires_grad_(False)
            state_cycle = F.l1_loss(model.state(as_gr1), panda) + F.l1_loss(to_gr1_state(as_panda), gr1)
            state_loss = (generator_loss(discs[0], as_panda, least_squares=False)
                          + generator_loss(discs[1], as_gr1, least_squares=False))
            update(state_opt, 10 * state_cycle + state_loss)

        for _ in range(phase_steps):
            panda, panda_action, panda_next = minibatch(source, generator, batch_size)
            gr1, gr1_action, gr1_next = minibatch(target, generator, batch_size)
            in_gr1 = inverse[1](to_gr1_state(panda), to_gr1_state(panda_next))
            in_panda = inverse[0](model.state(gr1), model.state(gr1_next))
            as_gr1 = model.action(panda, panda_action, nominal=panda_action)
            as_panda = to_panda_action(gr1, gr1_action, nominal=gr1_action)
            forward_kl = gaussian_kl(in_gr1, as_gr1)
            reverse_kl = gaussian_kl(in_panda, as_panda)
            update(effect_opt, forward_kl + reverse_kl)

    return model, {"source_inverse_l1": float(source_l1.detach()), "target_inverse_l1": float(target_l1.detach()),
                   "state_cycle_l1": float(state_cycle.detach()), "forward_effect_kl": float(forward_kl.detach()),
                   "reverse_effect_kl": float(reverse_kl.detach())}


class CycleControl:
    """Map measured GR1 proprioception and OSC commands at frozen inference."""

    def __init__(self, model, frame):
        self.model = model.eval().requires_grad_(False)
        self.frame = frame

    @staticmethod
    def pose(env):
        data = env.sim.data._data
        site = env.robots[0].eef_site_id
        return data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy()

    def reset(self, env, episode_id=None, *, policy_seed):
        self.last_pose = self.pose(env)
        self.previous_response = np.zeros(6)
        self.rng = np.random.default_rng(5100000 + policy_seed)
        self.map_state()

    def map_state(self):
        features = self.frame.encode(*self.last_pose, self.previous_response)
        with torch.no_grad():
            self.source_state = self.model.state(torch.from_numpy(features))

    def policy_state(self, state):
        translated = state.copy()
        translated[:6] = self.source_state[:6].numpy() * POSE_SCALE + self.frame.center
        return translated

    def select(self, env, nominal):
        command = torch.as_tensor(nominal[:ACTION], dtype=torch.float32)
        with torch.no_grad():
            mean, scale = self.model.action_distribution(self.source_state, command)
            translated = mean.numpy()
            if scale is not None:
                translated = translated + scale.numpy() * self.rng.standard_normal(ACTION)
        result = nominal.copy()
        result[:ACTION] = np.clip(translated, -1, 1)
        return result

    def observe(self, env, action, episode_id=None):
        updated = self.pose(env)
        self.previous_response = _response(*self.last_pose, *updated)
        self.last_pose = updated
        self.map_state()

    def reject_step(self):
        pass
