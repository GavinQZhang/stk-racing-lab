"""Analytic policy gradients through a short learned racing model.

This is an adaptation to discrete racing tactics, not the humanoid tracker.
The model sees difficulty during training. Only the NumPy actor is deployed.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .actor_critic import Base, categorical, gae, network, step
from .sprint import DIM, KNOTS, N_ACTIONS

LOCAL = DIM - KNOTS


def position(x):
    """Invert the two active triangular track features, including the seam."""
    z = x[..., LOCAL:] / 3
    k = z.argmax(-1)
    nxt = z.gather(-1, ((k + 1) % KNOTS).unsqueeze(-1)).squeeze(-1)
    prev = z.gather(-1, ((k - 1) % KNOTS).unsqueeze(-1)).squeeze(-1)
    return (k + nxt - prev).remainder(KNOTS) * 20


def basis(metres):
    phase = metres / 20
    left = phase.floor()
    fraction = phase - left
    i = left.long()
    out = metres.new_zeros((*metres.shape, KNOTS))
    out.scatter_(-1, (i % KNOTS).unsqueeze(-1), (3 * (1 - fraction)).unsqueeze(-1))
    return out.scatter_(
        -1, ((i + 1) % KNOTS).unsqueeze(-1), (3 * fraction).unsqueeze(-1)
    )


class Dynamics(nn.Module):
    """Predict local residuals, movement and the non-progress part of reward."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(DIM + N_ACTIONS + 1, 160),
            nn.SiLU(),
            nn.Linear(160, 160),
            nn.SiLU(),
            nn.Linear(160, LOCAL + 2),
        )
        codes = [[i // 3 - 1, i % 3 - 1] for i in range(N_ACTIONS)]
        self.register_buffer("commands", torch.tensor(codes, dtype=torch.float32))

    def forward(self, x, distance, action, level):
        context = level.reshape(-1, 1) * 2 - 3
        raw = self.net(torch.cat((x, action * 2, context), dim=-1))
        ds = (0.3 * (23 + 9 * x[:, 0]) + raw[:, LOCAL] * 2).clamp(-3.0, 13.0)
        local = (x[:, :LOCAL] + raw[:, :LOCAL]).clamp(-2.0, 2.0)
        # The previous action channels follow from our intervention exactly.
        loc = torch.cat((local[:, :18], action @ self.commands, local[:, 20:]), dim=-1)
        new_d = distance + ds
        new_state = torch.cat((loc, basis(new_d)), dim=-1)
        reward = 0.12 * (ds - 3 * 2.45) + raw[:, LOCAL + 1]
        return new_state, new_d, reward


def state_levels(cut, levels):
    """Assign a difficulty to every decision, including the final decision."""
    stops = np.asarray(cut, dtype=np.int64)
    assert stops[-1] and int(stops.sum()) == len(levels)
    return np.repeat(levels, np.diff(np.r_[-1, np.flatnonzero(stops)]))


def windows(batch, levels, h):
    """Use only contiguous full windows without a finish or reset.

    Terminal bonuses and the tail of each lap enter the real critic targets.
    """
    x, a, r, nxt, _term, cut, _ = batch
    stops = np.asarray(cut, dtype=np.int64)
    context = state_levels(stops, levels)
    acc = np.r_[0, np.cumsum(stops)]
    valid = np.flatnonzero(acc[h:] == acc[:-h])
    ids = valid[:, None] + np.arange(h)
    return tuple(
        torch.from_numpy(np.ascontiguousarray(y))
        for y in (
            x[valid],
            a[ids],
            r[ids],
            nxt[ids],
            context[valid].astype(np.float32),
        )
    )


def actor_objective(model, actor, value, starts, levels, reference, cfg, gamma):
    """One-hot forward actions with straight-through Gumbel gradients."""
    x = starts
    distance = position(x)
    objective = 0
    for t in range(cfg["horizon"]):
        logits = actor(x)
        probs, lp = categorical(logits)
        a = F.gumbel_softmax(logits, tau=cfg["temperature"], hard=True)
        # Differentiate the current policy only. The reference is the behavior
        # policy evaluated at the same imagined state, with a detached target.
        with torch.no_grad():
            ref = reference(x).log_softmax(-1)
        kl = (probs * (lp - ref)).sum(1)
        entropy = -(probs * lp).sum(1)
        x, distance, reward = model(x, distance, a, levels)
        objective = objective + gamma**t * (
            reward + cfg["entropy"] * entropy - cfg["trust"] * kl
        )
    tail = gamma ** cfg["horizon"] * value(x).flatten()
    # Only the separate value-weight intervention changes this coefficient.
    if "tail_weight" in cfg:
        tail = cfg["tail_weight"] * tail
    return (objective + tail).mean()


class Imagination(Base):
    def __init__(self, cfg, gamma):
        super().__init__(cfg, gamma)
        self.critic = network(1)
        self.value_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg["critic_lr"])
        self.model = Dynamics()
        self.model_opt = torch.optim.Adam(self.model.parameters(), lr=cfg["model_lr"])
        self.reference = network(N_ACTIONS, actor=True).requires_grad_(False)
        self.buffer = None
        self.diag = {}

    def sample(self, n):
        ids = torch.randint(len(self.buffer[0]), (n,))
        return tuple(v[ids] for v in self.buffer)

    def loss(self, b):
        x, a, r, ns, lev = b
        d = position(x)
        total = 0
        for t in range(self.cfg["fit_horizon"]):
            action = F.one_hot(a[:, t], N_ACTIONS).float()
            x, d, pred = self.model(x, d, action, lev)
            target = ns[:, t]
            local = (x[:, :LOCAL] - target[:, :LOCAL]).square()
            state = local.mean() + 1.5 * local[:, 0].mean() + 0.5 * local[:, 2].mean()
            total = (
                total
                + state
                + 0.08 * (x[:, LOCAL:] - target[:, LOCAL:]).square().sum(1).mean()
                + F.smooth_l1_loss(pred, r[:, t], beta=0.15)
            )
        return total / self.cfg["fit_horizon"]

    @torch.no_grad()
    def diagnose(self, b):
        x, a, r, ns, lev = b
        d = position(x)
        initial = x
        for t in range(self.cfg["fit_horizon"]):
            x, d, pred = self.model(x, d, F.one_hot(a[:, t], N_ACTIONS).float(), lev)
            tgt = ns[:, t]
            if t == 0 or t == self.cfg["fit_horizon"] - 1:
                self.diag["state_mae_" + str(t + 1)] = (
                    (x[:, :LOCAL] - tgt[:, :LOCAL]).abs().mean().item()
                )
                self.diag["hold_mae_" + str(t + 1)] = (
                    (initial[:, :LOCAL] - tgt[:, :LOCAL]).abs().mean().item()
                )
                self.diag["reward_mae_" + str(t + 1)] = (
                    (pred - r[:, t]).abs().mean().item()
                )
                self.diag["speed_mae_" + str(t + 1)] = (
                    9 * (x[:, 0] - tgt[:, 0]).abs().mean().item()
                )

    def fit(self, batch, levels, *, fit_model=True, critic_seed=None):
        """Fit dynamics and value on real data, then freeze the behavior policy."""
        cfg = self.cfg
        x, _a, r, nxt, term, cut, _ = batch
        self.critic.requires_grad_(True)
        if fit_model:
            data = windows(batch, levels, max(cfg["fit_horizon"], cfg["horizon"]))
            self.diagnose(data)  # Measure on the incoming batch BEFORE training on it.
            self.buffer = (
                data
                if self.buffer is None
                else tuple(
                    torch.cat((old, new))[-cfg["windows"] :].clone()
                    for old, new in zip(self.buffer, data, strict=True)
                )
            )
            self.model.requires_grad_(True)
            model_losses = []
            for _ in range(cfg["model_updates"]):
                loss = self.loss(self.sample(cfg["minibatch"]))
                step(self.model, self.model_opt, loss)
                model_losses.append(loss.item())
            self.diag["model_loss"] = np.mean(model_losses).item()
        states = torch.from_numpy(x)
        with torch.no_grad():
            v = self.critic(states).flatten().numpy()
            nv = self.critic(torch.from_numpy(nxt)).flatten().numpy()
        advantage = gae(r, v, nv, term, cut, self.gamma, cfg["gae"])
        target = torch.from_numpy(v + advantage)
        critics = []
        if critic_seed is not None:
            torch.manual_seed(critic_seed)
        for _ in range(cfg["value_epochs"]):
            for idx in torch.randperm(len(states)).split(cfg["minibatch"]):
                loss = F.mse_loss(self.critic(states[idx]).flatten(), target[idx])
                step(self.critic, self.value_opt, loss)
                critics.append(loss.item())
        # Freeze weights but keep gradients from returns to actions and states.
        self.model.requires_grad_(False).zero_grad(set_to_none=True)
        self.critic.requires_grad_(False).zero_grad(set_to_none=True)
        self.reference.load_state_dict(self.actor.state_dict())
        return states, torch.from_numpy(advantage), critics

    def learn(self, batch, progress, levels):
        cfg = self.cfg
        states, _, critics = self.fit(batch, levels)
        for group in self.policy_opt.param_groups:
            group["lr"] = cfg["actor_lr"] * (1 - 0.7 * progress)
        losses = []
        for _ in range(cfg["actor_updates"]):
            starts, _, _, _, context = self.sample(cfg["minibatch"])
            loss = -actor_objective(
                self.model,
                self.actor,
                self.critic,
                starts,
                context,
                self.reference,
                cfg,
                self.gamma,
            )
            step(self.actor, self.policy_opt, loss)
            losses.append(loss.item())
            self.updates += 1
        with torch.no_grad():
            p, lp = categorical(self.actor(states))
            ent = -(p * lp).sum(-1).mean().item()
        return np.array([np.mean(losses), np.mean(critics), ent])
