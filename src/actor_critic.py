"""Two on-track learners sharing the same deployable categorical policy."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .sprint import DIM, HIDDEN, N_ACTIONS


def network(outputs, actor=False):
    net = nn.Sequential(
        nn.Linear(DIM, HIDDEN),
        nn.Tanh(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.Tanh(),
        nn.Linear(HIDDEN, outputs),
    )
    for layer in net:
        if isinstance(layer, nn.Linear):
            scale = (0.01 if actor else 1.0) if layer is net[-1] else 2**0.5
            nn.init.orthogonal_(layer.weight, gain=scale)
            nn.init.zeros_(layer.bias)
    return net


def step(net, optim, loss):
    optim.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    optim.step()


def categorical(logits):
    lp = F.log_softmax(logits, dim=-1)
    return lp.exp(), lp


def expected_soft_q(logits, q1, q2, alpha):
    """Exact expectation over all nine actions, including the entropy bonus."""
    p, lp = categorical(logits)
    return (p * (torch.minimum(q1, q2) - alpha * lp)).sum(-1)


def gae(rewards, values, next_values, terminal, boundary, gamma, trace):
    """Flat batch of races. A truncation bootstraps but never joins two races."""
    delta = rewards + gamma * (1.0 - terminal) * next_values - values
    advantage = np.empty_like(delta)
    carry = 0.0
    for i in reversed(range(len(delta))):
        carry = delta[i] + (0.0 if boundary[i] else gamma * trace * carry)
        advantage[i] = carry
    return advantage


def clipped_objective(log_ratio, advantage, eps):
    ratio = log_ratio.exp()
    return torch.minimum(ratio * advantage, ratio.clamp(1 - eps, 1 + eps) * advantage)


class Base:
    def __init__(self, cfg, gamma):
        self.cfg = cfg
        self.gamma = gamma
        self.actor = network(N_ACTIONS, actor=True)
        self.policy_opt = torch.optim.Adam(
            self.actor.parameters(), lr=cfg["actor_lr"], eps=1e-5
        )
        self.updates = 0

    def arrays(self):
        return tuple(p.detach().numpy().copy() for p in self.actor.parameters())

    def checkpoint(self):
        return {
            k: v.state_dict() if hasattr(v, "state_dict") else v
            for k, v in vars(self).items()
            if k not in ("cfg", "gamma")
        }

    def restore(self, snapshot):
        for k, v in snapshot.items():
            target = getattr(self, k)
            if hasattr(target, "load_state_dict"):
                target.load_state_dict(v)
            else:
                setattr(self, k, v)


class PPO(Base):
    def __init__(self, cfg, gamma):
        super().__init__(cfg, gamma)
        self.critic = network(1)
        self.value_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg["critic_lr"])

    def learn(self, batch, progress, *, predictor=None):
        cfg = self.cfg
        states, actions, rewards, nxt, term, boundary, old_logp = batch
        n = len(states)
        x = torch.from_numpy(states)
        a = torch.from_numpy(actions)
        old_logp = torch.from_numpy(old_logp)
        with torch.no_grad():
            v = self.critic(x).flatten().numpy()
            nv = self.critic(torch.from_numpy(nxt)).flatten().numpy()
        adv = gae(rewards, v, nv, term, boundary, self.gamma, cfg["gae"])
        ret = torch.from_numpy(adv + v)
        scale = adv.std() + 1e-8
        correction = predictor(x, scale) if predictor is not None else None
        adv = torch.from_numpy((adv - adv.mean()) / scale)
        for group in self.policy_opt.param_groups:
            group["lr"] = cfg["actor_lr"] * (1 - 0.8 * progress)
        coef = (1 - progress) * cfg["entropy_start"] + progress * cfg["entropy_end"]
        metrics = []
        for _ in range(cfg["epochs_per_batch"]):
            stop = False
            for ix in torch.randperm(n).split(cfg["minibatch"]):
                p, lp = categorical(self.actor(x[ix]))
                entropy = -(p * lp).sum(1).mean()
                log_ratio = lp.gather(1, a[ix, None]).squeeze(1) - old_logp[ix]
                kl = (log_ratio.exp() - 1 - log_ratio).mean().detach().item()
                if kl > 1.5 * cfg["target_kl"]:
                    stop = True
                    break
                value_loss = F.mse_loss(self.critic(x[ix]).flatten(), ret[ix])
                if correction is None:
                    objective = clipped_objective(log_ratio, adv[ix], cfg["clip"])
                else:
                    objective = correction(
                        ix, lp, log_ratio, a[ix], adv[ix], cfg["clip"]
                    )
                policy_loss = -objective.mean() - coef * entropy
                step(self.actor, self.policy_opt, policy_loss)
                step(self.critic, self.value_opt, value_loss)
                self.updates += 1
                metrics.append((policy_loss.item(), value_loss.item(), entropy.item()))
            if stop:
                break
        return np.mean(metrics, axis=0)


class SAC(Base):
    """Discrete Soft Actor-Critic with twin critics and a scheduled temperature."""

    def __init__(self, cfg, gamma):
        super().__init__(cfg, gamma)
        self.critics = nn.ModuleList([network(N_ACTIONS) for _ in range(2)])
        self.target = deepcopy(self.critics).requires_grad_(False)
        self.q_opt = torch.optim.Adam(self.critics.parameters(), lr=cfg["critic_lr"])
        self.memory = [
            torch.zeros((cfg["capacity"], *shape), dtype=dtype)
            for shape, dtype in [
                ((DIM,), torch.float32),
                ((), torch.int64),
                ((), torch.float32),
                ((DIM,), torch.float32),
                ((), torch.float32),
            ]
        ]
        self.seen = 0

    def learn(self, batch, progress):
        cfg = self.cfg
        cap = cfg["capacity"]
        size = len(batch[0])
        if size > cap:
            raise ValueError("Replay capacity smaller than rollout batch")
        ix = torch.arange(self.seen, self.seen + size) % cap
        self.seen += size
        for target, src in zip(self.memory, batch[:5], strict=True):
            target[ix] = torch.from_numpy(src)
        alpha = cfg["alpha_start"] * (cfg["alpha_end"] / cfg["alpha_start"]) ** progress
        metrics = []
        for _ in range(cfg["updates_per_batch"]):
            idx = torch.randint(min(self.seen, cap), (cfg["minibatch"],))
            s, a, r, nxt, terminal = (data[idx] for data in self.memory)
            with torch.no_grad():
                v = expected_soft_q(
                    self.actor(nxt), self.target[0](nxt), self.target[1](nxt), alpha
                )
                y = r + self.gamma * (1 - terminal) * v
            value_loss = 0.5 * sum(
                F.mse_loss(q(s).gather(1, a[:, None]).flatten(), y)
                for q in self.critics
            )
            step(self.critics, self.q_opt, value_loss)
            with torch.no_grad():
                q = torch.minimum(self.critics[0](s), self.critics[1](s))
                for slow, fast in zip(
                    self.target.parameters(), self.critics.parameters(), strict=True
                ):
                    slow.lerp_(fast, cfg["tau"])
            p, lp = categorical(self.actor(s))
            policy_loss = (p * (alpha * lp - q)).sum(1).mean()
            entropy = -(p * lp).sum(1).mean().item()
            step(self.actor, self.policy_opt, policy_loss)
            self.updates += 1
            metrics.append((policy_loss.item(), value_loss.item(), entropy))
        return np.mean(metrics, axis=0)
