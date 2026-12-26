"""Use a one-step model as an action-dependent control variate for PPO."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .actor_critic import PPO, clipped_objective, step
from .imagination import LOCAL, Dynamics, position
from .sprint import N_ACTIONS


def adjusted(lp, old_lp, log_ratio, actions, adv, c, eps):
    """Residual sample plus the exact categorical expectation of the control.

    At the sampling policy these two control terms cancel in expectation
    for a fixed table. Clipping applies to both surrogates after a move.
    """
    taken = c.gather(1, actions[:, None]).flatten()
    residual = clipped_objective(log_ratio, adv - taken, eps)
    analytic = (old_lp.exp() * clipped_objective(lp - old_lp, c, eps)).sum(1)
    return residual + analytic


class AssistedPPO(PPO):
    def __init__(self, cfg, gamma, options):
        super().__init__(cfg, gamma)
        if options["horizon"] != 1:
            raise ValueError("The PPO control variate uses a single dynamics step")
        self.options = options
        self.dynamics = Dynamics()
        self.model_opt = torch.optim.Adam(
            self.dynamics.parameters(), lr=options["model_lr"]
        )
        self.history = None
        self.control_rms = 0.0
        self.model_loss = 0.0

    @torch.no_grad()
    def predict(self, states, scale):
        if self.history is None:
            return None
        old_lp = self.actor(states).log_softmax(-1)
        blocks = []
        for x in states.split(384):
            n = len(x)
            one_hot = torch.eye(N_ACTIONS).repeat(n, 1)
            context = x.repeat_interleave(N_ACTIONS, 0)
            level = torch.full((len(context),), 2.0)
            nxt, _, r = self.dynamics(context, position(context), one_hot, level)
            q = r + self.gamma * self.critic(nxt).flatten()
            blocks.append(q.reshape(n, N_ACTIONS))
        estimates = torch.cat(blocks)
        centered = estimates - (old_lp.exp() * estimates).sum(-1, keepdim=True)
        cfg = self.options
        c = (cfg["weight"] * centered / float(scale)).clamp(-cfg["clip"], cfg["clip"])
        self.control_rms = float(c.square().mean().sqrt())

        def objective(ix, lp, log_ratio, actions, adv, eps):
            return adjusted(lp, old_lp[ix], log_ratio, actions, adv, c[ix], eps)

        return objective

    def learn(self, batch, progress):
        # The policy update sees yesterday's model. The first update is plain PPO.
        result = super().learn(batch, progress, predictor=self.predict)
        cfg = self.options
        valid = batch[5] == 0
        fresh = tuple(torch.from_numpy(array[valid]) for array in batch[:4])
        if self.history is None:
            self.history = fresh
        else:
            self.history = tuple(
                torch.cat([old, new])[-cfg["capacity"] :].clone()
                for old, new in zip(self.history, fresh, strict=True)
            )
        losses = []
        for _ in range(cfg["model_updates"]):
            ids = torch.randint(len(self.history[0]), (cfg["minibatch"],))
            x, a, r, nxt = (t[ids] for t in self.history)
            pred, _, reward = self.dynamics(
                x,
                position(x),
                F.one_hot(a, N_ACTIONS).float(),
                r.new_full(r.shape, 2.0),
            )
            local = (pred[:, :LOCAL] - nxt[:, :LOCAL]).square()
            loss = (
                local.mean()
                + 1.5 * local[:, 0].mean()
                + 0.5 * local[:, 2].mean()
                + 0.08 * (pred[:, LOCAL:] - nxt[:, LOCAL:]).square().sum(1).mean()
                + F.smooth_l1_loss(reward, r, beta=0.15)
            )
            step(self.dynamics, self.model_opt, loss)
            losses.append(float(loss.detach()))
        self.model_loss = float(np.mean(losses))
        return result
