"""One-step categorical controls for the racing world-model experiment.

At a fixed state, let b denote the behavior policy, p the current policy
and c a fixed, centered table. For a ~ b with full support,

    E_b[p(a)/b(a) * (A(a) - c(a))] + sum_a p(a)c(a) = sum_a p(a)A(a).

This identity also holds for gradients with respect to p's parameters.
Here c is fitted on the incoming data and the same batch is reused, so the
identity alone does not guarantee unbiased updates or lower variance.
"""

import numpy as np
import torch

from .actor_critic import categorical, step
from .imagination import Imagination, position, state_levels
from .sprint import N_ACTIONS


def objective(logits, ref_lp, control, actions, old_lp, advantage, cfg):
    """Return a per-state surrogate. Omit the real residual for vertices."""
    p, lp = categorical(logits)
    control = control.detach()
    gain = (p * control).sum(-1)
    if advantage is not None:
        taken = actions[:, None]
        ratio = (lp.gather(1, taken).flatten() - old_lp).exp()
        gain = gain + ratio * (advantage - control.gather(1, taken).flatten())
    entropy = -(p * lp).sum(-1)
    kl = (p * (lp - ref_lp)).sum(-1)
    return gain + cfg["entropy"] * entropy - cfg["trust"] * kl


class Guarded(Imagination):
    """Compare a one-step model, a control variate and a real-only update."""

    def __init__(self, cfg, gamma, variant):
        if variant not in ("vertices", "blend", "actor_only"):
            raise ValueError(f"Unknown guarded variant: {variant}")
        super().__init__(cfg, gamma)
        self.variant = variant

    @torch.no_grad()
    def controls(self, states, context, ref_lp):
        """Evaluate every discrete action once per real state, in bounded blocks."""
        if self.variant == "actor_only":
            return torch.zeros_like(ref_lp)
        eye = torch.eye(N_ACTIONS, dtype=states.dtype, device=states.device)
        q = torch.empty_like(ref_lp)
        block = self.cfg["minibatch"]
        for start in range(0, len(states), block):
            ix = slice(start, start + block)
            x = states[ix]
            nxt, _, reward = self.model(
                x.repeat_interleave(N_ACTIONS, 0),
                position(x).repeat_interleave(N_ACTIONS),
                eye.repeat(len(x), 1),
                context[ix].repeat_interleave(N_ACTIONS),
            )
            values = reward + self.gamma * self.critic(nxt).flatten()
            q[ix] = values.reshape(len(x), N_ACTIONS)
        return q - (ref_lp.exp() * q).sum(-1, keepdim=True)

    def learn(self, batch, progress, levels):
        cfg = self.cfg
        seed = torch.initial_seed()
        states, advantage, critics = self.fit(
            batch, levels, fit_model=self.variant != "actor_only", critic_seed=seed
        )
        actions = torch.from_numpy(batch[1])
        old_lp = torch.from_numpy(batch[6])
        context = torch.as_tensor(state_levels(batch[5], levels), dtype=states.dtype)
        ref_lp = self.reference(states).log_softmax(-1)
        control = self.controls(states, context, ref_lp)

        for group in self.policy_opt.param_groups:
            group["lr"] = cfg["actor_lr"] * (1 - 0.7 * progress)
        # Give all variants the same current-batch draws for a given epoch seed
        # and batch size, independently of replay sampling and critic fitting.
        rng = torch.Generator().manual_seed(seed + 1_000_000)
        losses = []
        for _ in range(cfg["actor_updates"]):
            ix = torch.randint(len(states), (cfg["minibatch"],), generator=rng)
            loss = -objective(
                self.actor(states[ix]),
                ref_lp[ix],
                control[ix],
                actions[ix],
                old_lp[ix],
                None if self.variant == "vertices" else advantage[ix],
                cfg,
            ).mean()
            step(self.actor, self.policy_opt, loss)
            losses.append(loss.item())
            self.updates += 1

        with torch.no_grad():
            p, lp = categorical(self.actor(states))
            entropy = -(p * lp).sum(-1).mean().item()
            residual = advantage - control.gather(1, actions[:, None]).flatten()
            self.diag.update(
                entropy=entropy,
                kl=(p * (lp - ref_lp)).sum(-1).mean().item(),
                q_rms=(ref_lp.exp() * control.square()).sum(-1).mean().sqrt().item(),
                gae_rms=advantage.square().mean().sqrt().item(),
                residual_rms=residual.square().mean().sqrt().item(),
            )
        return np.array([np.mean(losses), np.mean(critics), entropy])
