"""CPU PPO for one categorical choice per visited gate. No engine imports."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _network(outputs):
    net = nn.Sequential(
        nn.Linear(64, 64, device="cpu", dtype=torch.float32),
        nn.Tanh(),
        nn.Linear(64, 32, device="cpu", dtype=torch.float32),
        nn.Tanh(),
        nn.Linear(32, outputs, device="cpu", dtype=torch.float32),
    )
    for layer in (net[0], net[2]):
        nn.init.orthogonal_(layer.weight, gain=2**0.5)
        nn.init.zeros_(layer.bias)
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def _step(net, opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
    opt.step()


def _policy(logits, actions, old_logp, advantage, clip, coef):
    lp = logits.log_softmax(-1)
    entropy = -(lp.exp() * lp).sum(-1).mean()
    change = lp.gather(1, actions[:, None]).flatten() - old_logp
    ratio = change.exp()
    objective = torch.minimum(
        ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage
    )
    return -objective.mean() - coef * entropy, entropy, change


class SectorPPO:
    """Replay a sequence of rollout batches with a private minibatch RNG."""

    def __init__(self, seed, cfg):
        self.epochs = cfg["epochs"]
        self.cfg = cfg["ppo"]
        prior = np.asarray(self.cfg["prior"], dtype=np.float32)
        if prior.shape != (3,) or np.any(prior <= 0) or not np.isclose(prior.sum(), 1):
            raise ValueError(
                "Expected three positive option probabilities summing to one"
            )
        # Linear constructors and orthogonal initialization use the global CPU RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.actor = _network(3)
            self.critic = _network(1)
        with torch.no_grad():
            self.actor[-1].bias.copy_(torch.from_numpy(np.log(prior)))
        self.rng = torch.Generator(device="cpu").manual_seed(int(seed))
        self.actor_opt = torch.optim.Adam(
            self.actor.parameters(), lr=self.cfg["actor_lr"], eps=1e-5
        )
        self.critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=self.cfg["critic_lr"]
        )

    def arrays(self):
        """Snapshot the six actor tensors in PyTorch linear-layer order."""
        return tuple(p.detach().numpy().copy() for p in self.actor.parameters())

    def update(self, states, actions, oldp, returns, epoch):
        """Train on valid rows only. oldp contains the selected option probabilities.

        Diagnostics describe the final models on the entire batch. policy_loss
        includes the entropy bonus. steps counts applied minibatches.
        """
        n = len(states)
        if not 1 <= epoch <= self.epochs:
            raise ValueError("Expected a one-based training epoch")
        if (
            not n
            or states.shape != (n, 64)
            or any(v.shape != (n,) for v in (actions, oldp, returns))
        ):
            raise ValueError("Expected a nonempty flat batch of gate decisions")
        if actions.dtype != np.int64 or np.any((actions < 0) | (actions >= 3)):
            raise ValueError("Expected option indices in [0, 2]")
        if not np.all((0 < oldp) & (oldp <= 1)):
            raise ValueError("Expected positive selected probabilities at most one")
        if not np.isfinite(states).all() or not np.isfinite(returns).all():
            raise ValueError("Expected finite states and returns")

        cfg = self.cfg
        progress = (epoch - 1) / max(self.epochs - 1, 1)
        coef = (1 - progress) * cfg["entropy_start"] + progress * cfg["entropy_end"]
        x = torch.from_numpy(states).float()
        a = torch.from_numpy(actions)
        old_logp = torch.from_numpy(oldp).float().log()
        target = torch.from_numpy(returns).float()
        # Both target and standardized advantage stay fixed across all passes.
        with torch.no_grad():
            adv = target - self.critic(x).flatten()
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

        @torch.no_grad()
        def diagnostics():
            loss, entropy, change = _policy(
                self.actor(x), a, old_logp, adv, cfg["clip"], coef
            )
            # Sampled forward KL. The tape contains only the chosen action's p.
            kl = (change.expm1() - change).mean()
            clipped = (change.exp() - 1).abs() > cfg["clip"]
            return {
                "entropy": entropy.item(),
                "policy_loss": loss.item(),
                "kl": kl.item(),
                "clip_fraction": clipped.float().mean().item(),
            }

        metrics = diagnostics()
        steps = 0
        for _ in range(cfg["epochs_per_batch"]):
            if metrics["kl"] >= cfg["target_kl"]:
                break
            order = torch.randperm(n, generator=self.rng, device="cpu")
            for ix in order.split(cfg["minibatch"]):
                loss, _, _ = _policy(
                    self.actor(x[ix]), a[ix], old_logp[ix], adv[ix], cfg["clip"], coef
                )
                value_loss = F.mse_loss(self.critic(x[ix]).flatten(), target[ix])
                _step(self.actor, self.actor_opt, loss)
                _step(self.critic, self.critic_opt, value_loss)
                steps += 1
                metrics = diagnostics()
                if metrics["kl"] >= cfg["target_kl"]:
                    break
        with torch.no_grad():
            metrics["value_loss"] = F.mse_loss(self.critic(x).flatten(), target).item()
        return dict(metrics, steps=float(steps), entropy_coef=float(coef))
