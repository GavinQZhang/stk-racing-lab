"""Numerical checks of one-step policy updates using synthetic trajectories."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.actor_critic import categorical, gae
from src.guarded import Guarded, objective
from src.imagination import LOCAL, basis, position, state_levels, windows
from src.sprint import DIM, N_ACTIONS


def make(variant):
    cfg = json.loads(Path("configs/imagination.json").read_text())
    cfg["model"].update(minibatch=5, model_updates=2, value_epochs=2, windows=8)
    torch.manual_seed(17)
    return Guarded(cfg["model"], cfg["gamma"], variant)


@torch.no_grad()
def rollout(agent, seed=3):
    torch.manual_seed(seed)
    x = torch.randn(13, DIM).clamp(-2, 2)
    x[:, LOCAL:] = basis(torch.arange(13) * 6.7 + 870)
    a = torch.arange(len(x)) % N_ACTIONS
    lp = agent.actor(x).log_softmax(-1).gather(1, a[:, None]).flatten()
    cut = torch.zeros(len(x))
    cut[5] = cut[-1] = 1
    term = cut.clone()
    term[5] = 0
    return tuple(
        t.numpy() for t in (x, a, torch.randn(len(x)), x.roll(-1, 0), term, cut, lp)
    )


def test_blend_cancels_in_expectation_even_after_the_policy_moves():
    torch.manual_seed(53)
    logits = torch.randn(4, N_ACTIONS, dtype=torch.float64, requires_grad=True)
    p, lp = categorical(logits)
    behavior, ref = categorical(2 * torch.randn_like(logits))
    advantage = 5 * torch.randn_like(logits)
    # Deliberately poor control, fixed across the possible sampled actions.
    control = (-3 * advantage).requires_grad_()
    cfg = {"entropy": 0.032, "trust": 0.19}
    exact = (p * (advantage - cfg["entropy"] * lp - cfg["trust"] * (lp - ref))).sum()
    estimate = 0
    for a in range(N_ACTIONS):
        gain = objective(
            logits,
            ref,
            control,
            torch.full((len(p),), a),
            ref[:, a],
            advantage[:, a],
            cfg,
        )
        estimate = estimate + (behavior[:, a] * gain).sum()
    torch.testing.assert_close(estimate, exact, rtol=1e-12, atol=1e-12)
    expected = torch.autograd.grad(exact, logits)[0]
    estimate.backward()
    torch.testing.assert_close(logits.grad, expected, rtol=1e-12, atol=1e-12)
    assert control.grad is None


def test_vertices_and_real_only_use_distinct_unclipped_terms():
    logits = torch.arange(N_ACTIONS).float().expand(2, -1)
    ref = torch.zeros_like(logits).log_softmax(-1)
    actions = torch.tensor([8, 0])
    old = torch.tensor([0.05, 0.3]).log()
    adv = torch.tensor([7.0, -13.0])
    cfg = {"entropy": 0, "trust": 0}
    p = logits.softmax(-1)
    q = (logits - 3).square()
    vertices = objective(logits, ref, q, actions, old, None, cfg)
    blend = objective(logits, ref, q, actions, old, adv, cfg)
    real = objective(logits, ref, torch.zeros_like(q), actions, old, adv, cfg)
    chosen = (torch.arange(2), actions)
    ratio = p[chosen] / old.exp()
    torch.testing.assert_close(vertices, (p * q).sum(-1))
    torch.testing.assert_close(blend, vertices + ratio * (adv - q[chosen]))
    torch.testing.assert_close(real, ratio * adv)


def test_all_discrete_actions_are_evaluated_at_the_right_difficulty():
    agent = make("vertices")
    batch = rollout(agent)
    states = torch.from_numpy(batch[0])
    context = torch.tensor(state_levels(batch[5], [2, 1])).float()
    assert context.tolist() == [2] * 6 + [1] * 7
    ref = torch.randn(len(states), N_ACTIONS).log_softmax(-1)
    control = agent.controls(states, context, ref)
    assert not control.requires_grad
    with torch.no_grad():
        values = []
        for action in torch.eye(N_ACTIONS):
            nxt, _, r = agent.model(
                states, position(states), action.expand(len(states), -1), context
            )
            values.append(r + agent.gamma * agent.critic(nxt).flatten())
        q = torch.stack(values, 1)
        baseline = (ref.exp() * q).sum(-1, keepdim=True)
        torch.testing.assert_close(control, q - baseline)
        torch.testing.assert_close((ref.exp() * control).sum(-1), torch.zeros(len(q)))


def test_matched_training_draws_critic_reference_and_diagnostics():
    vertices, blend, real = [make(name) for name in ("vertices", "blend", "actor_only")]
    batch = rollout(vertices)
    states = torch.from_numpy(batch[0])
    with torch.no_grad():
        before = vertices.actor(states)
        v = vertices.critic(states).flatten().numpy()
        nv = vertices.critic(torch.from_numpy(batch[3])).flatten().numpy()
        advantage = gae(
            batch[2], v, nv, *batch[4:6], vertices.gamma, vertices.cfg["gae"]
        )
    real.model.register_forward_pre_hook(
        lambda *_: pytest.fail("actor_only used model")
    )
    for agent in (vertices, blend, real):
        draws = []
        hook = agent.actor.register_forward_pre_hook(
            lambda _, args, draws=draws: draws.append(args[0])
        )
        torch.manual_seed(17001)
        metrics = agent.learn(batch, 0.5, [1, 2])
        hook.remove()
        assert len(draws) == agent.updates + 1 == 19
        rng = torch.Generator().manual_seed(1_017_001)
        for draw in draws[:-1]:
            ix = torch.randint(len(states), (5,), generator=rng)
            torch.testing.assert_close(draw, states[ix], atol=0, rtol=0)
        torch.testing.assert_close(agent.reference(states), before)
        assert all(
            p.grad is None
            for m in (agent.model, agent.critic, agent.reference)
            for p in m.parameters()
        )
        assert agent.policy_opt.param_groups[0]["lr"] == pytest.approx(
            0.65 * agent.cfg["actor_lr"]
        )
        assert np.isfinite(metrics).all()
        assert agent.diag["gae_rms"] == pytest.approx(np.sqrt(np.mean(advantage**2)))
        with torch.no_grad():
            p, lp = categorical(agent.actor(states))
            kl = (p * (lp - before.log_softmax(-1))).sum(-1).mean().item()
            assert agent.diag["kl"] == pytest.approx(kl)
            assert (
                metrics[2] == agent.diag["entropy"] == -(p * lp).sum(-1).mean().item()
            )
        torch.testing.assert_close(
            agent.critic.state_dict(), vertices.critic.state_dict(), rtol=0, atol=0
        )
    assert real.buffer is None and not real.model_opt.state
    assert real.diag["q_rms"] == 0 and real.diag["residual_rms"] == real.diag["gae_rms"]
    assert blend.diag["q_rms"] == vertices.diag["q_rms"] > 0
    torch.testing.assert_close(vertices.model.state_dict(), blend.model.state_dict())
    torch.testing.assert_close(blend.buffer, windows(batch, [1, 2], 4))


def test_zero_control_reproduces_real_only_through_all_optimizer_steps(monkeypatch):
    blend = make("blend")
    real = make("actor_only")
    batch = rollout(real)
    monkeypatch.setattr(blend, "controls", real.controls)
    torch.manual_seed(17001)
    corrected = blend.learn(batch, 0.25, [1, 2])
    torch.manual_seed(17001)
    ordinary = real.learn(batch, 0.25, [1, 2])
    np.testing.assert_array_equal(corrected, ordinary)
    for a, b in zip(blend.arrays(), real.arrays(), strict=True):
        np.testing.assert_array_equal(a, b)
    torch.testing.assert_close(
        blend.policy_opt.state_dict(), real.policy_opt.state_dict(), rtol=0, atol=0
    )


def test_checkpoint_preserves_the_next_update_and_replay_tail(tmp_path):
    agent = make("blend")
    agent.learn(rollout(agent), 0, [1, 2])
    old = agent.buffer
    file = tmp_path / "guarded.pt"
    torch.save(agent.checkpoint(), file)
    resumed = make("blend")
    resumed.restore(torch.load(file, weights_only=True))
    batch = rollout(agent, seed=4)
    for model in (agent, resumed):
        torch.manual_seed(17002)
        model.learn(batch, 0.25, [2, 1])
    assert agent.diag == resumed.diag and agent.updates == resumed.updates == 36
    for a, b in zip(agent.arrays(), resumed.arrays(), strict=True):
        np.testing.assert_array_equal(a, b)
    fresh = windows(batch, [2, 1], 4)
    for previous, new, kept in zip(old, fresh, resumed.buffer, strict=True):
        torch.testing.assert_close(kept, torch.cat((previous, new))[-8:])


def test_unknown_variant_rejected():
    with pytest.raises(ValueError, match="variant"):
        make("unknown")
