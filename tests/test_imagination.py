"""Regression tests for the model, the simulator boundary and method switches."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.efficiency import ARMS, Demonstrator, build, handoff, phase
from scripts.evaluate import policy
from src.driver import tactical_state
from src.imagination import (
    Dynamics,
    Imagination,
    actor_objective,
    basis,
    position,
    windows,
)
from src.policy import forward
from src.race import make_race
from src.rollout import evaluate
from src.sprint import DIM, features


def config():
    return json.loads(Path("configs/imagination.json").read_text())


def batch():
    torch.manual_seed(121)
    x = torch.randn(13, DIM).clamp(-2, 2)
    x[:, 48:] = basis(torch.arange(13) * 6.2)
    cut = torch.zeros(13)
    cut[5] = cut[12] = 1
    term = cut.clone()
    term[5] = 0
    return [
        a.numpy()
        for a in (
            x,
            torch.arange(13) % 9,
            torch.arange(13).float(),
            x.roll(-1, 0),
            term,
            cut,
            cut * 0,
        )
    ]


def test_wrap_and_differentiable_basis():
    d = torch.tensor(
        [-5.0, 0.0, 1.0, 10.0, 20.0, 173.0, 870.0, 879.0, 880.0, 892.0],
        requires_grad=True,
    )
    b = basis(d)
    torch.testing.assert_close(b.sum(1), torch.full_like(d, 3.0))
    x = torch.cat([torch.zeros(len(d), 48), b], 1)
    torch.testing.assert_close(position(x), d.remainder(880), atol=1e-4, rtol=1e-6)
    position(x).sum().backward()
    torch.testing.assert_close(d.grad, torch.ones_like(d))


def test_no_terminal_or_reset_in_model_windows():
    x, a, r, ns, l = windows(batch(), [1, 2], 4)
    assert r[:, 0].tolist() == [0, 1, 6, 7, 8]
    assert r[:, -1].tolist() == [3, 4, 9, 10, 11]
    assert l.tolist() == [1, 1, 2, 2, 2]
    d = position(x)
    new, _, _ = Dynamics()(x, d, F.one_hot(a[:, 0], 9).float(), l)
    torch.testing.assert_close(new[:, 18], (a[:, 0] // 3 - 1).float())
    torch.testing.assert_close(new[:, 19], (a[:, 0] % 3 - 1).float())
    torch.testing.assert_close(ns[:, 0], torch.from_numpy(batch()[0])[[1, 2, 7, 8, 9]])


def test_gradient_flows_through_frozen_model_without_entropy_or_kl():
    torch.set_num_threads(1)
    cfg = dict(config()["model"], entropy=0, trust=0)
    agent = Imagination(cfg, 0.98)
    agent.model.requires_grad_(False)
    agent.critic.requires_grad_(False)
    x, _, _, _, levels = windows(batch(), [1, 2], 4)
    obj = actor_objective(
        agent.model, agent.actor, agent.critic, x, levels, agent.reference, cfg, 0.98
    )
    (-obj).backward()
    assert all(
        p.grad is None
        for m in (agent.reference, agent.model, agent.critic)
        for p in m.parameters()
    )
    assert all(
        torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in agent.actor.parameters()
    )


def test_same_start_handoff_and_optimization_state(tmp_path):
    torch.set_num_threads(1)
    cfg = config()
    base = json.loads(Path("configs/sprint.json").read_text())
    cfg["model"].update(actor_updates=2, model_updates=3, value_epochs=2, minibatch=8)
    initial = [build(arm, 37, cfg, base, 0) for arm in ARMS]
    for i in (1, 2, 3):
        for x, y in zip(initial[0].arrays(), initial[i].arrays(), strict=True):
            np.testing.assert_array_equal(x, y)
    assert phase("warm", 8, cfg) == "world" and phase("warm", 9, cfg) == "ppo"
    assert phase("clone", 1, cfg) == "bc" and phase("clone", 2, cfg) == "ppo"
    m = initial[2]
    data = batch()
    m.diagnose(windows(data, [1, 2], 4))
    err = m.diag["reward_mae_3"]
    metrics = m.learn(data, 0.1, [1, 2])
    assert m.diag["reward_mae_3"] == err and np.isfinite(metrics).all()
    assert m.updates == 2
    saved = tmp_path / "snap.pt"
    torch.save(m.checkpoint(), saved)
    other = initial[3]
    other.restore(torch.load(saved, weights_only=True))
    for obj in (m, other):
        torch.manual_seed(200)
        obj.learn(data, 0.2, [1, 2])
    for x, y in zip(m.arrays(), other.arrays(), strict=True):
        np.testing.assert_array_equal(x, y)
    transfer = handoff(m, initial[0])
    assert not transfer.policy_opt.state and not transfer.value_opt.state
    for sub in ("critic", "actor"):
        for x, y in zip(
            getattr(m, sub).parameters(),
            getattr(transfer, sub).parameters(),
            strict=True,
        ):
            torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_real_teacher_decisions_are_aligned():
    env = make_race(2)
    try:
        demo = Demonstrator(policy(Path("."), "deployed")(42))
        seen = []

        # Velocity is a live engine array. Sample the teacher inputs before
        # env.step, never by reading the previous observation after the step.
        class Reference:
            def act(self, obs):
                t = demo.teacher
                if t.left == 0 and obs["phase"] >= 2:
                    x = features(obs, t.prev, t.choice, t.driver)
                    q = forward(
                        tactical_state(obs, t.prev, t.choice, t.driver), t.params
                    )
                    seen.append((x, int(q.argmax())))
                return demo.act(obs)

        totals, _ = evaluate(env, 42, Reference())
        assert totals["start"] == 4 and len(demo.x) == len(seen) > 50
        np.testing.assert_equal(demo.x, [x for x, _ in seen])
        np.testing.assert_equal(demo.y, [q for _, q in seen])
    finally:
        env.close()


def test_gate_needs_two_consecutive_snapshots_and_hard_performance():
    from scripts.time_eval import confirm, passes

    goal = config()["goal"]
    assert passes([92, 48], [48, 20], 48, goal)
    assert not passes([92, 48], [48, 19], 48, goal)
    assert not passes([91, 48], [48, 21], 48, goal)
    assert not passes([96, 47], [48, 20], 48, goal)
    assert confirm([1, 2, 4, 8, 16], [True, False, True, False, True]) is None
    assert confirm([1, 2, 4, 8, 16], [True, False, True, True, True]) == 8


def test_new_screen_test_and_recording_panels_never_overlap():
    from scripts.sprint_eval import prior_engine_seeds, split_ids
    from scripts.time_eval import fresh_panel
    from src.race import race_seed

    root = Path(".")
    prior = prior_engine_seeds(root)
    for seeds in split_ids(root).values():
        prior.update(map(race_seed, seeds))
    ids = fresh_panel(root, config())
    assert [len(s) for s in ids.values()] == [48, 100, 36]
    keys = {race_seed(x) for seeds in ids.values() for x in seeds}
    assert len(keys) == 184 and not keys.intersection(prior)
