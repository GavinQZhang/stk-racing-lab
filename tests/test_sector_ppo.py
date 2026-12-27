"""Synthetic sector rollouts and offline SGD replay. No simulator required."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.sector_ppo import SectorPPO


def config():
    return json.loads(Path("configs/sectors.json").read_text())


def probabilities(states, params):
    w1, b1, w2, b2, w3, b3 = params
    h = np.tanh(states @ w1.T + b1)
    logits = np.tanh(h @ w2.T + b2) @ w3.T + b3
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def test_actor_snapshot_prior_and_layout():
    cfg = config()
    model = SectorPPO(17, cfg)
    arrays = model.arrays()
    assert [a.shape for a in arrays] == [
        (64, 64),
        (64,),
        (32, 64),
        (32,),
        (3, 32),
        (3,),
    ]
    assert all(a.dtype == np.float32 for a in arrays)
    prior = np.asarray(cfg["ppo"]["prior"], dtype=np.float32)
    np.testing.assert_array_equal(arrays[-2], 0)
    np.testing.assert_array_equal(arrays[-1], np.log(prior))
    x = np.random.default_rng(1).normal(size=(10, 64)).astype("f")
    np.testing.assert_allclose(
        probabilities(x, arrays), np.tile(prior, (10, 1)), atol=1e-7
    )
    for a in arrays:
        a.fill(np.nan)
    assert all(np.isfinite(a).all() for a in model.arrays())


def test_selected_probabilities_sign_sensitive_clipping_and_kl_stop():
    cfg = config()
    model = SectorPPO(17, cfg)
    prior = np.array(cfg["ppo"]["prior"])
    # The initial critic predicts zero. These returns are already standardized.
    ret = np.array([1, 1, -1, -1, 1, -1], dtype=np.float32)
    ratio = np.array([2.0, 0.6, 2.0, 0.6, 1.0, 1.0])
    oldp = (prior[1] / ratio).astype("f")
    before = model.arrays()
    stats = model.update(np.zeros((6, 64), "f"), np.ones(6, np.int64), oldp, ret, 1)
    entropy = -(prior * np.log(prior)).sum()
    eps = cfg["ppo"]["clip"]
    surrogate = np.mean([1 + eps, 0.6, -2, -(1 - eps), 1, -1])
    assert stats["steps"] == 0
    assert stats["entropy"] == pytest.approx(entropy)
    assert stats["value_loss"] == 1
    assert stats["kl"] == pytest.approx((ratio - 1 - np.log(ratio)).mean())
    assert stats["clip_fraction"] == pytest.approx(4 / 6)
    assert stats["policy_loss"] == pytest.approx(
        -surrogate - cfg["ppo"]["entropy_start"] * entropy
    )
    for a, b in zip(before, model.arrays(), strict=True):
        np.testing.assert_array_equal(a, b)


def test_replay_matches_every_update_despite_external_rng_draws():
    cfg = config()
    cfg["epochs"] = 3
    cfg["ppo"].update(minibatch=32, target_kl=10.0)
    rng = np.random.default_rng(5)
    tape = []
    state = torch.get_rng_state()
    model = SectorPPO(37, cfg)
    for epoch, n in enumerate((97, 80, 65), start=1):
        x = rng.normal(size=(n, 64)).astype("f")
        p = probabilities(x, model.arrays())
        a = np.array([rng.choice(3, p=row) for row in p], dtype=np.int64)
        ret = (a == 1).astype("f")
        adv = ret - model.critic(torch.from_numpy(x)).detach().numpy().flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        batch = (x, a, p[np.arange(n), a], ret)
        stats = model.update(*batch, epoch)
        assert stats["steps"] == ((n + 31) // 32) * cfg["ppo"]["epochs_per_batch"]
        assert all(isinstance(v, float) and np.isfinite(v) for v in stats.values())
        assert stats["entropy_coef"] == pytest.approx([0.012, 0.007, 0.002][epoch - 1])
        post = probabilities(x, model.arrays())
        assert post[:, 1].mean() > p[:, 1].mean()
        np.testing.assert_allclose(
            post,
            model.actor(torch.from_numpy(x)).softmax(-1).detach().numpy(),
            atol=1e-6,
        )
        assert stats["entropy"] == pytest.approx(-(post * np.log(post)).sum(1).mean())
        ratio = post[np.arange(n), a] / batch[2]
        eps = cfg["ppo"]["clip"]
        objective = np.minimum(ratio * adv, np.clip(ratio, 1 - eps, 1 + eps) * adv)
        assert stats["policy_loss"] == pytest.approx(
            -objective.mean() - stats["entropy_coef"] * stats["entropy"], abs=1e-6
        )
        tape.append((batch, stats, model.arrays()))
    assert torch.equal(state, torch.get_rng_state())

    with torch.random.fork_rng(devices=[]):
        torch.rand(101)
        replay = SectorPPO(37, cfg)
        for epoch, (batch, expected, arrays) in enumerate(tape, start=1):
            torch.rand(11)
            assert replay.update(*batch, epoch) == expected
            for a, b in zip(arrays, replay.arrays(), strict=True):
                assert a.tobytes() == b.tobytes()


def test_single_valid_gate_and_rejection_of_padding():
    model = SectorPPO(73, config())
    x = np.eye(1, 64, dtype="f")
    a = np.zeros(1, np.int64)
    ret = np.ones(1, "f")
    with pytest.raises(ValueError, match="probabilities"):
        model.update(x, a, np.zeros(1, "f"), ret, 1)
    with pytest.raises(ValueError, match="nonempty"):
        model.update(x[:0], a[:0], ret[:0], ret[:0], 1)
    stats = model.update(x, a, np.array([0.75], "f"), ret, 1)
    assert 0 <= stats["value_loss"] < 1
    assert np.isfinite(list(stats.values())).all()


def test_fresh_batch_stops_after_first_kl_crossing_and_clips_both_gradients():
    cfg = config()
    cfg["ppo"].update(target_kl=1e-7, minibatch=8)
    model = SectorPPO(73, cfg)
    x = np.ones((16, 64), dtype="f")
    a = np.arange(16, dtype=np.int64) % 2
    oldp = np.array(cfg["ppo"]["prior"], dtype="f")[a]
    stats = model.update(x, a, oldp, a.astype("f") + 10, 1)
    assert stats["kl"] > cfg["ppo"]["target_kl"] and stats["steps"] == 1
    for network in (model.actor, model.critic):
        grads = torch.cat([p.grad.flatten() for p in network.parameters()])
        assert torch.linalg.vector_norm(grads).item() == pytest.approx(0.5, abs=1e-6)
