import json
from pathlib import Path

import numpy as np
import torch

from src.driver import N_FEATURES
from src.policy import forward, load_weights
from src.qnet import Learner, Replay, double_target


def test_selection_is_online_and_only_terminal_kills_bootstrap():
    target = double_target(
        torch.tensor([1.0, 2.0]),
        torch.tensor([1.0, 0.0]),
        torch.tensor([[5.0, 3.0], [5.0, 3.0]]),
        torch.tensor([[2.0, 9.0], [2.0, 9.0]]),
        0.75,
    )
    torch.testing.assert_close(target, torch.tensor([1.0, 3.5]))


def test_replay_copies_observations_and_wraps():
    r = Replay(2)
    state = np.zeros(N_FEATURES)
    for i in range(3):
        state[:] = i
        r.add(state, i, -i, state + 1, i == 2)
    state[:] = 0.0
    assert r.size == 2
    s, a, reward, future, term, _discount = r.sample(np.random.default_rng(0), 32)
    assert torch.all(future == s + 1)
    assert torch.all(a == s[:, 0]) and torch.all(reward == -a)
    assert torch.all(term == (a == 2))


def test_target_sync_and_serialization(tmp_path):
    cfg = json.loads(Path("configs/ddqn.json").read_text())
    cfg.update(sync=2, capacity=64, batch=8)
    net = Learner(cfg)
    rng = np.random.default_rng(2)
    for i in range(64):
        net.memory.add(
            rng.normal(size=N_FEATURES), i % 9, 1.0, rng.normal(size=N_FEATURES), False
        )
    assert np.isfinite(net.update(rng))
    assert any(
        not torch.equal(x, y)
        for x, y in zip(net.online.parameters(), net.target.parameters())
    )
    net.update(rng)
    assert all(
        torch.equal(x, y)
        for x, y in zip(net.online.parameters(), net.target.parameters())
    )
    net.save(tmp_path / "policy.npz", True)
    weights, mask = load_weights(tmp_path / "policy.npz")
    assert mask
    x = rng.normal(size=N_FEATURES).astype("f")
    output = net.online(torch.from_numpy(x)).detach().numpy()
    np.testing.assert_allclose(forward(x, weights), output, atol=1e-6)


def test_multistep_flush_respects_truncation_and_no_cross_race_leakage():
    from src.qnet import Returns

    buf = Replay(6)
    queue = Returns(buf, 0.5, 3)
    for i in range(4):
        queue.push(i, i, 2, i + 1, False, i == 3)
    np.testing.assert_allclose(buf.r[:4], [3.5, 3.5, 3.0, 2.0])
    np.testing.assert_allclose(buf.discount[:4], [0.125, 0.125, 0.25, 0.5])
    np.testing.assert_allclose(buf.next_s[:4, 0], [3, 4, 4, 4])
    np.testing.assert_allclose(buf.terminal[:4], 0.0)
    queue.push(20, 1, 1, 21, True, False)
    assert not queue.queue and buf.terminal[4] and buf.r[4] == 1
