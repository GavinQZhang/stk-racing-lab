"""Offline checks for the four-decision return decomposition."""

import numpy as np
import pytest
import torch

from scripts import return_gap as gap
from src.imagination import basis


class Dynamics:
    """Use both the last predicted speed and the current recorded command."""

    def __call__(self, x, distance, actions, levels):
        assert actions.shape == (len(x), gap.A)
        code = actions.argmax(1)
        y = x.clone()
        y[:, 0] = 2 * x[:, 0] + code
        y[:, 18] = code // 3 - 1
        y[:, 19] = code % 3 - 1
        return y, distance + 1, x[:, 0] + distance + levels + code


class Value(torch.nn.Module):
    def forward(self, x):
        return (3 * x[:, 0] - x[:, 29] + x[:, 18]).unsqueeze(1)


def fixture():
    n = 2 * gap.A
    i = np.arange(n)
    a = np.stack([i % 9, (i + 2) % 9, (i * 4) % 9, 8 - i % 9], axis=1)
    levels = 1 + i // 9
    r = (i[:, None] + np.arange(4)).astype(np.float32)
    x = np.zeros((n, 5, gap.DIM), dtype=np.float32)
    x[:, 0, 48:] = basis(torch.zeros(n)).numpy()
    x[:, 1:4, 0] = -999  # Must not teacher-force intermediate engine states.
    x[:, 1:, 18:20] = np.stack(divmod(a, 3), axis=-1) - 1
    x[:, -1, 29] = i
    return x, a, r, levels


def test_features_partition_and_semantics():
    coords = [j for group in gap.FEATURES.values() for j in group]
    assert sorted(coords) == list(range(gap.DIM))
    assert set(gap.FEATURES["drift"]) == {21, 22, 45}
    assert set(gap.FEATURES["opponents"]) == set(range(28, 40))
    assert set(gap.FEATURES["previous_action"]) == {18, 19}


def test_integral_interaction_and_reversal():
    def critic(x):
        return x[:, 0] * x[:, 1] + x[:, 2] ** 3

    x = torch.tensor([[1, 2, -2], [0, 4, 1]], dtype=torch.float64)
    y = torch.tensor([[3, 6, 1], [2, 4, 1]], dtype=torch.float64)
    # Each term in the product gets the change times its partner's midpoint.
    want = torch.tensor([[8, 8, 9], [8, 0, 0]], dtype=x.dtype)
    torch.testing.assert_close(gap.contributions(critic, x, y), want)
    torch.testing.assert_close(gap.contributions(critic, y, x), -want)
    with pytest.raises(AssertionError):
        gap.contributions(critic, x, y[:1])
    with pytest.raises(AssertionError):
        gap.contributions(critic, x, y, order=1)


def test_replay_observed_actions_discount_and_group_sign():
    x, a, r, levels = fixture()
    gamma = 0.5
    got = gap.playback(Dynamics(), Value(), x, a, r, levels, gamma)
    v = np.zeros(len(a))
    total = np.zeros(len(a))
    for step, command in enumerate(a.T):
        total += gamma**step * (v + step + levels + command)
        v = 2 * v + command
    prev = a[:, -1] // 3 - 1
    index = np.arange(len(a))
    assert all(m.shape == (2, gap.A) for m in got.values())
    for name, values in {
        "predicted_rewards": total,
        "observed_rewards": r @ np.array([1, 0.5, 0.25, 0.125]),
        "predicted_boot": (3 * v + prev) / 16,
        "observed_boot": (prev - index) / 16,
        "value_speed": 3 * v / 16,
        "value_opponents": index / 16,
        "value_previous_action": 0,
    }.items():
        np.testing.assert_allclose(got[name].ravel(), values)
    tree = {"direct4": 1.0, "boot4": 2.0, "full": np.full((2, gap.A), 5.0)}
    parts = gap.pieces(got, tree)
    np.testing.assert_allclose(parts["state_speed"].ravel(), -3 * v / 16)
    np.testing.assert_allclose(parts["state_opponents"].ravel(), -index / 16)
    np.testing.assert_allclose(
        parts["tree"] + parts["continuation_and_entropy"], parts["fixed_predicted"]
    )
    np.testing.assert_allclose(
        parts["fixed_predicted"]
        + parts["reward_correction"]
        + parts["state_correction"],
        parts["fixed_observed"],
    )
    np.testing.assert_allclose(
        parts["fixed_observed"] + parts["tail_correction"], tree["full"]
    )
    got["value_speed"][0, 0] += 1
    with pytest.raises(AssertionError):
        gap.pieces(got, tree)


def test_bad_action_history_or_horizon_rejected():
    x, a, r, levels = fixture()
    with pytest.raises(AssertionError):
        gap.playback(Dynamics(), Value(), x, a[:, :3], r[:, :3], levels, 0.5)
    x[1, -1, 19] += 1
    with pytest.raises(AssertionError):
        gap.playback(Dynamics(), Value(), x, a, r, levels, 0.5)


def test_persisted_contrasts_and_input_hashes(monkeypatch, tmp_path):
    """Two identities, moving 25 points of mass from cruise to lift."""
    monkeypatch.setattr(gap, "EPOCHS", (2,))
    monkeypatch.setattr(gap, "modules", lambda *_: (Dynamics(), Value(), None, None))
    config = tmp_path / "configs"
    forks = tmp_path / "forks"
    snapshots = tmp_path / "snapshots"
    out = tmp_path / "out"
    for directory in (config, forks, snapshots):
        directory.mkdir()
    study = {"gamma": 0.5}
    gap.save_once(config / "imagination.json", study)
    x, a, r, levels = fixture()
    engine = forks / "engine.npz"
    np.savez(engine, states=x, actions=a, rewards=r)
    prefixes = forks / "prefixes.csv"
    gap.write(prefixes, [{"difficulty": d, "engine_seed": 10 * d} for d in levels])
    source = snapshots / "directions.npz"
    p = np.zeros((2, gap.A))
    p[:, 4] = 1.0
    after = p.copy()
    after[:, 3] += 0.25
    after[:, 4] -= 0.25
    np.savez(
        source,
        **{
            "2.p": p,
            "2.after": after,
            "2.direct4": p,
            "2.boot4": p,
            "2.full": np.arange(2 * gap.A).reshape(2, gap.A) * 8,
        },
    )
    snapshot = snapshots / f"{gap.label(2)}.npz"
    np.savez(snapshot, unused=p)
    gap.save_once(
        snapshots / "probe.json",
        {
            "study": study,
            "engine_sha256": gap.sha256(engine),
            "prefixes_sha256": gap.sha256(prefixes),
            "sha256": {q.name: gap.sha256(q) for q in (source, snapshot)},
        },
    )
    gap.run(tmp_path, forks, snapshots, out)
    gap.run(tmp_path, forks, snapshots, out, verify=True)
    rows = gap.read(out / "returns.csv")
    assert len(rows) == 2 * (8 + len(gap.FEATURES))
    assert all(row["states"] == row["clusters"] == "2" for row in rows)
    actual = {r["target"]: float(r["mean"]) for r in rows if r["term"] == "complete"}
    assert actual == {"middle_lift_minus_cruise": -8.0, "probability_change": -2.0}
    original = prefixes.read_bytes()
    prefixes.write_bytes(original + b"\n")
    with pytest.raises(AssertionError):
        gap.run(tmp_path, forks, snapshots, out, verify=True)
    prefixes.write_bytes(original)
    rows[0]["mean"] = "31"
    gap.write(out / "returns.csv", rows)
    with pytest.raises(AssertionError):
        gap.run(tmp_path, forks, snapshots, out, verify=True)


def test_high_curvature_critic_matches_endpoints():
    """A saturated tail network can put most of the gradient near mid-path."""
    start = torch.tensor([[-6.0, 3.0], [6.0, -3.0]], dtype=torch.float64)
    end = -start

    def critic(x):
        return x[:, 0].tanh() + x[:, 1].tanh()

    attribution = gap.contributions(critic, start, end, order=64)
    torch.testing.assert_close(
        attribution, end.tanh() - start.tanh(), atol=1e-8, rtol=0
    )
