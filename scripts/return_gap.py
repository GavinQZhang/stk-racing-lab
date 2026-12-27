"""Replay the *observed* four actions, with and without learned dynamics.

Future commands here use engine feedback and cannot be known at decision time.
This is an offline diagnostic, not a planner. See docs/directions.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.analyze import read, write
from scripts.branches import interval
from scripts.freeze import sha256
from scripts.sprint_eval import load, save_once
from scripts.world_directions import EPOCHS, A, dot, label, modules
from src.imagination import position
from src.sprint import DIM

# Non-overlapping coordinates of sprint.features. Keep observed track progress
# separate from the local road's shape relative to the kart.
QUADRATURE_ORDER = 64
FEATURES = {
    "speed": (0, 1, 47),
    "centre": (2,),
    "road": (3, 7, *range(8, 18), *range(40, 44), 46),
    "inventory": (4, 5, 6),
    "previous_action": (18, 19),
    "steering": (20, 44),
    "drift": (21, 22, 45),
    "stall": (23,),
    "objects": tuple(range(24, 28)),
    "opponents": tuple(range(28, 40)),
    "progress": tuple(range(48, DIM)),
}


def contributions(critic, real, forecast, order=QUADRATURE_ORDER):
    """Integrate dV/dx along the line segment. Endpoints need not be reachable."""
    assert real.shape == forecast.shape and real.ndim == 2
    diff = forecast - real
    result = torch.zeros_like(diff)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    for t, w in zip((nodes + 1) / 2, weights / 2, strict=True):
        point = (real + t * diff).detach().requires_grad_(True)
        (grad,) = torch.autograd.grad(critic(point).sum(), point)
        result.add_(grad * w)
    result *= diff
    with torch.no_grad():
        torch.testing.assert_close(
            result.sum(1),
            (critic(forecast) - critic(real)).ravel(),
            atol=1e-8,
            rtol=1e-8,
        )
    return result


def playback(model, critic, states, actions, rewards, levels, gamma):
    x = torch.as_tensor(states[:, 0]).contiguous()
    d = position(x)
    levels = torch.as_tensor(levels, dtype=x.dtype)
    h = actions.shape[1]
    assert h == 4 and actions.shape == rewards.shape
    assert states.shape == (len(actions), h + 1, DIM)
    assert sorted(i for group in FEATURES.values() for i in group) == list(range(DIM))
    with torch.no_grad():
        forecast = np.zeros(len(x))
        for t in range(h):
            action = F.one_hot(torch.tensor(actions[:, t], dtype=torch.long), A).float()
            x, d, reward = model(x, d, action, levels)
            forecast += gamma**t * reward.double().numpy()
        end = torch.as_tensor(states[:, -1]).double()
        x = x.double()
        torch.testing.assert_close(end[:, 18:20], x[:, 18:20], atol=0, rtol=0)
        critic = critic.double()
        result = {
            "predicted_rewards": forecast,
            "observed_rewards": rewards @ gamma ** np.arange(h),
            "predicted_boot": gamma**h * critic(x).ravel().numpy(),
            "observed_boot": gamma**h * critic(end).ravel().numpy(),
        }
    attribution = gamma**h * contributions(critic, end, x).numpy()
    for name, indices in FEATURES.items():
        result["value_" + name] = attribution[:, indices].sum(axis=-1)
    return {k: v.reshape(-1, A) for k, v in result.items()}


def pieces(matched, tree):
    """Change to recorded actions, replace the model, then replace bootstrapping."""
    pred = matched["predicted_rewards"] + matched["predicted_boot"]
    obs = matched["observed_rewards"] + matched["observed_boot"]
    virtual = tree["direct4"] + tree["boot4"]
    result = {
        "tree": virtual,
        "fixed_predicted": pred,
        "fixed_observed": obs,
        "complete": tree["full"],
        "continuation_and_entropy": pred - virtual,
        "reward_correction": matched["observed_rewards"] - matched["predicted_rewards"],
        "state_correction": matched["observed_boot"] - matched["predicted_boot"],
        "tail_correction": tree["full"] - obs,
    }
    np.testing.assert_allclose(
        virtual + sum(list(result.values())[4:]), result["complete"], atol=1e-10, rtol=0
    )
    # Sign convention is observed minus predicted, like state_correction.
    groups = {"state_" + k: -matched["value_" + k] for k in FEATURES}
    np.testing.assert_allclose(
        sum(groups.values()), result["state_correction"], atol=1e-7, rtol=1e-7
    )
    result.update(groups)
    return result


def run(root, forks, snapshots, out, verify=False):
    torch.set_num_threads(1)
    config = load(root / "configs/imagination.json")
    gamma = config["gamma"]
    source = snapshots / "directions.npz"
    meta = load(snapshots / "probe.json")
    assert meta["study"] == config and meta["sha256"][source.name] == sha256(source)
    assert meta["engine_sha256"] == sha256(forks / "engine.npz")
    assert meta["prefixes_sha256"] == sha256(forks / "prefixes.csv")
    records = read(forks / "prefixes.csv")
    with np.load(forks / "engine.npz", allow_pickle=False) as z:
        x, a, r = z["states"], z["actions"], z["rewards"]
    levels = np.array([int(row["difficulty"]) for row in records])
    ids = np.array([int(row["engine_seed"]) for row in records])
    np.testing.assert_array_equal(ids, np.repeat(ids[::A], A))
    np.testing.assert_array_equal(a[:, 0], np.arange(len(records)) % A)
    rows = []
    with np.load(source, allow_pickle=False) as archive:
        for e in EPOCHS:
            f = snapshots / f"{label(e)}.npz"
            assert sha256(f) == meta["sha256"][f.name]
            model, critic, _, _ = modules(f, e)
            tree = {
                k.split(".", 1)[1]: archive[k] for k in archive if k.startswith(f"{e}.")
            }
            matched = playback(model, critic, x, a, r, levels, gamma)
            change = tree["after"] - tree["p"]
            for name, matrix in pieces(matched, tree).items():
                for target, vector in [
                    ("middle_lift_minus_cruise", matrix[:, 3] - matrix[:, 4]),
                    ("probability_change", dot(change, matrix)),
                ]:
                    avg, lo, hi = interval(vector, ids[::A])
                    rows.append(
                        {
                            "epoch": e,
                            "target": target,
                            "term": name,
                            "states": len(vector),
                            "clusters": len(np.unique(ids)),
                            "mean": avg,
                            "low": lo,
                            "high": hi,
                        }
                    )
    table = out / "returns.csv"
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
        write(table, rows)
    for row, want in zip(read(table), rows, strict=True):
        assert row.keys() == want.keys()
        for key, v in want.items():
            if isinstance(v, float):
                np.testing.assert_allclose(float(row[key]), v, rtol=1e-6, atol=2e-6)
            elif row[key] != str(v):
                raise ValueError(f"Unexpected {key}")
    contract = {
        "input": sha256(snapshots / "probe.json"),
        "table": sha256(table),
        "groups": {k: list(v) for k, v in FEATURES.items()},
        "quadrature_order": QUADRATURE_ORDER,
    }
    if not verify:
        save_once(out / "manifest.json", contract)
    assert load(out / "manifest.json") == contract
    print(f"Checked {len(rows)} contrasts on {len(records) // A} matched starts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--forks", type=Path, default=Path("results/world-forks"))
    p.add_argument("--snapshots", type=Path, default=Path("results/world-directions"))
    p.add_argument("--out", type=Path, default=Path("runs/return-gap"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.root, args.forks, args.snapshots, args.out, args.verify)
