"""Paired estimates for a qualification winner on unseen level-2 races.

Each seed contributes once, including DNFs (rank 5, 150 seconds). Differences
are winner minus reference in the original units. Only the win contrast with
the safe controller is primary. Intervals condition on the frozen drivers.
"""

from statistics import NormalDist

import numpy as np

from src.race import race_seed

METRICS = ("win", "rank", "finish_s", "passes", "offroad")
RESAMPLES = 10_000
BOOTSTRAP_SEED = 70126


def _panel(rows, methods):
    n, remainder = divmod(len(rows), len(methods))
    if not n or remainder:
        raise ValueError("Incomplete race panel")
    seeds = [int(r["seed"]) for r in rows[:n]]
    engines = list(map(race_seed, seeds))
    if len(set(engines)) != n:
        raise ValueError("Repeated seed or engine identity")
    values = np.empty((len(methods), n, len(METRICS) + 1))
    for i, row in enumerate(rows):
        m, s = divmod(i, n)
        if (
            row["method"] != methods[m]
            or int(row["seed"]) != seeds[s]
            or int(row["engine_seed"]) != engines[s]
            or int(row["difficulty"]) != 2
            or int(row["start"]) != 4
        ):
            raise ValueError(f"Unpaired level-2 race at row {i + 1}")
        finish, rank, win = (int(row[k]) for k in ("finished", "rank", "win"))
        passes, rescues = int(row["passes"]), int(row["rescues"])
        offroad = float(row["offroad"])
        seconds = float(row["finish_s"]) if finish else 150.0
        if (
            finish not in (0, 1)
            or int(row["truncated"]) != 1 - finish
            or not (1 <= rank <= 4 if finish else rank == 5)
            or win != int(rank == 1)
            or (not finish and row["finish_s"] not in ("", None))
            or not 0 < seconds <= 150
            or not 0 <= passes <= 3
            or rescues < 0
            or not 0 <= offroad <= 1
        ):
            raise ValueError(f"Invalid race outcome at row {i + 1}")
        values[m, s] = win, rank, seconds, passes, offroad, rescues > 0
    return values


def _round(x):
    return round(float(x), 7) or 0.0


def _summary(method, values):
    n = len(values)
    win, rank, seconds, passes, offroad, rescued = values.T
    p = win.mean()
    z = NormalDist().inv_cdf(0.975)
    # Wilson score limits for a single driver's win probability.
    centre = p + z**2 / (2 * n)
    width = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return {
        "method": method,
        "n": n,
        "finishes": int((rank <= 4).sum()),
        "wins": int(win.sum()),
        "win_rate": _round(p),
        "win_low_95": _round((centre - width) / (1 + z**2 / n)),
        "win_high_95": _round((centre + width) / (1 + z**2 / n)),
        "mean_rank": _round(rank.mean()),
        "mean_s": _round(seconds.mean()),
        "mean_passes": _round(passes.mean()),
        "any_pass_rate": _round((passes > 0).mean()),
        "three_pass_rate": _round((passes == 3).mean()),
        "rescue_rate": _round(rescued.mean()),
        "offroad": _round(offroad.mean()),
    }


def _limits(delta):
    """Use the same seed draws for every comparison, in memory-bounded blocks."""
    n, columns = delta.shape
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    # Audit.result records at most six decimals. Sum in millionths so BLAS
    # reduction order cannot break ties near the seventh decimal place.
    units = np.rint(1_000_000 * delta)
    means = np.empty((RESAMPLES, columns))
    for start in range(0, RESAMPLES, 250):
        block = means[start : start + 250]
        sample = rng.integers(n, size=(len(block), n))
        sample += n * np.arange(len(block))[:, None]
        counts = np.bincount(sample.ravel(), minlength=sample.size).reshape(
            sample.shape
        )
        block[:] = counts @ units / (n * 1_000_000)
    return np.quantile(means, [0.025, 0.975], axis=0).T


def tables(rows, winner, methods):
    """Validate method-major rows and return serializable summary and paired tables."""
    methods = list(methods)
    if (
        len(set(methods)) != len(methods)
        or winner not in methods
        or not winner.endswith(".zip")
        or "safe" not in methods
    ):
        raise ValueError("Expected unique methods, a qualified ZIP and safe control")
    panel = _panel(rows, methods)
    summary = [_summary(m, x) for m, x in zip(methods, panel, strict=True)]
    target = panel[methods.index(winner)]
    paired, effects = [], []
    for name, reference in zip(methods, panel, strict=True):
        if name == winner:
            continue
        cells = (2 * target[:, 0] + reference[:, 0]).astype(int)
        neither, minus, plus, both = np.bincount(cells, minlength=4).tolist()
        for j, metric in enumerate(METRICS):
            diff = target[:, j] - reference[:, j]
            primary = metric == "win" and name == "safe"
            paired.append(
                {
                    "winner": winner,
                    "reference": name,
                    "metric": metric,
                    "role": "primary" if primary else "descriptive",
                    "seed_pairs": len(diff),
                    "difference": _round(diff.mean()),
                    "low_95": "",
                    "high_95": "",
                    "both_win": both if metric == "win" else "",
                    "winner_only": plus if metric == "win" else "",
                    "reference_only": minus if metric == "win" else "",
                    "neither_win": neither if metric == "win" else "",
                }
            )
            effects.append(diff)
    for row, (lo, hi) in zip(paired, _limits(np.column_stack(effects)), strict=True):
        row.update(low_95=_round(lo), high_95=_round(hi))
    return {"summary": summary, "paired": paired}
