"""Check the final-buffer extraction and the snapshot-free public audit."""

import json
from pathlib import Path

import pytest
import torch

from scripts import known_actions as ka


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        ka.write(f, rows)


@pytest.fixture
def trial(tmp_path):
    cfg = {
        "epochs": 2,
        "seeds": [17],
        "races_per_epoch": 2,
        "model": {"fit_horizon": 3, "horizon": 4, "windows": 100},
    }
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/imagination.json").write_text(json.dumps(cfg))
    run = tmp_path / "world-17"
    run.mkdir()
    spec = {"config": cfg, "seed": 17, "arm": "world"}
    (run / "settings.json").write_text(json.dumps(spec))
    commands = torch.tensor([(i // 3 - 1, i % 3 - 1) for i in range(9)]).float()
    races, windows = [], []
    # Three windows in the first race and one in the second. The final
    # transition is a boundary, so it never enters a prediction target.
    for d, actions in enumerate(([5, 0, 8, 2, 4, 3, 1], [1, 7, 3, 0, 4]), 1):
        races.append(
            {"epoch": 2, "seed": d, "difficulty": d, "decisions": len(actions)}
        )
        frames = torch.zeros(len(actions) + 1, 92)
        frames[:, 18:20] = commands[[5, *actions]]
        frames[:, 0] = torch.arange(len(frames)) / 8
        for t in range(len(actions) - 4):
            windows.append(
                (
                    frames[t],
                    torch.tensor(actions[t : t + 4]),
                    torch.zeros(4),
                    frames[t + 1 : t + 5],
                    torch.tensor(d),
                )
            )
    x, a, r, targets, levels = [torch.stack(t) for t in zip(*windows, strict=True)]
    diag = {}
    for step in (1, 3):
        error = (x[:, :48] - targets[:, step - 1, :48]).abs()
        diag[f"hold_mae_{step}"] = error.mean().item()
        diag[f"state_mae_{step}"] = 0.01
    values = {k: round(v, 8) for k, v in diag.items()}
    log = dict(epoch=2, decisions=112, phase="world", **values)
    # An older window in front of the new batch must be ignored.
    buffer = tuple(torch.cat((v[-1:], v)) for v in (x, a, r, targets, levels))
    snapshot = {
        "epoch": 2,
        "decisions": 112,
        "learner": {"buffer": buffer, "diag": diag, "model": {"commands": commands}},
    }
    torch.save(snapshot, run / "optimizer.pt")
    for name, rows in (("train.csv", races), ("updates.csv", [log])):
        save_csv(run / name, rows)
        save_csv(tmp_path / name, [dict(run=run.name, **r) for r in rows])
    return tmp_path


def test_extract_and_verify_without_snapshots(trial, monkeypatch):
    rows = ka.extract(ka.config(trial), trial, 17)
    assert [[int(r[k]) for k in ka.BINS] for r in rows] == [
        [1, 0, 1, 1, 1],
        [0, 2, 2, 0, 0],
    ]
    for record, expected in zip(rows, (9, 6), strict=True):
        assert record["windows"] == "4"
        assert int(record["abs_error_sum"]) == expected
        assert float(record["action_mae_48"]) == pytest.approx(expected / 192, abs=1e-8)
        assert float(record["model_mae_46"]) == pytest.approx(0.01 * 48 / 46, abs=1e-8)
        # Only channel 0 moves among the 46 channels. Its change is step / 8.
        assert float(record["hold_mae_46"]) == pytest.approx(
            int(record["step"]) / (8 * 46), abs=2e-8
        )
    save_csv(trial / ka.NAME, rows)
    monkeypatch.setattr(torch, "load", lambda *_a, **_k: pytest.fail("Read a .pt"))
    assert ka.verify(trial, trial) == rows
    for field in ("d1", "windows", "abs_error_sum", "hold_mae_46", "model_mae_48"):
        save_csv(trial / ka.NAME, [{**rows[0], field: "10"}, rows[1]])
        with pytest.raises(ValueError):
            ka.verify(trial, trial)
    save_csv(trial / ka.NAME, rows[:1] * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        ka.verify(trial, trial)


@pytest.mark.parametrize("problem", ["stale", "actions", "boundary", "hold"])
def test_reject_mismatched_cache(trial: Path, problem):
    path = trial / "world-17/optimizer.pt"
    data = torch.load(path, weights_only=True)
    x, actions, _, _, levels = data["learner"]["buffer"]
    if problem == "stale":
        data["epoch"] -= 1
    elif problem == "actions":
        actions[-1, 0] = 8
    elif problem == "boundary":
        levels[-1] = 1
    else:
        x[-1, 0] += 1
    torch.save(data, path)
    with pytest.raises(ValueError):
        ka.extract(ka.config(trial), trial, 17)
