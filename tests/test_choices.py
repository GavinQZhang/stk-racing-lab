"""Synthetic camera traces. No simulator, trained weights or video codec needed."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import choices, intervene
from src import sprint


def test_rejected_scene_stops_at_first_exhausted_action():
    a, b = "a" * 64, "b" * 64
    attempts = [[b, a], [a], [b] * 8] + [[a] for _ in range(6)]
    record = {"target": a, "failed_action": 2, "attempts": attempts}
    choices.check_failed_match(record)
    for i, invalid in [(0, [a, a]), (2, [b] * 7), (2, [a] + [b] * 7), (4, [b, a])]:
        bad = attempts.copy()
        bad[i] = invalid
        with pytest.raises(AssertionError):
            choices.check_failed_match({**record, "attempts": bad})


def test_drive_records_six_decisions_before_and_after_four_forced_ones(monkeypatch):
    cfg = intervene.settings("test", "a" * 64, seed=42, prefix=7)
    base = SimpleNamespace(
        config=SimpleNamespace(difficulty=2), agent=SimpleNamespace(use_ai=False)
    )

    def reset(env, seed):
        base.frame = 0
        return {"phase": 2, "frame": 0}

    def step(cmd):
        base.frame += 1
        base.choice = cmd["choice"]
        return {"phase": 2, "frame": base.frame}, 0, False, False, {}

    def features(obs, *_):
        return np.array([obs["frame"]])

    # Keep the actor's decision clock, with a policy always requesting action 5.
    env = SimpleNamespace(unwrapped=base, step=step)
    audit = SimpleNamespace(start=4, step=lambda *_: None)
    monkeypatch.setattr(intervene, "reset", reset)
    monkeypatch.setattr(intervene, "Audit", lambda _: audit)
    monkeypatch.setattr(intervene, "features", features)
    monkeypatch.setattr(sprint, "features", features)
    monkeypatch.setattr(sprint, "vote", lambda *_: np.eye(9)[5])
    monkeypatch.setattr(
        sprint.SprintDriver,
        "drive",
        lambda _, obs, choice: {"choice": choice, "rescue": 0},
    )
    monkeypatch.setattr(intervene, "telemetry", lambda b, *_: (b.frame, b.choice))
    monkeypatch.setattr(
        intervene, "rgb", lambda b: np.full((1, 1, 3), b.choice, np.uint8)
    )
    monkeypatch.setattr(intervene, "WIDTH", 1)
    monkeypatch.setattr(intervene, "HEIGHT", 1)
    signatures = set()
    for action in (0, 8):
        pixels = np.empty((144, 1, 1, 3), np.uint8)
        rows, states, digest = intervene.drive(env, cfg, (), action, pixels)
        signatures.add(digest)
        expected = [5] * 54 + [action] * 36 + [5] * 54
        np.testing.assert_array_equal(rows[:, 1], expected)
        np.testing.assert_array_equal(pixels[:, 0, 0, 0], expected)
        np.testing.assert_array_equal(states[:, 0], [63, 72, 81, 90, 99])
    assert len(signatures) == 1


@pytest.fixture
def capture():
    cfg = intervene.settings("test", "a" * 64, seed=42, prefix=6)
    frames = np.arange(1, 145)
    trace = np.zeros((9, 144, len(intervene.COLUMNS)))
    trace[:, :, 0] = frames / 30
    trace[:, :, 1] = frames
    trace[:, :, 2:5] = [4, 108, 1]
    trace[:, :, 11] = 5
    states = np.zeros((9, 5, choices.DIM), dtype=np.float32)
    for i in range(9):
        trace[i, 54:90, 11] = i
        states[i, 1:, 18:20] = [i // 3 - 1, i % 3 - 1]
    # Action eight gains 0.1 m per frame during the hold, then resumes cruise.
    trace[8, :, 1] += np.clip(frames - 54, 0, 36) * 0.1
    trace[8, 54:90, 3] = 118.8
    digest = "b" * 64
    common = intervene.identity(digest, states[0, 0], trace[0, :54])
    attempts = [["c" * 64, common]] + [[common] for _ in range(8)]
    return cfg, {
        "config": np.array(json.dumps(cfg)),
        "columns": np.array(intervene.COLUMNS),
        "digests": np.array([digest] * 9),
        "attempts": np.array(json.dumps(attempts)),
        "states": states,
        "trace": trace,
    }


def test_modal_context_uses_first_attempt_only_and_breaks_ties_by_action():
    histories = [[key * 64] for key in "baabcabab"]
    histories[4].extend(["a" * 64, "a" * 64, "b" * 64])
    assert intervene.target(histories) == "b" * 64
    for invalid in (histories[:-1], histories[:-1] + [[]]):
        with pytest.raises(AssertionError):
            intervene.target(invalid)
    with pytest.raises(ValueError, match="six prior actions"):
        intervene.settings("test", "a" * 64, seed=42, prefix=5)


@pytest.mark.parametrize(
    "field,index,value",
    [
        ("trace", (8, 53, 1), 54.000001),  # Drift hidden by display rounding.
        ("trace", (8, slice(81, 90), 11), 5),  # Released one decision early.
        ("trace", (8, 55, 5), 0.75),  # Steering changed mid-tick.
        ("trace", (8, 91, 11), 8),  # Tactic changed mid-decision.
        ("trace", (8, 90, 0), 3.2),  # Dropped frame after the intervention.
        ("states", (8, 0, 0), 1),
        ("states", (8, 4, 18), 0),
        ("digests", 8, "d" * 64),
    ],
)
def test_reject_misaligned_recording(capture, field, index, value):
    cfg, data = capture
    data[field][index] = value
    with pytest.raises(AssertionError):
        choices.inspect(cfg, data)


def test_reject_reshooting_an_already_matching_context(capture):
    cfg, data = capture
    attempts = json.loads(data["attempts"].item())
    attempts[0].append(attempts[0][-1])
    data["attempts"] = np.array(json.dumps(attempts))
    with pytest.raises(AssertionError):
        choices.inspect(cfg, data)


def test_observed_samples_only_tick_boundaries_and_clips_each_delta():
    trace = np.full((1, 144, len(intervene.COLUMNS)), np.nan)
    ticks = trace[0, 53:90:3]
    ticks[:, 1] = np.cumsum([0, 9, *([3] * 10), -9])
    ticks[:, 2] = 3
    ticks[[0, -1], 2] = 4
    ticks[:, 4] = 1
    ticks[4, 4] = 0
    ticks[:, 12] = np.arange(13) >= 7
    # Each three-tick block has a different event: pass, off-road, rescue, loss.
    np.testing.assert_allclose(
        choices.observed(trace), [[0.568, 0.098, -1.802, -0.892]]
    )


def test_scene_exports_synchronized_motion_returns_and_media(
    capture, tmp_path, monkeypatch
):
    def predict(model, states, actions, levels, held):
        return None, actions[:, None] + np.arange(held)

    cfg, data = capture
    assert (cfg["fps"], cfg["split"], cfg["end"], cfg["frames"]) == (30, 53, 89, 144)
    np.savez(tmp_path / "turn.npz", **data)
    for ext in ("mp4", "jpg"):
        (tmp_path / f"turn.{ext}").write_bytes(ext.encode())
    monkeypatch.setattr(choices, "probabilities", lambda *_: np.eye(9)[5])
    monkeypatch.setattr(choices, "predict", predict)
    scene = choices.scene({"id": "turn"}, cfg, None, None, 0.5, tmp_path, tmp_path)
    assert scene["greedy"] == 5 and scene["attempts"] == [2] + [1] * 8
    for key, ext in (("video", "mp4"), ("poster", "jpg")):
        assert scene[key] == f"media/turn.{ext}"
        assert scene[f"{key}_sha256"] == hashlib.sha256(ext.encode()).hexdigest()
    actions = scene["actions"]
    rows = np.array([a["trace"] for a in actions])
    assert rows.shape == (9, 144, 12)
    assert (rows[:, :54] == rows[0, :54]).all()
    assert (rows[:, 54:90, 11] == np.arange(9)[:, None]).all()
    assert (rows[:, 90:, 11] == 5).all()
    assert rows[8, 89, 1] - rows[8, 53, 1] == pytest.approx(39.6)
    assert rows[8, 89, 3] == 118.8
    assert actions[8]["predicted"] == 8 + 9 / 2 + 10 / 4 + 11 / 8
    assert actions[8]["actual"] == pytest.approx(0.306 * 1.875)
