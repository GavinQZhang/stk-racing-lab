"""No engine required. The fake simulator ignores acceleration and nitro."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import branches
from scripts import held_controls as hc
from scripts.analyze import write
from tests.test_world_forks import Race, actor


@pytest.fixture
def panel(monkeypatch):
    class Track(Race):
        def obs(self):
            obs = super().obs()
            if self.config.difficulty == 2:
                obs.update(velocity=[0, 0, 26], energy=[3])
            return obs

    monkeypatch.setattr(branches, "make_race", Track)
    params = actor()
    work = []
    for d in (1, 2):
        for a in (3, 4):
            info, (x, y) = branches.branch((params, d, 43, 1, a, 4))
            work.append(({k: str(v) for k, v in info.items()}, x, y))
    return params, work


def test_capture_starts_after_prefix_and_reports_observations_separately(panel):
    params, work = panel
    data = np.stack([hc.replay((params, w)) for w in work]).reshape(2, 2, 12, 7)
    assert data.dtype == np.float32
    np.testing.assert_array_equal(data[0, 0], data[0, 1])
    np.testing.assert_array_equal(data[1, 0], np.zeros((12, 7)))
    np.testing.assert_array_equal(data[1, 1], np.tile([0, 1, 0, 1, 0, 0, 0], (12, 1)))
    scores = np.array([[1.1, 1], [1.1, 2], [1.1, 4], [1.1, 2]])
    a, b = hc.contexts(work, scores, data)
    assert a["same_obs90"] == b["same_obs90"] == a["same_controls"] == 1
    assert a["same_rewards"] == b["same_rewards"] == 1
    assert a["different_ticks"] == b["same_controls"] == 0
    assert b["different_fields"] == "acceleration nitro" and b["different_ticks"] == 12
    assert a["lift_minus_cruise_model_4"] == -1 and b["lift_minus_cruise_model_4"] == 2
    assert a["lift_minus_cruise_engine_4"] == 0
    work[0][1][-1, 91] += 0.002
    assert hc.contexts(work, scores, data)[0]["same_obs90"] == 0


@pytest.mark.parametrize("field", ["digest", "state", "reward"])
def test_replay_requires_exact_original_trace(panel, field):
    params, work = panel
    ref, x, r = work[0]
    if field == "digest":
        ref["digest"] = "0" * 64
    elif field == "state":
        x[2, 9] = np.nextafter(x[2, 9], np.float32(100))
    else:
        r[3] += 0.01
    with pytest.raises(ValueError, match=r"\(1, 43, 1, 3\)"):
        hc.replay((params, work[0]))


@pytest.mark.parametrize("bad", ["order", "length", "steer", "flag", "nan", "dtype"])
def test_controls_reject_bad_data(panel, bad):
    _, work = panel
    data = np.zeros((2, 2, 12, 7), np.float32)
    if bad == "order":
        work.reverse()
    elif bad == "length":
        data = data[:, :, :-1]
    elif bad == "steer":
        data[0, 1, 0, 0] = 1.1
    elif bad == "flag":
        data[0, 1, 0, 3] = 0.5
    elif bad == "nan":
        data[1, 0, 3, 0] = np.nan
    else:
        data = data.astype(np.float64)
    with pytest.raises(ValueError):
        hc.contexts(work, np.zeros((4, 2)), data)


def test_offline_verify_recomputes_rows_even_after_resealing(
    monkeypatch, panel, tmp_path
):
    net, work = panel
    spec = {"gamma": 0.993, "actor": "test", "sources_sha256": {}}
    monkeypatch.setattr(hc.held_finish, "inputs", lambda root, smoke: (spec, net, work))
    src = tmp_path / "results/branches"
    src.mkdir(parents=True)
    write(
        src / "forecasts.csv",
        [
            {
                **ref,
                "engine_4": round(float(r @ (0.993 ** np.arange(4))), 7),
                "model_4": a,
            }
            for a, (ref, x, r) in enumerate(work)
        ],
    )
    monkeypatch.setattr(hc, "isolated", lambda fn, jobs, workers: map(fn, jobs))
    out = tmp_path / "audit"
    rows = hc.collect(tmp_path, out, 2)
    monkeypatch.setattr(hc, "isolated", lambda *_: pytest.fail("relaunched simulation"))
    assert hc.collect(tmp_path, out, 2) == hc.verify(tmp_path, out) == rows
    with pytest.raises(ValueError):
        hc.verify(tmp_path, out, smoke=True)
    rows[0]["same_controls"] = 0
    write(out / "contexts.csv", rows)
    with pytest.raises(ValueError, match="changed"):
        hc.verify(tmp_path, out)
    (out / "tested.json").write_text(
        json.dumps(hc.seal(out, hc.inputs(tmp_path, False)[0]))
    )
    with pytest.raises(ValueError, match="comparisons"):
        hc.verify(tmp_path, out)


def test_released_observation_and_reward_panel():
    _, _, work, scores = hc.inputs(Path(__file__).resolve().parents[1], False)
    assert len(work) == 384
    assert scores.shape == (384, 2)
    rows = hc.contexts(work, scores, np.zeros((192, 2, 12, 7), np.float32))
    same = [r for r in rows if r["same_obs90"] and r["same_rewards"]]
    assert len(same) == 27 and sum(int(r["difficulty"]) == 1 for r in same) == 20
    assert sum(r["lift_minus_cruise_model_4"] < 0 for r in same) == 26
