import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import play
from scripts.analyze import read
from scripts.preview import bounds, published
from scripts.replay import frames, load


@pytest.mark.parametrize("method", ["ai", "rule", "sprint-rule"])
def test_live_driver_and_race_controller_agree(monkeypatch, capsys, method):
    closed = []

    def make(difficulty, *, ai, render, substeps):
        assert (difficulty, ai, render, substeps) == (2, method == "ai", "none", 1)
        return SimpleNamespace(use_ai=ai, close=lambda: closed.append(True))

    def evaluate(env, seed, actor, capture, subs):
        assert env.use_ai == (actor is None)
        assert seed == 9000 and subs == 1
        return {"seed": seed}, []

    monkeypatch.setattr(play, "make_race", make)
    monkeypatch.setattr(play, "evaluate", evaluate)
    monkeypatch.setattr(
        "sys.argv", ["play", "--method", method, "--seed", "9000", "--difficulty", "2"]
    )
    play.main()
    assert closed == [True]
    assert json.loads(capsys.readouterr().out)["method"] == method


def test_single_byte_range_and_static_asset_allowlist(tmp_path):
    assert bounds(None, 123) == (0, 122)
    assert bounds("bytes=100-999", 123) == (100, 122)
    assert bounds("bytes=100-", 123) == (100, 122)
    assert bounds("bytes=-6", 123) == (117, 122)
    assert bounds("bytes=4-4", 123) == (4, 4)
    for wrong in ("bytes=123-", "bytes=5-4", "bytes=-", "bytes=-0", "bytes=1-2,4-6"):
        with pytest.raises(ValueError):
            bounds(wrong, 123)
    for f in (
        "runs/local.csv",
        "media/a.mp4",
        "media/a.py",
        "agents/actor.zip",
        "results/sprint/updates.csv",
    ):
        target = tmp_path / f
        target.parent.mkdir(exist_ok=True, parents=True)
        target.touch()
    assert set(published(tmp_path)) == {
        "/",
        "/media/a.mp4",
        "/agents/actor.zip",
        "/results/sprint/updates.csv",
    }


def test_decisions_align_with_published_trace():
    meta = load(Path("media/full-race.json"))
    rows = frames(read(Path("media/full-race.csv")), meta)
    assert rows[1122][:3] == [35.4417, 1, 3]
    assert rows[1122][4:6] == ["left", "cruise"]
    stride = round(0.3 * meta["fps"])
    first = next(i for i, r in enumerate(rows) if r[6])
    for i in range(first, len(rows), stride):
        scores = rows[i][10][0]
        assert all(r[10][0] == scores for r in rows[i : i + stride])
    assert not any(r[6] for r in rows[:first])
    assert len(rows) == meta["steps"] == 1174


def test_categorical_rows_require_normalized_probabilities():
    raw = read(Path("media/full-race.csv"))[1122]
    row = dict(raw, frame=0, **{f"p{i}": float(i == 1) for i in range(9)})
    info = {"steps": 1, "action_scores": "probabilities"}
    data = frames([row], info)
    assert data[0][10][1] == 1
    with pytest.raises(AssertionError):
        frames([dict(row, p1=0.2)], info)
    with pytest.raises(AssertionError):
        frames([dict(row, p1=0, p8=1)], info)


def test_camera_note_cannot_mix_a_preview_with_the_recording(tmp_path):
    from scripts.replay import take_note

    root = tmp_path / "results/efficiency"
    root.mkdir(parents=True)
    (tmp_path / "media").mkdir()
    (tmp_path / "media/finish.mp4").touch()
    take = {"seed": 41181, "steps": 1187, "rank": 1, "passes": 3, "finish_s": 37.5469}
    ledger = {
        "kind": "world",
        "method": "world-37-064",
        "attempts": [{}] * 5,
        "scout": {"count": 36},
        "selected": {
            **take,
            "attempt": 5,
            "last_lead": {
                "retake": True,
                "race_s": 37.2417,
                "to_finish_s": 0.3052,
            },
        },
    }
    (root / "takes.json").write_text(json.dumps(ledger))
    meta = {**take, "method": ledger["method"]}
    note = take_note(tmp_path, "world", meta)
    for field in ("Take 5 of 5", "37.24 s", "0.31 秒", "finish.mp4", "takes.json"):
        assert field in note
    with pytest.raises(AssertionError):
        take_note(tmp_path, "world", dict(meta, steps=1138, finish_s=35.9031))
