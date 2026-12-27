"""Offline checks for the rematch selector and comparison, without STK assets."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import rematch


@pytest.mark.parametrize(
    "study,key,level,seed",
    [
        ("sprint", "overall", 1, 31067),
        ("efficiency", "warm", 1, 41053),
        ("transfer", "2", 2, 55039),
    ],
)
def test_frozen_pair_uses_panel_order_and_checks_bundle(
    monkeypatch, study, key, level, seed
):
    frozen = {
        "split": {"test": [seed, seed + 1]},
        "winners": {key: "pilot"},
        "members": {"pilot": ["a", "b"]},
        "actors_sha256": "pinned",
    }
    rows = [
        {"method": m, "difficulty": str(level), "seed": str(s)}
        for s in (seed + 1, seed)
        for m in ("sprint-rule", "pilot")
    ]
    monkeypatch.setattr(rematch, "load", lambda _: frozen)
    monkeypatch.setattr(rematch, "read", lambda _: rows)
    monkeypatch.setattr(rematch, "sha256", lambda _: "pinned")
    root = Path(".")
    (pilot, _), (control, _) = rematch.plan(root, study)
    bundle = root / "results" / study / "actors.npz"
    assert pilot == (root, "pilot", (bundle, ["a", "b"]), level, seed, "lighthouse")
    assert control == (root, "sprint-rule", None, level, seed, "lighthouse")
    assert rematch.plan(root, study, [key], [seed + 1])[0][0][4] == seed + 1
    with pytest.raises(ValueError, match="Unknown"):
        rematch.plan(root, study, seeds=[seed - 1])
    rows.append(rows[-1])
    with pytest.raises(ValueError, match="Duplicate"):
        rematch.plan(root, study)
    frozen["actors_sha256"] = "changed"
    with pytest.raises(ValueError, match="manifest"):
        rematch.plan(root, study)


def test_main_panel_tracks_and_invalid_combinations():
    root = Path(".")
    tracks = ("lighthouse", "hacienda", "snowtuxpeak")
    pairs = rematch.plan(root, "main", ["deployed", "rule"], tracks=tracks)
    assert [(job[-1], row["method"]) for job, row in pairs] == [
        (t, m) for t in tracks for m in ("full-73", "rule")
    ]
    assert all(row["engine_seed"] == "16076" for _, row in pairs)
    with pytest.raises(ValueError, match="hacienda"):
        rematch.plan(root, "main", ["ai"], tracks=tracks)
    with pytest.raises(ValueError, match="Lighthouse"):
        rematch.plan(root, "transfer", tracks=tracks)


def test_events_and_dnf_compare_at_archive_precision():
    live = {
        "method": "rule",
        "track": "lighthouse",
        "finish_s": None,
        "events": [{"rival": 1}],
    }
    row = dict(live, events='[{"rival":1}]', finish_s="")
    assert rematch.differences(row, live) == {}
    changed = dict(live, track="hacienda", events=[{"rival": 2}])
    assert set(rematch.differences(row, changed)) == {"track", "events"}


def test_worker_reports_the_engine_configuration(monkeypatch):
    closed = []
    base = SimpleNamespace(
        current_track="hacienda", config=SimpleNamespace(difficulty=2)
    )
    world = SimpleNamespace(unwrapped=base, close=lambda: closed.append(True))
    monkeypatch.setattr(rematch, "make_race", lambda *a, **kw: world)
    monkeypatch.setattr(rematch, "evaluate", lambda *_: ({"engine_seed": 42}, []))
    result = rematch.race((Path("."), "ai", None, 1, 9000, "lighthouse"))
    assert (result["track"], result["difficulty"], result["engine_seed"]) == (
        "hacienda",
        2,
        42,
    )
    assert closed == [True]


def test_command_reports_small_differences_and_finishes_pair(monkeypatch, capsys):
    def isolated(worker, jobs, workers):
        assert worker is rematch.race and workers == 1
        assert len(jobs) == 2
        for job, row in rematch.plan(Path("."), "main"):
            assert job in jobs
            if row["method"] == "full-73":
                row["finish_s"] = "42.7481"
            yield {
                k: v if k in ("track", "method") else json.loads(v)
                for k, v in row.items()
                if k not in ("split", "karts")
            }

    monkeypatch.setattr(rematch, "isolated", isolated)
    assert rematch.main([]) == 1
    output = capsys.readouterr().out
    assert "DIFF full-73" in output and "MATCH rule" in output
    assert "finish_s: archive=42.748 run=42.7481" in output
    with pytest.raises(SystemExit) as error:
        rematch.main(["--seed", "8000"])
    assert error.value.code == 2


@pytest.fixture
def sectors(monkeypatch):
    frozen = {
        "split": {"test": [61500, 61501]},
        "winners": {
            "context": "context-vote",
            "static": "static-17",
            "overall": "static-17",
        },
        "members": {
            "context-vote": ["c1", "c2"],
            "context-17": ["c1"],
            "static-17": ["s1"],
        },
        "sprint_sha256": "pinned",
        "specialist": {"name": "sac-vote", "members": ["special"]},
    }
    rows = [
        {
            "method": name,
            "difficulty": "2",
            "seed": str(seed),
            "engine_seed": "42",
            "truncated": "0",
            "finish_s": "40",
            "rank": "1",
            "passes": "1",
            "events": '[{"rival": 1}]',
            "options": "00120120" if name.startswith("context") else "00000000",
        }
        for seed in (61501, 61500)
        for name in (*frozen["members"], *rematch.sector_eval.BASELINES)
    ]

    def select(root, method):
        name = frozen["winners"].get(method, method)
        return (
            name,
            name.split("-")[0],
            tuple(frozen["members"].get(name, [])),
            "profiles",
        )

    monkeypatch.setattr(rematch, "load", lambda _: frozen)
    monkeypatch.setattr(rematch, "read", lambda _: rows)
    monkeypatch.setattr(rematch, "sha256", lambda _: "pinned")
    monkeypatch.setattr(rematch.sector_agent, "selected", select)
    monkeypatch.setattr(
        rematch.sprint_agent,
        "selected",
        lambda folder, level: ("sac-vote", ["special"], ("params",)),
    )
    return frozen


def test_sector_methods_and_frozen_specialist(sectors):
    root = Path(".")
    names = [
        "static",
        "overall",
        "context-17",
        "arc",
        "ai",
        "sprint-rule",
        "specialist",
    ]
    jobs = [job for job, _ in rematch.plan(root, "sectors", names, [61501])]
    assert [j[1] for j in jobs] == ["static-17", *names[2:]]
    assert [j[2].mode for j in jobs] == ["static", "context", *names[3:]]
    assert jobs[-1][2].members == ("params",)
    assert all(job[3:] == (2, 61501, "lighthouse") for job in jobs)
    with pytest.raises(ValueError, match="Unknown sector"):
        rematch.plan(root, "sectors", ["deployed"])
    sectors["sprint_sha256"] = "changed"
    with pytest.raises(ValueError, match="specialist"):
        rematch.plan(root, "sectors", ["specialist"])
    sectors["sprint_sha256"] = "pinned"
    sectors["specialist"]["members"] = ["different"]
    with pytest.raises(ValueError, match="specialist"):
        rematch.plan(root, "sectors", ["specialist"])
    for invalid in ({"difficulty": 1}, {"tracks": ["hacienda"]}):
        with pytest.raises(ValueError, match="Lighthouse"):
            rematch.plan(root, "sectors", **invalid)


def test_sector_cli_checks_full_option_string_and_events(sectors, monkeypatch, capsys):
    class Actor:
        def __init__(self, profiles, members, mode, rng):
            assert profiles == "profiles" and rng is None
            assert members == (("c1", "c2") if mode == "context" else ())
            digits = "00120120" if mode == "context" else "00000000"
            self.decisions = [(None, int(d), None) for d in digits]

    def evaluate(env, seed, actor):
        assert seed == 61500
        return {
            "seed": seed,
            "engine_seed": 42,
            "finish_s": 40,
            "rank": 1,
            "passes": 1,
            "truncated": 0,
        }, [{"rival": 1}]

    base = SimpleNamespace(
        config=SimpleNamespace(difficulty=2), current_track="lighthouse"
    )
    env = SimpleNamespace(unwrapped=base, close=lambda: None)
    monkeypatch.setattr(rematch, "isolated", lambda f, jobs, n: map(f, jobs))
    monkeypatch.setattr(rematch.sector_rollout, "SectorActor", Actor)
    monkeypatch.setattr(rematch.sector_rollout, "make_race", lambda d, ai: env)
    monkeypatch.setattr(rematch.sector_rollout, "evaluate", evaluate)
    assert rematch.main(["--study", "sectors"]) == 0
    output = capsys.readouterr().out
    assert "MATCH context-vote" in output and "MATCH safe" in output
    assert "options='00120120'" in output
    job, row = rematch.plan(Path("."), "sectors")[0]
    live = rematch.race(job)
    row.update(options="0120120", events='[{"rival":2}]')
    assert set(rematch.differences(row, live)) == {"options", "events"}
    assert (
        rematch.differences(
            dict(row, options="", events="[]"), dict(live, options="", events=[])
        )
        == {}
    )
