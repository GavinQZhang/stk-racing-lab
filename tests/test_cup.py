"""Protect the qualification boundary and the independent, shared race panel."""

import csv
import hashlib
import json
from pathlib import Path

import pytest

from scripts import cup
from scripts.analyze import read, write
from src.race import race_seed


def test_predeclared_roster(tmp_path):
    cfg = Path(__file__).resolve().parents[1] / "configs/cup.json"
    (tmp_path / "configs").mkdir()
    local = tmp_path / "configs/cup.json"
    local.write_bytes(cfg.read_bytes())
    agents = tmp_path / "agents"
    agents.mkdir()
    for name in cup.check_agents.PACKAGES:
        (agents / name).touch()
    names = cup.entrants(tmp_path)
    assert len(set(names)) == 12 and "free-line.zip" not in names
    (agents / "free-line.zip").unlink()
    assert cup.entrants(tmp_path) == names
    (agents / "adapt.zip").unlink()
    with pytest.raises(ValueError, match="Missing cup entrants"):
        cup.entrants(tmp_path)
    local.write_text(json.dumps({"entrants": names[::-1]}))
    with pytest.raises(ValueError, match="tie-break order"):
        cup.entrants(tmp_path)


def test_cup_seed_identity():
    split = cup.split_ids(Path(__file__).resolve().parents[1])
    assert {k: len(v) for k, v in split.items()} == {
        "qualify": 256,
        "test": 1000,
        "camera": 48,
    }
    assert len({race_seed(s) for ids in split.values() for s in ids}) == 1304
    stream = json.dumps(split, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(stream).hexdigest() == (
        "c5f02af25d7ef74a0306c83542d0728a1d0f3b0b65acb147f38fa29f4231477f"
    )


def test_play_cup_uses_only_qualified_choice(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.freeze import sha256
    from scripts.play import cup_choice

    out = tmp_path / "results/cup"
    out.mkdir(parents=True)
    agents = tmp_path / "agents"
    agents.mkdir()
    names = ["sectors.zip", "world.zip"]
    seeds = list(range(256))
    rows = [race(n, seed) for n in names for seed in seeds]
    write(out / "qualify.csv", rows)
    for n in names:
        (agents / n).write_bytes(n.encode())
    meta = {
        "order": names,
        "smoke": False,
        "level": 2,
        "split": {"qualify": seeds},
        "drivers": {
            n: {"method": n[:-4], "zip_sha256": sha256(agents / n)} for n in names
        },
    }
    (out / "manifest.json").write_text(json.dumps(meta))
    frozen = {
        "manifest_sha256": sha256(out / "manifest.json"),
        "qualify_sha256": sha256(out / "qualify.csv"),
        **cup.score(rows, names),
    }
    (out / "frozen.json").write_text(json.dumps(frozen))
    monkeypatch.setattr(cup, "entrants", lambda root: names)
    monkeypatch.setattr(
        cup.check_agents,
        "prepare",
        lambda root, path: SimpleNamespace(method=path.stem, study="sectors"),
    )
    assert cup_choice(tmp_path) == ("sectors", None)
    (out / "test.csv").write_bytes(b"deliberately unreadable")
    assert cup_choice(tmp_path) == ("sectors", None)
    frozen["winner"] = "world.zip"
    (out / "frozen.json").write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="selection rule"):
        cup_choice(tmp_path)


def race(name, seed):
    # Held-out results deliberately reverse the qualification order.
    win = int((name == "a.zip" and seed < 2) or (name == "b.zip" and seed >= 2))
    return {
        "method": name,
        "difficulty": 2,
        "seed": seed,
        "engine_seed": race_seed(seed),
        "steps": 400,
        "start": 4,
        "finished": 1,
        "truncated": 0,
        "rank": 2 - win,
        "win": win,
        "finish_s": 38.4,
        "max_progress_m": 880.2,
        "progress_m": 880.2,
        "passes": 0,
        "late_passes": 0,
        "offroad": 0.01,
        "rescues": 0,
        "reward": 14,
        "env_return": 1,
        "events": "[]",
    }


@pytest.fixture
def panel(tmp_path, monkeypatch):
    launched = []
    meta = {
        "drivers": {n: {"zip_sha256": n} for n in ("a.zip", "b.zip")},
        "split": {"qualify": [0, 1], "test": [2, 3, 4]},
    }

    def isolated(worker, jobs, workers):
        for _, name, _, seed in jobs:
            if seed >= 2:
                assert (tmp_path / "frozen.json").is_file()
            launched.append((name, seed))
            yield race(name, seed)

    monkeypatch.setattr(cup, "isolated", isolated)
    monkeypatch.setattr(
        cup, "prepare", lambda root, smoke: (dict.fromkeys(meta["drivers"]), meta)
    )
    return tmp_path, launched


def test_frozen_choice_is_unchanged_by_better_test_results(panel):
    out, launched = panel
    qualified = cup.experiment(None, out, 2, stage="qualify")
    assert qualified["winner"] == "a.zip" and len(launched) == 4
    assert not (out / "test.csv").exists()
    result = cup.experiment(None, out, 2)
    assert len(launched) == 19
    assert {r["winner"] for r in result["paired"]} == {"a.zip"}
    assert result["summary"][1]["wins"] == 3
    assert result["summary"][0]["wins"] == 0
    assert cup.verify(None, out) == result and len(launched) == 19


def test_resume_only_continues_an_exact_prefix(panel):
    out, launched = panel
    cup.experiment(None, out, 2, stage="qualify")
    write(out / "test.csv", [race("a.zip", 2)])
    cup.experiment(None, out, 2)
    assert len(launched) == 18 and ("a.zip", 2) not in launched
    assert len(read(out / "test.csv")) == 15


@pytest.mark.parametrize("stage", ["manifest", "frozen", "tested"])
def test_edited_manifests_are_rejected_before_additional_starts(panel, stage):
    out, launched = panel
    cup.experiment(None, out, 2)
    (out / f"{stage}.json").write_text("{}")
    with pytest.raises(ValueError):
        cup.experiment(None, out, 2)
    assert len(launched) == 19


@pytest.mark.parametrize(
    "damage", ["conflict", "missing", "truncated", "wrong-seed", "orphan", "columns"]
)
def test_corrupted_or_unfrozen_data_never_trigger_test_collection(panel, damage):
    out, launched = panel
    cup.experiment(None, out, 2, stage="qualify")
    path = out / "qualify.csv"
    rows = read(path)
    if damage == "missing":
        write(path, rows[:-1])
    elif damage == "orphan":
        (out / "frozen.json").unlink()
        write(out / "test.csv", [race("a.zip", 2)])
    elif damage == "truncated":
        path.write_bytes(path.read_bytes()[:-1])
    elif damage == "columns":
        path.write_text(path.read_text().replace("offroad", "off", 1))
    else:
        if damage == "conflict":
            rows[0]["finish_s"] = "39.2"
        else:
            rows[0]["seed"] = "4321"
        write(path, rows)
    with pytest.raises((ValueError, csv.Error)):
        cup.experiment(None, out, 2)
    assert len(launched) == 4


def test_aliases_must_reproduce_each_race():
    a = race("a.zip", 0)
    b = dict(a, method="b.zip")
    drivers = {n: {"zip_sha256": "same"} for n in ("a.zip", "b.zip")}
    cup.check_aliases([a, b], drivers)
    with pytest.raises(ValueError, match="identical ZIPs"):
        cup.check_aliases([a, dict(b, finish_s=38.5)], drivers)
