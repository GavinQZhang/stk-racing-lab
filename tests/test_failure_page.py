"""Small, deterministic fixtures for the matched-race explainer. No simulator."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import failure_page as page
from scripts.analyze import read, write
from src.race import race_seed


def race(level, seed, rank):
    return {
        "difficulty": level,
        "seed": seed,
        "engine_seed": race_seed(seed),
        "rank": rank,
        "finish_s": 33 + rank if rank < 5 else "",
        "finished": int(rank < 5),
        "win": int(rank == 1),
        "passes": 1,
    }


def test_pairing_uses_seed_and_level_and_keeps_timeouts():
    keys = [(1, 6), (2, 6)]
    rows = [race(2, 6, 5), race(1, 6, 2)]
    assert page.ordered(keys, rows) == [[2, 35.0, 1], [5, None, 1]]
    for bad in (rows[1:], [*rows, rows[0]], [rows[0], race(1, 7, 2)]):
        with pytest.raises(ValueError, match="once per group"):
            page.ordered(keys, bad)


@pytest.mark.parametrize("update", [{"engine_seed": -1}, {"win": 1}, {"finished": 0}])
def test_rejects_wrong_identity_or_result(update):
    with pytest.raises(ValueError):
        page.ordered([(1, 3)], [dict(race(1, 3, 2), **update)])


@pytest.fixture
def panel(tmp_path, monkeypatch):
    keys = [(d, s) for d in (1, 2) for s in (9, 7)]
    screen = {
        (e, d, s): race(d, s, 1 if e == 2 else 2) for e in page.EPOCHS for d, s in keys
    }
    monkeypatch.setattr(page, "inputs", lambda *_: (None, keys, screen, None))
    results = tmp_path / "results"
    for folder in (
        "efficiency",
        "world-failure",
        "pace-swap",
        "pace-factors",
        "fixed-errors",
    ):
        (results / folder).mkdir(parents=True)
    write(
        results / "pace-swap/hybrids.csv",
        [
            dict(race(d, s, d if name == "line8-pace2" else 3), method=name)
            for name in ("line8-pace2", "line2-pace8")
            for d, s in reversed(keys)
        ],
    )
    write(
        results / "pace-factors/races.csv",
        [
            dict(race(d, s, 1 if m & 2 else 2), mask=m)
            for m in reversed(range(8))
            for d, s in reversed(keys)
        ],
    )
    write(
        results / "efficiency/updates.csv",
        [
            {"epoch": k, "run": run, "state_mae_3": k / 100 if run == "world-37" else 8}
            for run in ("world-37", "world-73")
            for k in range(1, 34)
        ],
    )
    write(
        results / "fixed-errors/errors.csv",
        [
            {
                "mode": mode,
                "panel_epoch": e,
                "step": step,
                "metric": metric,
                "model_epoch": k,
                "mae": k / 100 if i == 0 else 0.75,
            }
            for k in reversed(page.EPOCHS)
            for i, (mode, e, step, metric) in enumerate(
                [
                    ("greedy", 2, 3, "local46"),
                    ("greedy", 8, 3, "local46"),
                    ("greedy", 2, 4, "local46"),
                    ("sampled", 2, 3, "local46"),
                    ("greedy", 2, 3, "forward_mps"),
                ]
            )
        ],
    )
    write(
        results / "world-failure/summary.csv",
        [
            {
                "mode": mode,
                "epoch": e,
                "difficulty": "both",
                "wins": 1 if mode == "sampled" else (4 if e == 2 else 0),
                "finish_s": 34.75 if mode == "sampled" else (34 if e == 2 else 35),
                "lift": 0.3,
                "gas": 0.9,
            }
            for mode in ("greedy", "sampled")
            for e in page.EPOCHS
        ],
    )
    write(
        results / "world-failure/counterfactual.csv",
        [
            {
                "epoch": e,
                "segment": "all",
                "decisions": 20,
                "p_lift": e / 10,
                "lift": e / 20,
                "gas_removed": e,
                "gas_added": 0,
            }
            for e in (8, 2)
        ],
    )
    return tmp_path


def test_diagnostic_uses_incoming_batch_and_separates_action_modes(panel):
    data = page.data(panel)
    assert data["episodes"] == [[d, s, race_seed(s)] for d in (1, 2) for s in (9, 7)]
    assert data["swaps"]["82"] == [[1, 34.0, 1]] * 2 + [[2, 35.0, 1]] * 2
    assert data["swaps"]["28"] == [[3, 36.0, 1]] * 4
    assert data["masks"][0] == data["swaps"]["88"]
    assert [v[0][0] for v in data["masks"]] == [2, 2, 1, 1, 2, 2, 1, 1]
    assert [v[3] for v in data["trend"]] == [0.03, 0.05, 0.09, 0.17, 0.33]
    assert [v[6] for v in data["trend"]] == [0.02, 0.04, 0.08, 0.16, 0.32]
    assert data["sampled"] == [[2, 1, 34.75], [8, 1, 34.75]]
    assert data["common"] == {
        "n": 20,
        "gasRemoved": 8,
        "gasAdded": 0,
        "pLift2": 0.2,
        "pLift8": 0.8,
        "greedyLift2": 0.1,
        "greedyLift8": 0.4,
    }


@pytest.mark.parametrize(
    "filename,field,message",
    [
        ("pace-factors/races.csv", "passes", "Intervention control"),
        ("world-failure/summary.csv", "wins", "Greedy trace"),
    ],
)
def test_changed_control_is_rejected(panel, filename, field, message):
    path = panel / "results" / filename
    rows = read(path)
    row = next(r for r in rows if r.get("mask", "0") == "0")
    row[field] = "0"
    write(path, rows)
    with pytest.raises(ValueError, match=message):
        page.data(panel)


def test_html_includes_standalone_bilingual_experiment(panel):
    template = Path("docs/failure.template.html")
    (panel / "docs").mkdir()
    shutil.copyfile(template, panel / template)
    dest = panel / "failure.html"
    page.build(panel, dest)
    body = dest.read_text()
    assert "__FAILURE_DATA__" not in body
    assert json.dumps(page.data(panel), separators=(",", ":")) in body
    assert "fetch(" not in body and "<script src=" not in body
    ids = re.findall(r' id="([^"]+)"', body)
    assert len(set(ids)) == len(ids)
    assert set(
        re.findall(r'aria-(?:labelledby|describedby|controls)="(.*?)"', body)
    ) <= set(ids)
    labels = re.findall(r' data-t="([^"]+)"', body)
    assert labels and all(len(t.split("|")) == 2 and all(t.split("|")) for t in labels)
    if shutil.which("node"):
        js = body.split("<script>")[1].split("</script>")[0]
        subprocess.run(["node", "--check"], input=js, text=True, check=True)
