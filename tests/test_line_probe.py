"""Independent controls for the fixed, one-initialization whole-line probe."""

from pathlib import Path

import numpy as np
import pytest

from scripts import cup, line_probe
from scripts.audit_release import release_studies
from src.free_line import DIM, ablate
from src.race import race_seed


def test_play_whole_line_rejects_changed_offsets(tmp_path):
    import json

    from scripts.freeze import sha256
    from scripts.play import probe_line

    root = Path(__file__).resolve().parents[1]
    solo = root / "results/solo.npz"
    archive = tmp_path / "lines.npz"
    wanted = np.arange(DIM, dtype=np.float64) / DIM
    np.savez(archive, **{"race-17-128": wanted})
    frozen = {
        "policy": "race-17-128",
        "training": {"lines.npz": sha256(archive)},
        "solo_sha256": sha256(solo),
    }
    (tmp_path / "frozen.json").write_text(json.dumps(frozen))
    name, line, profiles = probe_line(root, tmp_path)
    assert name == "race-17-128" and profiles.shape == (2, 100)
    np.testing.assert_array_equal(line, wanted)
    archive.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        probe_line(root, tmp_path)


def test_registered_panel():
    root = Path(__file__).resolve().parents[1]
    cfg, spec, seeds = line_probe.protocol(root)
    assert cfg["seeds"] == [17] and cfg["arms"] == ["race"]
    assert spec["checkpoint"] == 128 and len(seeds) == 512
    held = set(map(race_seed, seeds))
    assert len(held) == 512
    for panel in cup.split_ids(root).values():
        assert held.isdisjoint(map(race_seed, panel))


def test_paired_analysis(tmp_path):
    (tmp_path / "results/line-probe").mkdir(parents=True)
    assert "line-probe" in release_studies(tmp_path)
    _, spec, _ = line_probe.protocol(Path(__file__).resolve().parents[1])
    final = np.ones(DIM)
    lines = {"trained": final, "safe": final * 0, "reset_300": ablate(final)}
    seeds = [100, 101, 102]
    rows = []
    for i, name in enumerate(lines):
        for j, seed in enumerate(seeds):
            win = int(j >= i)
            rows.append(
                {
                    "method": name,
                    "seed": seed,
                    "win": win,
                    "rank": 2 - win,
                    "passes": 3,
                    "finished": 1,
                    "late_passes": 0,
                    "rescues": 0,
                    "finish_s": 35,
                    "offroad": 0,
                }
            )
    data = line_probe.tables(spec, rows, lines, seeds)
    assert [s["wins"] for s in data["summary"]] == [3, 2, 1]
    primary, secondary = data["paired"][:2]
    assert primary["role"] == "primary" and primary["a_only"] == 1
    assert secondary["role"] == "secondary" and secondary["a_only"] == 2
    assert data["corner"][0]["mean_m"] == 1.0
    assert data["corner"][-2]["mean_m"] == 0
    assert [p["distance_m"] for p in data["profiles"] if not p["reset_300"]] == [
        300,
        320,
        340,
        360,
    ]
    with pytest.raises(ValueError, match="misaligned"):
        line_probe.tables(spec, rows[::-1], lines, seeds)
