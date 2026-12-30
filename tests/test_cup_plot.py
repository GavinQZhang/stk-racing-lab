"""Exercise the cup figure on synthetic tables only."""

import json

import pytest
from PIL import Image

from scripts import cup_plot as plot
from scripts.cup_analysis import tables
from src.race import race_seed


def sample():
    # The qualification winner loses to the second ZIP on the test split.
    order = ["pick.zip", "rival.zip", "alias.zip"]
    meta = {
        "smoke": False,
        "level": 2,
        "split": {"qualify": [7, 8], "test": [1, 2, 3, 4]},
        "controls": ["safe", "sprint-rule", "ai"],
        "order": order,
        "drivers": {
            name: {"zip_sha256": "x" if name != "rival.zip" else "y"} for name in order
        },
    }
    frozen = {
        "winner": "pick.zip",
        "scores": {
            "pick.zip": [2, 2, -2, -72],
            "alias.zip": [2, 2, -2, -72],
            "rival.zip": [2, 1, -3, -73],
        },
    }
    methods = order + meta["controls"]
    rows = []
    for name, wins in zip(methods, (1, 4, 1, 2, 3, 0), strict=True):
        for seed in meta["split"]["test"]:
            win = int(seed <= wins)
            rows.append(
                {
                    "method": name,
                    "seed": seed,
                    "engine_seed": race_seed(seed),
                    "difficulty": 2,
                    "start": 4,
                    "finished": 1,
                    "truncated": 0,
                    "rank": 2 - win,
                    "win": win,
                    "finish_s": 38,
                    "passes": 2 + win,
                    "rescues": 0,
                    "offroad": 0.02,
                }
            )
    return meta, frozen, tables(rows, frozen["winner"], methods)


def test_pick_order_alias_and_negative_paired_gap():
    meta, frozen, results = sample()
    assert plot.grouped(meta, frozen) == [["pick.zip", "alias.zip"], ["rival.zip"]]
    fig = plot.figure(meta, frozen, results)
    try:
        labels = [obj.get_text() for obj in fig.axes[0].texts]
        assert labels.index("pick.zip *") < labels.index("rival.zip")
        assert "alias.zip" not in labels
        assert any("pick.zip and alias.zip are byte-identical" in s for s in labels)
        assert {"25.0%", "100.0%", "0.0%", "−25.0 pp"} <= set(labels)
        assert "95% Wilson CI" in labels
        assert any("95% paired" in s for s in labels)
    finally:
        plot.plt.close(fig)


def test_verify_before_export(tmp_path, monkeypatch):
    meta, frozen, results = sample()
    folder = tmp_path / "results/cup"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps(meta))
    (folder / "frozen.json").write_text(json.dumps(frozen))
    dest = tmp_path / "new media"

    def reject(root, out):
        assert (root, out) == (tmp_path, folder)
        raise ValueError("tampered")

    monkeypatch.setattr(plot.cup, "verify", reject)
    with pytest.raises(ValueError, match="tampered"):
        plot.build(tmp_path, dest)
    assert not dest.exists()
    monkeypatch.setattr(plot.cup, "verify", lambda *_: results)
    plot.build(tmp_path, dest)
    with Image.open(dest / "cup.png") as im:
        assert im.width == 2400 and im.info["dpi"][0] == pytest.approx(200, abs=0.01)
        im.verify()


def test_reject_unlocked_choice_smoke_data_and_wrong_comparator():
    meta, frozen, results = sample()
    with pytest.raises(ValueError, match="qualification|Qualification"):
        plot.figure(meta, dict(frozen, winner="rival.zip"), results)
    with pytest.raises(ValueError, match="smoke"):
        plot.figure(dict(meta, smoke=True), frozen, results)
    (primary,) = (row for row in results["paired"] if row["role"] == "primary")
    primary.update(reference="ai")
    with pytest.raises(ValueError, match="Safe"):
        plot.figure(meta, frozen, results)
