"""Exercise the paired line chart with synthetic data only."""

import numpy as np
import pytest
from PIL import Image

from scripts import line_probe_plot as plot
from scripts.free_analysis import corner
from src.free_line import DIM, ablate


def sample():
    spec = {
        "seeds": [17],
        "checkpoint": 128,
        "n": 512,
        "primary": ["trained", "safe"],
        "secondary": ["trained", "reset_300"],
    }
    x = np.arange(DIM)
    trained = np.cos(x * 0.6) * 1.3 + np.sin(x * 1.7) * 0.62
    lines = {"trained": trained, "safe": np.zeros(DIM), "reset_300": ablate(trained)}
    scores = {"trained": 384, "safe": 352, "reset_300": 400}
    return {
        "profiles": [
            {
                "distance_m": 20 * k,
                **{name: float(line[k]) for name, line in lines.items()},
            }
            for k in x
        ],
        "corner": [r for name, line in lines.items() for r in corner(name, line)],
        "summary": [
            {"method": name, "n": 512, "wins": wins, "win": wins / 512, "finishes": 511}
            for name, wins in scores.items()
        ],
        "paired": [
            {
                "a": "trained",
                "b": name,
                "metric": "win",
                "role": role,
                "seed_pairs": 512,
                "difference": delta,
                "low_95": delta - 0.05,
                "high_95": delta + 0.05,
            }
            for name, role, delta in (
                ("safe", "primary", 0.0625),
                ("reset_300", "secondary", -0.03125),
            )
        ],
    }, spec


def test_profile_reset_window_and_signed_contrasts():
    data, spec = sample()
    fig = plot.figure(data, spec)
    try:
        top, detail, paired = fig.axes
        np.testing.assert_equal(top.lines[1].get_xdata(), np.arange(DIM) * 20)
        by_label = {line.get_label(): line for line in detail.lines}
        hand = by_label["Manual target"]
        np.testing.assert_equal(hand.get_xdata(), [300, 314, 338, 377])
        np.testing.assert_allclose(hand.get_ydata(), [0, 1.65, 1.65, 0])
        np.testing.assert_equal(by_label["Reset"].get_ydata()[1:-1], np.zeros(4))
        assert paired.lines[1].get_xdata()[0] > 0 > paired.lines[2].get_xdata()[0]
        labels = [t.get_text() for t in fig.texts]
        assert any("512 matched starts" in t for t in labels)
        assert any("−3.1   [−8.1, +1.9]" in t for t in labels)
        assert any("Actual kart positions" in t for t in labels)
    finally:
        plot.plt.close(fig)


def test_detect_mismatches():
    data, spec = sample()
    data["profiles"][16]["reset_300"] = 1
    with pytest.raises(ValueError, match="four-knot"):
        plot.figure(data, spec)
    data, spec = sample()
    data["paired"][0]["difference"] = -0.20
    with pytest.raises(ValueError, match="paired"):
        plot.figure(data, spec)
    data, spec = sample()
    data["summary"][1]["n"] = 511
    with pytest.raises(ValueError, match="panel"):
        plot.figure(data, spec)


def test_rebuild_before_render(tmp_path, monkeypatch):
    data, spec = sample()
    dest = tmp_path / "test images"

    def reject(root, out):
        assert root == tmp_path and out == root / "results/line-probe"
        raise ValueError("stale data")

    monkeypatch.setattr(plot.line_probe, "evaluate", reject)
    with pytest.raises(ValueError, match="stale data"):
        plot.build(tmp_path, dest)
    assert not dest.exists()
    monkeypatch.setattr(plot.line_probe, "evaluate", lambda *_: data)
    monkeypatch.setattr(plot.line_probe, "protocol", lambda *_: (None, spec, None))
    plot.build(tmp_path, dest)
    with Image.open(dest / "line-probe.png") as img:
        assert img.size == (2400, 1816)
        assert img.info["dpi"][0] == pytest.approx(200, abs=0.01)
        img.verify()
