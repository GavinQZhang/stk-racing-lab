"""Keep the total, early-deficit and reversal denominators distinct."""

import numpy as np
import pytest
from PIL import Image

from scripts import held_plot as plot


def panel():
    data = {"contexts": [], "reversal": [], "gains": []}
    # Four reversals (one of each finish type) per seed on level 1.
    for level in (1, 2):
        for seed in range(51000, 51012):
            for j in range(8):
                data["contexts"].append(
                    {
                        "seed": seed,
                        "difficulty": level,
                        "prefix": 10 + 12 * j,
                        "behind": j < 6,
                        "reversal": level == 1 and j < 4,
                        "finish": tuple(plot.OUTCOMES)[j % 4],
                    }
                )
    for level in (1, 2, "pooled"):
        rows = [r for r in data["contexts"] if level in ("pooled", r["difficulty"])]
        arrays = [
            np.array([r[k] for r in rows])
            for k in ("seed", "behind", "reversal", "finish")
        ]
        data["reversal"].extend(
            dict(r, difficulty=level) for r in plot.held_analysis.rates(*arrays)
        )
    for ref in ("uniform", "fixed5", "actor"):
        for metric in ("return_4", "tail_return", "win"):
            data["gains"].append(
                {
                    "difficulty": "pooled",
                    "method": "model",
                    "reference": ref,
                    "metric": metric,
                    "gain": 0.05,
                    "low_95": -0.0002,
                    "high_95": 0.1,
                }
            )
    return data


def test_figure_has_matched_cells_and_distinct_denominators(tmp_path, monkeypatch):
    monkeypatch.setattr(plot.held_analysis, "verify", lambda *_: panel())
    monkeypatch.setattr(plot, "load", lambda _: {"actor": "fixture"})
    save = plot.save

    def inspect(fig, folder, name):
        text = [t.get_text() for t in fig.texts]
        assert {"48/192", "48/144", "12/48", "0/96", "—"} <= set(text)
        assert "+0.0500    [−0.0002, +0.1000]" in text
        assert "+0.050    [−0.0002, +0.100]" in text
        assert "+5.00    [−0.02, +10.00]" in text
        assert len(fig.axes[0].patches) == 192
        assert sum(t.get_text() == "L" for t in fig.axes[0].texts) == 12
        save(fig, folder, name)

    monkeypatch.setattr(plot, "save", inspect)
    dest = tmp_path / "figures/horizon.png"
    plot.build(tmp_path, dest)
    with Image.open(dest) as im:
        assert im.width > 1900 and 1 < im.width / im.height < 2
        im.verify()


def test_partial_table_does_not_become_a_white_cell():
    with pytest.raises(ValueError, match="12 seeds"):
        plot.grid(None, panel()["contexts"][:-1])
