"""Check sector telemetry and the recorded decision panel without the engine."""

from types import SimpleNamespace

import numpy as np
import pytest

from src import hud, sector_hud
from src.race import command
from src.sectors import GATE_NAMES, OPTION_NAMES, STAGES


@pytest.fixture
def tick():
    karts = [SimpleNamespace(id=i) for i in range(4)]
    karts[-1] = SimpleNamespace(id=3, position=2, speed=25.0, is_on_road=True)
    base = SimpleNamespace(kart_ix=3, world=SimpleNamespace(time=3.25, karts=karts))
    obs = {
        "phase": 3,
        "energy": [2.5],
        "center_path_distance": [-1.25],
        "powerup_type": 4,
        "powerup_count": 1,
        "attachment": 9,
    }
    actor = SimpleNamespace(
        decisions=[], mode="context", driver=SimpleNamespace(offset=1.2, cool=4)
    )
    audit = SimpleNamespace(
        events=[{"confirmed_s": 3.0}], length=880, prev_dist=75.0, s=[72, 73, 78, 75]
    )
    return base, obs, command(steer=-0.25, nitro=True), actor, audit


def test_substep_rows_follow_decisions_and_keep_a_fixed_schema(tick):
    _, _, _, actor, audit = tick
    # The recording callback sees a new distance before the next actor tick.
    start = sector_hud.row_data(*tick, 0, categorical=True)
    assert ",".join(start) == (
        "frame,t,rank,metres,passes,v,offset,road,steer,gas,brake,nitro,fire,rescue,"
        "drift,s0,s1,s2,s3,gate,option,p0,p1,p2,energy,center_m,powerup,powerup_count,"
        "attachment,remaining_cooldown,mode"
    )
    assert (start["gate"], start["option"]) == (0, -1)
    assert start["p0"] == start["p1"] == start["p2"] == 0
    assert (start["energy"], start["center_m"]) == (2.5, -1.25)
    assert (start["powerup"], start["powerup_count"], start["attachment"]) == (4, 1, 9)
    assert (start["offset"], start["remaining_cooldown"]) == (1.2, 4)
    assert (start["rank"], start["v"], start["passes"]) == (2, 90, 1)
    assert [start[f"s{i}"] for i in range(4)] == list(audit.s)
    p = np.array([0.7123456, 0.2, 0.0876544], dtype=np.float32)
    actor.decisions.append((None, 1, p))
    first = sector_hud.row_data(*tick, 1)
    assert first == dict(start, frame=1, gate=1, option=1, p0=p[0], p1=p[1], p2=p[2])
    audit.prev_dist = 77.5
    assert sector_hud.row_data(*tick, 2) == dict(first, frame=2, metres=77.5)
    assert len(actor.decisions) == 1


def test_render_all_gates_highlights_the_actual_choice(tick, monkeypatch):
    _, obs, _, actor, audit = tick
    frame = np.full((720, 1280, 3), 127, np.uint8)
    panel = sector_hud.Panel("PPO / CONTEXT VOTE", 2, 61000)
    labels = []

    def capture(canvas, x, y, s, size, color=hud.WHITE, *args):
        labels.append((s, color))
        hud.draw_text(canvas, x, y, s, size, color, *args)

    monkeypatch.setattr(sector_hud, "draw_text", capture)
    for gate in range(len(STAGES) + 1):
        labels.clear()
        if gate:
            actor.decisions.append((None, gate % 3, (0.65, 0.2, 0.15)))
        row = sector_hud.row_data(*tick, gate)
        image = panel.render(frame, obs, actor, audit, row)
        assert image.size == (1600, 900) and image.mode == "RGB"
        assert row["gate"] == gate
        stage = max(0, gate - 1)
        assert (GATE_NAMES[stage].upper(), hud.WHITE) in labels
        assert (f"{STAGES[stage]:.0f} m", hud.WHITE) in labels
        for i, name in enumerate(OPTION_NAMES[stage]):
            selected = i == row["option"]
            assert (name, hud.MINT if selected else hud.WHITE) in labels
            score = ("65.0%", "20.0%", "15.0%")[i] if gate else "--"
            assert (score, hud.MINT if selected else hud.MUTED) in labels
    assert sector_hud.row_data(*tick, gate + 1) == dict(row, frame=gate + 1)
    np.testing.assert_array_equal(np.asarray(image)[78:798, :1280], frame)
