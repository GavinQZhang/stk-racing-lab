"""Synthetic, deterministic level-matched follow-through. No game or Torch."""

import numpy as np
import pytest

from scripts import branches
from scripts import held_finish as hf
from scripts.train_sprint import sample_race
from tests.test_world_forks import Race, actor

GAMMA = 0.993


class Lap(Race):
    """A warm-up tick, one prefix decision and ten plus a partial tail decision."""

    def step(self, cmd):
        self.tick += 1
        self.world.time = self.tick / 10
        me = self.world.karts[3]
        me.distance_down_track += 2.1 + float(cmd["steer"][0])
        me.speed = 21.0 + self.tick % 6
        me.is_on_road = self.tick % 4 != 0
        done = self.tick == 35
        if done:
            me.position = self.config.difficulty
            me.has_finished_race, me.finish_time = True, self.world.time
        return (
            self.obs(),
            1.0,
            done and not self.timeout,
            done and self.timeout,
            {"distance": me.distance_down_track},
        )


@pytest.fixture
def archive(monkeypatch):
    monkeypatch.setattr(branches, "make_race", Lap)
    monkeypatch.setattr(hf, "make_race", Lap)

    def generate(net, d=1, forced=5):
        row, (x, y) = branches.branch((net, d, 42, 1, forced, 4))
        return {k: str(v) for k, v in row.items()}, x, y

    return generate


@pytest.mark.parametrize("level", [1, 2])
def test_matches_training_reward_through_one_tick_terminal_decision(archive, level):
    net = actor()
    archived = archive(net, level)
    row, arrays = hf.run_one((net, GAMMA, archived))
    hf.check_one(row, arrays, archived, net, GAMMA)
    result, batch = sample_race(Lap(level), net, (level, 42), 37)
    x, a, y, ticks = arrays
    np.testing.assert_array_equal(x, np.stack([t[0] for t in batch[6:]]))
    np.testing.assert_array_equal(a, [t[1] for t in batch[1:]])
    np.testing.assert_array_equal(y, [t[2] for t in batch[1:]])
    assert row["rank"] == result["rank"] == level and row["tail_decisions"] == 11
    assert len(ticks) == 32 and row["metres_10"] == ticks[30, 1]
    assert row["kmh_4"] == ticks[12, 3] and row["kmh_10"] == ticks[30, 3]
    assert row["return_4"] == np.cumsum(archived[2] * GAMMA ** np.arange(4))[-1]
    assert row["return_4_native"] == np.cumsum(y[:4] * GAMMA ** np.arange(4))[-1]
    assert row["tail_return"] == np.cumsum(y * GAMMA ** np.arange(11))[-1]


def test_greedy_continuation_uses_forced_state(archive):
    net = actor()
    net[-1][5] = 0.2
    net[0][0, 18] = net[2][0, 0] = 1
    net[4][1, 0], net[4][7, 0] = 5, -5
    archived = archive(net, forced=7)
    row, arrays = hf.run_one((net, GAMMA, archived))
    hf.check_one(row, arrays, archived, net, GAMMA)
    assert row["greedy"] == 5
    assert arrays[1].tolist() == [7, 7, 7, 7, 1, 7, 1, 7, 1, 7, 1]


@pytest.mark.parametrize("field", ["digest", "state", "reward", "timeout"])
def test_inconsistent_prefix_and_early_end_rejected(archive, monkeypatch, field):
    net = actor()
    ref, x, r = archive(net)
    if field == "digest":
        ref["digest"] = "0" * 64
    elif field == "state":
        # Change only the sign of an exact zero to exercise byte-level matching.
        i = np.flatnonzero(x[-1] == 0)[0]
        x[-1, i] = -x[-1, i]
    elif field == "reward":
        r[-1] = np.nextafter(r[-1], np.float32(10))
    else:
        monkeypatch.setattr(hf, "make_race", lambda d: Lap(d, timeout=True))
    with pytest.raises(ValueError, match=r"\(1, 42, 1, 5\)"):
        hf.run_one((net, GAMMA, (ref, x, r)))


@pytest.mark.parametrize(
    "field", ["held", "replan", "ticks", "bonus", "rank", "clock", "score"]
)
def test_recheck_all_actions_and_observed_rewards(archive, field):
    net = actor()
    archived = archive(net, forced=3)
    row, arrays = hf.run_one((net, GAMMA, archived))
    _, a, r, ticks = arrays
    if field == "held":
        a[3] = 5
    elif field == "replan":
        a[-1] = 1
    elif field == "ticks":
        ticks[12, 1] += 0.1
    elif field == "bonus":
        r[-1] -= 6
    elif field == "rank":
        ticks[30, 2] = 3
    elif field == "clock":
        ticks[9, 0] += 0.1
    else:
        row["tail_return"] += 0.01
    with pytest.raises(AssertionError):
        hf.check_one(row, arrays, archived, net, GAMMA)


def test_resume_then_verify_without_simulation_or_repair(
    archive, monkeypatch, tmp_path
):
    net = actor()
    work = [archive(net, d, a) for d in (1, 2) for a in (3, 4)]
    monkeypatch.setattr(
        hf, "inputs", lambda root, smoke: ({"gamma": GAMMA, "smoke": smoke}, net, work)
    )
    calls = []

    def worker(fn, jobs, n):
        calls.append(len(jobs))
        for i, job in enumerate(jobs):
            if i == 1 and len(calls) == 1:
                raise InterruptedError()
            yield fn(job)

    monkeypatch.setattr(hf, "isolated", worker)
    out = tmp_path / "held"
    with pytest.raises(InterruptedError):
        hf.collect(tmp_path, out, 2, smoke=True)
    assert not (out / "tested.json").exists()
    part = next((out / "parts").glob("*.npz"))
    initial_time = part.stat().st_mtime_ns
    rows = hf.collect(tmp_path, out, 2, smoke=True)
    assert len(rows) == 4 and part.stat().st_mtime_ns == initial_time
    assert hf.verify(tmp_path, out, smoke=True) == rows
    assert hf.collect(tmp_path, out, 2, smoke=True) == rows
    assert calls == [4, 3]
    with pytest.raises(ValueError):
        hf.verify(tmp_path, out)
    with (out / "races.csv").open("a") as stream:
        stream.write("tampered\n")
    with pytest.raises(ValueError):
        hf.verify(tmp_path, out, smoke=True)
    assert calls == [4, 3]
