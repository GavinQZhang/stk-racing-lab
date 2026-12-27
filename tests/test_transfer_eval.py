"""Offline transfer protocol tests. All races and policies here are synthetic."""

from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from scripts import transfer_eval as ev
from scripts import transfer_plot as plot
from scripts.sprint_agent import selected
from src.sprint import DIM, HIDDEN, N_ACTIONS


def test_split_excludes_engine_collisions_and_all_previous_panels(monkeypatch):
    monkeypatch.setattr(ev, "prior_engine_seeds", lambda _: {100})
    monkeypatch.setattr(
        ev, "sprint_split", lambda _: {"screen": [101], "camera": [102]}
    )
    monkeypatch.setattr(ev, "fresh_panel", lambda *_: {"test": [103]})
    monkeypatch.setattr(ev, "branch_panel", lambda _: [104])
    # 105 collides with branch 104 and 108 collides with qualification 106.
    monkeypatch.setattr(ev, "race_seed", lambda s: {105: 104, 108: 106}.get(s, s))
    config = {"seed_start": 100, "qualification": 2, "test": 2}
    assert ev.split_ids(Path("."), config) == {
        "qualify": [106, 107],
        "test": [109, 110],
    }


def params(value):
    shapes = [
        (HIDDEN, DIM),
        (HIDDEN,),
        (HIDDEN, HIDDEN),
        (HIDDEN,),
        (N_ACTIONS, HIDDEN),
        (N_ACTIONS,),
    ]
    return [np.full(shape, value, np.float32) for shape in shapes]


def result(seed, level, win=False):
    return {
        "seed": seed,
        "difficulty": level,
        "engine_seed": ev.race_seed(seed),
        "finished": 1,
        "finish_s": "32.5",
        "truncated": 0,
        "start": 4,
        "rank": 1 if win else 2,
        "win": int(win),
        "passes": 0,
        "events": "[]",
        "offroad": 0,
        "late_passes": 0,
        "rescues": 0,
    }


def fake_race(method, level, s):
    arm = method.split("-")[0]
    if s == 101:
        # Stay wins level 1. Tune and assist tie on level 2.
        win = arm == "stay" if level == 1 else arm in ("tune", "assist")
    elif level == 1:
        win = arm in ("source", "stay")
    else:
        win = arm == "assist" or (
            arm == "tune" and s == 102 and (method.endswith("002") or "-17-" in method)
        )
    return {"method": method, **result(s, level, win)}


def synthetic_collect(root, dst, entries, seeds, workers):
    if dst.stem == "test":
        assert ev.load(dst.parent / "frozen.json")["winners"] == {"2": "tune-17-002"}
        assert len(entries) == 36
    else:
        assert len(entries) == 15
        assert all(name.endswith("-002") for name in entries)
    ev.write(
        dst, [fake_race(name, d, s) for name in entries for d in (1, 2) for s in seeds]
    )


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path
    base = ev.load(Path("configs/sprint.json"))
    cfg = ev.load(Path("configs/transfer.json"))
    cfg.update(epochs=2, checkpoints=[1, 2], races_per_epoch=1, qualification=1, test=2)
    (root / "configs").mkdir()
    ev.save_once(root / "configs/sprint.json", base)
    ev.save_once(root / "configs/transfer.json", cfg)
    sprint = root / "results/sprint"
    sprint.mkdir(parents=True)
    source = root / "train"
    monkeypatch.setattr(
        ev, "split_ids", lambda *_: {"qualify": [101], "test": [102, 103]}
    )
    monkeypatch.setattr(ev, "collect", synthetic_collect)
    monkeypatch.setattr(ev, "deck", lambda *_: [[(2, 5)], [(2, 7)]])
    bundle = {}
    for seed in cfg["seeds"]:
        origin = params(seed)
        bundle.update({f"ppo-staged-{seed}-032.{i}": v for i, v in enumerate(origin)})
        for arm in cfg["arms"]:
            path = source / f"{arm}-{seed}"
            path.mkdir(parents=True)
            ev.save_once(
                path / "settings.json",
                {
                    "seed": seed,
                    "arm": arm,
                    "config": cfg,
                    "base": base,
                    "source_sha256": ev.actor_hash(origin),
                },
            )
            np.savez(path / "epoch-000.npz", *(params(0) if arm == "fresh" else origin))
            logs, updates = [], []
            for epoch, wrapper in enumerate((5, 7), 1):
                np.savez(path / f"epoch-{epoch:03d}.npz", *params(seed + epoch))
                logs.append(
                    {
                        "epoch": epoch,
                        "steps": 300,
                        "decisions": 90,
                        "training_return": 1.5,
                        **result(wrapper, 1 if arm == "stay" else 2),
                    }
                )
                updates.append(
                    {
                        "epoch": epoch,
                        "updates": epoch
                        * (base["sac"]["updates_per_batch"] if arm == "soft" else 1),
                        "policy_loss": -0.1,
                        "value_loss": 0.5,
                        "entropy": 1.9,
                        "model_loss": 0.4 if arm == "assist" else "",
                        "control_rms": (epoch - 1) * 0.1 if arm == "assist" else "",
                    }
                )
            # The race logger assigns rank five to an unfinished four-kart race.
            if arm == "stay":
                logs[0].update(finished=0, truncated=1, rank=5, finish_s="")
            ev.write(path / "train.csv", logs)
            ev.write(path / "optimizer.csv", updates)
    np.savez(sprint / "actors.npz", **bundle)
    return Namespace(
        root=root,
        source=source,
        out=root / "results/transfer",
        sprint=None,
        dest=None,
        stage="all",
        workers=1,
    )


def test_selection_paired_replicates_and_reproducible_release(trial):
    ev.run(trial)
    out = trial.out
    name, members, _ = selected(out, "2")
    assert name == "tune-17-002" and members == [name]
    scores = ev.read(out / "summary.csv")
    cells = ev.read(out / "groups.csv")
    effects = ev.read(out / "paired.csv")
    assert (len(scores), len(cells), len(effects)) == (72, 28, 324)
    assert [r["method"] for r in scores if r["selected"] == "1"] == [name, name]
    group = {(r["stage"], r["arm"], r["difficulty"]): r for r in cells}
    assert float(group["source", "source", "1"]["win"]) == 1
    assert float(group["early", "tune", "2"]["win"]) == pytest.approx(1 / 6, abs=1e-6)
    assert float(group["final", "assist", "2"]["win"]) == 1
    comparison = {
        (r["stage"], r["a"], r["b"]): r
        for r in effects
        if r["metric"] == "win" and r["difficulty"] == "2"
    }
    early = comparison["early", "tune", "stay"]
    assert int(early["seed_pairs"]) == 2
    assert float(early["difference"]) == pytest.approx(1 / 6, abs=1e-6)
    assert float(comparison["final", "assist", "tune"]["difference"]) == 0.5
    dest = trial.root / "review"
    ev.report(trial.root, out, dest)
    for csv in ("summary.csv", "groups.csv", "paired.csv"):
        assert (out / csv).read_bytes() == (dest / csv).read_bytes()
    plot.build(trial.root, dest)
    png = (dest / "transfer.png").read_bytes()
    assert png.startswith(b"\x89PNG") and int.from_bytes(png[16:20], "big") >= 1800
    early["difference"] = "0.7"
    with pytest.raises(ValueError, match="disagrees"):
        plot.plot_data(ev.load(trial.root / "configs/transfer.json"), scores, effects)
    # Test data favor assist. A manual switch cannot pass the qualification audit.
    lock = out / "frozen.json"
    lock.write_text(
        lock.read_text().replace('"2": "tune-17-002"', '"2": "assist-17-002"')
    )
    with pytest.raises(ValueError, match="Frozen selection"):
        ev.report(trial.root, out, dest)


def test_invalid_source_and_first_batch_control_rejected(trial):
    assist = trial.source / "assist-17"
    optimizer = assist / "optimizer.csv"
    rows = ev.read(optimizer)
    rows[0]["control_rms"] = "0.25"
    ev.write(optimizer, rows)
    with pytest.raises(ValueError, match="model control"):
        ev.run(trial)
    np.savez(assist / "epoch-000.npz", *params(-1))
    with pytest.raises(ValueError, match="starting actor"):
        ev.run(trial)
    assert not (trial.out / "qualify.csv").exists()


def test_separate_qualification_and_test_cannot_swap_actors(trial):
    trial.stage = "qualify"
    ev.run(trial)
    assert not (trial.out / "test.csv").exists()
    bundle = trial.out / "actors.npz"
    with np.load(bundle, allow_pickle=False) as data:
        values = dict(data)
    values["tune-17-002.0"][0, 0] += 1
    np.savez(bundle, **values)
    trial.stage = "test"
    with pytest.raises(ValueError, match="actor hash"):
        ev.run(trial)
    assert not (trial.out / "test.csv").exists()
