"""Exact original-trial replay checks without launching extra races."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.branches import load_model
from scripts.efficiency import ARMS, Trial
from scripts.world_replay import (
    EPOCHS,
    MODULES,
    SEED,
    TIMERS,
    check_arrays,
    check_csv,
    export,
    run,
    slot,
    snapshot_hashes,
)


def test_rotation_matches_shared_pool():
    seeds = [17, SEED, 73]
    for i in range(max(EPOCHS)):
        k = (i + seeds.index(SEED)) % len(ARMS)
        assert (ARMS[k:] + ARMS[:k])[slot(i + 1, seeds)] == "world"


def test_csv_requires_complete_ordered_records_except_update_timers(tmp_path):
    src, dst = tmp_path / "old", tmp_path / "new"
    header = "epoch,slot,loss,collect_s,optimize_s,total_s\n"
    src.write_text(header + "1,1,-0.15,1,2,3\n2,0,-0.14,2,4,9\n")
    row = "1,1,-0.15,9,8,17\n"
    dst.write_text(header + row)
    check_csv(src, dst, 1, TIMERS)
    with pytest.raises(ValueError, match="collect_s"):
        check_csv(src, dst, 1)
    for invalid in (
        row + row,
        row.replace("1,1,", "1,2,"),
        row.replace("-0.15", "-0.150000001"),
        row.rstrip() + ",extra\n",
        "1,1,-0.15,1,2\n",
        "",
    ):
        dst.write_text(header + invalid)
        with pytest.raises(ValueError):
            check_csv(src, dst, 1, TIMERS)


def test_actor_requires_exact_keys_shape_dtype_and_bytes(tmp_path):
    path = tmp_path / "actor.npz"
    x = np.array([0.0, 1.0], np.float32)
    np.savez(path, w=x)
    check_arrays(path, {"w": x})
    for invalid in (
        {"w": x.reshape(1, 2)},
        {"w": x.astype(np.float64)},
        {"bias": x},
        {"w": np.array([-0.0, 1.0], np.float32)},
        {"w": np.nextafter(x, x + 1)},
    ):
        with pytest.raises(ValueError):
            check_arrays(path, invalid)


def test_export_round_trip_and_local_context(tmp_path):
    torch.set_num_threads(1)
    root = Path(".")
    cfg = json.loads((root / "configs/imagination.json").read_text())
    base = json.loads((root / "configs/sprint.json").read_text())
    args = SimpleNamespace(root=root, workers=2, out=tmp_path, resume=False)
    trial = Trial("world", SEED, cfg, base, args)
    trial.epoch = 8
    trial.learner.buffer = (
        torch.randn(5, 92),
        torch.zeros(5, 4),
        torch.zeros(5, 4),
        torch.zeros(5, 4, 92),
        torch.tensor([1.0, 2.0, 1.0, 1.0, 2.0]),
    )
    state = {"epoch": 8, "learner": trial.learner.checkpoint()}
    torch.save(state, trial.state)
    export(trial)
    export(trial)
    dest = trial.folder / "snapshots"
    label = "world-37-008"
    bundle = dest / (label + ".npz")
    model = load_model(bundle, label)
    for key, t in model.state_dict().items():
        assert torch.equal(t, trial.learner.model.state_dict()[key])
    values = {}
    for name in MODULES:
        state = getattr(trial.learner, name).state_dict()
        arrays = {k: t.numpy() for k, t in state.items()}
        values.update({f"{label}.{name}.{k}": v for k, v in arrays.items()})
        if name != "model":
            check_arrays(dest / f"{name}-008.npz", arrays)
    check_arrays(bundle, values)
    local = torch.load(dest / "optimizer-008.pt", map_location="cpu", weights_only=True)
    x, *_, levels = local["learner"]["buffer"]
    check_arrays(dest / "buffer-008.npz", {"x": x.numpy(), "levels": levels.numpy()})
    with torch.no_grad():
        next(trial.learner.model.parameters()).add_(1.0)
    with pytest.raises(ValueError, match="different or nonfinite array"):
        export(trial)


def test_source_trial_is_read_only(tmp_path):
    args = SimpleNamespace(root=Path("."), out=tmp_path, source=tmp_path, resume=True)
    with pytest.raises(ValueError, match="overwrite"):
        run(args)
    assert not list(tmp_path.iterdir())


def test_previous_model_snapshot_change_fails_on_resume(tmp_path):
    folder = tmp_path / "snapshots"
    folder.mkdir()
    path = folder / "world-37-001.npz"
    np.savez(path, w=np.array([1.0]))
    hashes = snapshot_hashes(tmp_path, "world-37", 1)
    (tmp_path / "verification.json").write_text(json.dumps({"snapshot_sha256": hashes}))
    assert snapshot_hashes(tmp_path, "world-37", 1) == hashes
    np.savez(path, w=np.array([1.1]))
    with pytest.raises(ValueError, match="snapshot changed"):
        snapshot_hashes(tmp_path, "world-37", 1)
