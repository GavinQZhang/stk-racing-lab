"""Local restart safeguards. No race workers, engine, or gradient updates."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from scripts import efficiency, train_sprint, train_transfer
from src import actor_critic

TRAIN = "epoch,seed\n1,11\n1,12\n2,13\n2,14\n"
OPTIM = "epoch,updates\n1,5\n2,10\n"
DECK = [[(1, 11), (1, 12)], [(2, 13), (2, 14)]]


class CollectionRequested(Exception):
    """Stop before starting a race."""


@pytest.fixture(params=["sprint", "transfer", "efficiency"])
def run(request, tmp_path, monkeypatch):
    """Use the trainer entry points with a fake learner and no worker pool."""
    cfg = {
        "epochs": 2,
        "races_per_epoch": 2,
        "ppo": {},
        "gamma": 0.99,
        "source_epoch": 1,
    }
    args = SimpleNamespace(
        root=tmp_path, source=tmp_path, out=tmp_path, workers=1, resume=True
    )
    learner = Mock()
    learner.arrays.return_value = [[1.0]]
    pool = Mock()
    pool.map.side_effect = CollectionRequested
    folder = tmp_path / ("fresh-17" if request.param == "transfer" else "ppo-17")
    folder.mkdir()
    optim = "optimizer.csv"
    if request.param == "sprint":
        monkeypatch.setattr(actor_critic, "PPO", lambda *_: learner)
        monkeypatch.setattr(train_sprint, "schedule", lambda *_: DECK)

        def start():
            train_sprint.train(cfg, "ppo", "mixed", 17, folder, pool, resume=True)
    elif request.param == "transfer":
        monkeypatch.setattr(train_transfer, "source", lambda *_: (None, "abc"))
        monkeypatch.setattr(train_transfer, "initialize", lambda *_: learner)
        monkeypatch.setattr(train_transfer, "deck", lambda *_: DECK)

        def start():
            train_transfer.train({}, cfg, 17, "fresh", args, pool)
    else:
        optim = "updates.csv"
        monkeypatch.setattr(
            efficiency.Trial, "factory", staticmethod(lambda *_: learner)
        )

        def start():
            return efficiency.Trial("ppo", 17, cfg, {}, args)

    return SimpleNamespace(
        folder=folder,
        train=folder / "train.csv",
        optim=folder / optim,
        state=folder / "optimizer.pt",
        start=start,
        learner=learner,
        pool=pool,
        kind=request.param,
    )


@pytest.mark.parametrize("existing", ["train", "optim", "actor"])
def test_missing_snapshot_does_not_reinitialize(run, existing):
    actor = run.folder / "epoch-001.npz"
    target = {"train": run.train, "optim": run.optim, "actor": actor}[existing]
    target.write_bytes(b"prior progress")
    with pytest.raises(ValueError, match=r"optimizer\.pt is missing"):
        run.start()
    assert list(run.folder.iterdir()) == [target]
    assert target.read_bytes() == b"prior progress"


def snapshot(run, epoch):
    torch.save(
        {
            "epoch": epoch,
            "learner": {"updates": 5 * epoch},
            "rng": torch.get_rng_state(),
            "seconds": 1.0,
            "steps": 20,
            "decisions": 4,
        },
        run.state,
    )


def check_next_batch(run, done):
    if run.kind == "efficiency":
        assert run.start().epoch == done
    else:
        with pytest.raises(CollectionRequested):
            run.start()
        jobs = run.pool.map.call_args.args[1]
        assert jobs[0][1] == DECK[done]
    run.learner.learn.assert_not_called()


def test_new_run_beside_existing_results_and_unsaved_tail(run):
    sibling = run.folder.parent / "other"
    sibling.mkdir()
    (sibling / "train.csv").write_text(TRAIN)
    run.folder.rmdir()
    check_next_batch(run, 0)
    initial = run.folder / "epoch-000.npz"
    assert initial.exists()
    snapshot(run, 1)
    run.train.write_text(TRAIN)
    run.optim.write_text(OPTIM)
    check_next_batch(run, 1)
    assert run.train.read_text() == "epoch,seed\n1,11\n1,12\n"
    assert run.optim.read_text() == "epoch,updates\n1,5\n"
    assert (sibling / "train.csv").read_text() == TRAIN


def test_completed_run_and_repeated_recovery_keep_both_backups(run):
    snapshot(run, 2)
    run.train.write_text(TRAIN + "3,15\n3,")
    run.optim.write_text(OPTIM)
    run.start()
    run.learner.restore.assert_called_once_with({"updates": 10})
    (first,) = run.folder.glob("resume-*")
    assert (first / run.train.name).read_text() == TRAIN + "3,15\n3,"
    assert (first / run.optim.name).read_text() == OPTIM
    assert run.train.read_text() == TRAIN
    assert run.optim.read_text() == OPTIM

    # Repeating a clean restart must leave both logs and prior backups alone.
    inode = run.train.stat().st_ino
    run.start()
    assert run.train.stat().st_ino == inode
    assert list(run.folder.glob("resume-*")) == [first]
    run.optim.write_text(OPTIM + "3,15\n")
    run.start()
    (second,) = set(run.folder.glob("resume-*")) - {first}
    assert (second / run.optim.name).read_text() == OPTIM + "3,15\n"
    assert (second / run.train.name).read_text() == TRAIN
    assert (first / run.optim.name).read_text() == OPTIM
    assert run.optim.read_text() == OPTIM


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "",
        "epoch,updates\n1,5\n",
        "epoch,updates\n1,5\n3,15\n",
        "epoch,updates\n1,5\n2\n",
        "epoch,updates\n1,5\n2,\n",
        OPTIM.rstrip(),
        OPTIM + "2,10\n",
    ],
)
def test_invalid_second_log_never_truncates_first(tmp_path, bad):
    train, optim = tmp_path / "train.csv", tmp_path / "optimizer.csv"
    train.write_text(TRAIN + "3,15\n")
    if bad is not None:
        optim.write_text(bad)
    with pytest.raises(ValueError, match="optimizer.csv.*epoch 2"):
        train_sprint.resume_logs(train, optim, 2, 2)
    assert train.read_text() == TRAIN + "3,15\n"
    assert (optim.read_text() if optim.exists() else None) == bad
    assert not list(tmp_path.glob("resume-*"))


@pytest.mark.parametrize("replacement", ["", "1,11\n", "2,20\n"])
def test_reject_missing_duplicate_or_misordered_races(tmp_path, replacement):
    train, optim = tmp_path / "train.csv", tmp_path / "updates.csv"
    train.write_text(TRAIN.replace("1,12\n", replacement))
    optim.write_text(OPTIM)
    with pytest.raises(ValueError, match="train.csv.*epoch 2"):
        train_sprint.resume_logs(train, optim, 2, 2)
    assert train.read_text() == TRAIN.replace("1,12\n", replacement)


def test_backup_failure_leaves_both_logs(tmp_path, monkeypatch):
    train, optim = tmp_path / "train.csv", tmp_path / "updates.csv"
    train.write_text(TRAIN + "3,15\n")
    optim.write_text(OPTIM + "3,15\n")
    copy = train_sprint.shutil.copy2

    def fail_second(src, dst):
        if src == optim:
            raise OSError("disk full")
        copy(src, dst)

    monkeypatch.setattr(train_sprint.shutil, "copy2", fail_second)
    with pytest.raises(OSError, match="disk full"):
        train_sprint.resume_logs(train, optim, 2, 2)
    assert train.read_text() == TRAIN + "3,15\n"
    assert optim.read_text() == OPTIM + "3,15\n"


def test_preserves_prefix_bytes_and_tolerates_unfinished_tail(tmp_path):
    train, optim = tmp_path / "train.csv", tmp_path / "updates.csv"
    data = TRAIN.replace("11", '"11"').replace("\n", "\r\n").encode()
    train.write_bytes(data + b"3,15\r\n3,")
    optim.write_text(OPTIM)
    train_sprint.resume_logs(train, optim, 2, 2)
    assert train.read_bytes() == data


def test_only_initial_weights_or_new_directory_can_start_at_zero(tmp_path):
    state = tmp_path / "optimizer.pt"
    assert train_sprint.load_snapshot(state, 2) is None
    (tmp_path / "epoch-000.npz").write_bytes(b"initial")
    assert train_sprint.load_snapshot(state, 2) is None
    for epoch in [0, -1, 3, True, 1.5]:
        torch.save({"epoch": epoch, "learner": {"updates": 5}}, state)
        with pytest.raises(ValueError, match="Invalid optimizer snapshot"):
            train_sprint.load_snapshot(state, 2)
    state.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Cannot read optimizer snapshot"):
        train_sprint.load_snapshot(state, 2)


def test_standalone_truncation_api(tmp_path):
    path = tmp_path / "optimizer.csv"
    path.write_text(OPTIM + "3,15\n")
    train_sprint.truncate_log(path, 2)
    assert path.read_text() == OPTIM
    train_sprint.truncate_log(path, 0)
    assert not path.exists()
    train_sprint.truncate_log(path, 0)
