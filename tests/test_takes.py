"""Camera provenance fixtures with deliberately different outcomes per mode."""

import json

import pytest

from scripts import takes
from scripts.analyze import write
from src.race import race_seed


def result(seed, rank, finish, steps):
    return {
        "method": "synthetic-policy",
        "difficulty": 2,
        "seed": seed,
        "engine_seed": race_seed(seed),
        "start": 4,
        "rank": rank,
        "steps": steps,
        "passes": 2,
        "finished": 1,
        "truncated": 0,
        "win": int(rank == 1),
        "finish_s": finish,
    }


def race(seed, rank):
    return dict(
        result(seed, rank, 22.0, 721),
        last_lead=18.5,
        lead_changes=1,
        close_s=2.5,
        choices=4,
        late_passes=1,
        rescues=0,
    )


def setup(root, monkeypatch, kind="world", *, previews=True):
    source, media = root / "private", root / "media"
    study, key = takes.STUDIES[kind]
    camera = root / "results" / study
    camera.mkdir(parents=True)
    source.mkdir()
    media.mkdir()
    frozen = {"split": {"camera": [21, 32]}, "winners": {key: "synthetic-policy"}}
    (camera / "frozen.json").write_text(json.dumps(frozen))
    write(camera / "camera.csv", [race(21, 1), race(32, 2)])
    for seed, ranks in [(21, [4, 2, 2, 2, 2]), (32, [4, 1, 2, 1, 1])]:
        path = source / f"{kind}-{seed}"
        meta = dict(
            result(seed, ranks[-1], 1.025, len(ranks)),
            action_scores="probabilities",
            fps=30,
        )
        path.with_suffix(".json").write_text(json.dumps(meta))
        rows = [
            {"frame": i, "t": t, "rank": rank, "passes": 2}
            for i, (rank, t) in enumerate(
                zip(ranks, [0, 0.94, 0.97, 1.0, 1.03], strict=True)
            )
        ]
        write(path.with_suffix(".csv"), rows)
        path.with_suffix(".mp4").write_bytes(b"mock source")
    for ext in takes.ASSETS:
        p = media / (kind + ext)
        if ext in (".json", ".csv"):
            p.write_bytes((source / (kind + "-32" + ext)).read_bytes())
        else:
            p.write_bytes(p.name.encode())
    calls = []
    monkeypatch.setattr(takes, "inspect_video", lambda *args: calls.append(args))
    args = [
        "--kind",
        kind,
        "--source",
        str(source),
        "--camera",
        str(camera),
        "--media",
        str(media),
        "--attempts",
        "32",
        "21",
        "--out",
        str(camera / "takes.json"),
    ]
    if previews:
        write(source / "preview.csv", [race(32, 4)])
        args.extend(["--previews", str(source / "preview.csv")])
    takes.main(args)
    assert [(p.name, n) for p, _, n, _ in calls] == [
        (kind + "-32.mp4", 5),
        (kind + "-21.mp4", 5),
        (kind + ".mp4", 5),
        (kind + "-stream.mp4", 5),
    ]
    return camera


@pytest.mark.parametrize("kind", ["world", "sectors", "hard"])
def test_offline_verification_needs_only_public_files(tmp_path, monkeypatch, kind):
    setup(tmp_path, monkeypatch, kind, previews=kind == "world")
    (tmp_path / "private").rename(tmp_path / "hidden")
    data = takes.verify(tmp_path, kind)
    assert "private" not in json.dumps(data)
    assert data["scout"]["count"] == 2
    assert [t["seed"] for t in data["attempts"]] == [32, 21]
    assert [t["scout_order"] for t in data["attempts"]] == [2, 1]
    assert data["attempts"][1]["last_lead"] is None
    if kind == "world":
        assert data["previews"]["runs"][0]["last_lead_s"] == 18.5
        assert data["previews"]["runs"][0]["rank"] == 4
    else:
        assert data["previews"] is None
    selected = data["selected"]
    assert selected["attempt"] == 1 and selected["rank"] == 1
    assert selected["last_lead"] == {
        "frame": 3,
        "race_s": 1.0,
        "to_finish_s": 0.025,
        "retake": True,
    }
    monkeypatch.chdir(tmp_path)
    takes.main(["--kind", kind, "--verify"])


@pytest.mark.parametrize("ext", takes.ASSETS)
def test_every_published_asset_is_bound(tmp_path, monkeypatch, ext):
    setup(tmp_path, monkeypatch)
    with (tmp_path / "media" / ("world" + ext)).open("ab") as file:
        file.write(b"\n")
    with pytest.raises(ValueError):
        takes.verify(tmp_path, "world")


@pytest.mark.parametrize("change", ["lead", "attempt", "preview", "frozen", "scout"])
def test_mismatched_recording_ledgers_fail(tmp_path, monkeypatch, change):
    folder = setup(tmp_path, monkeypatch)
    manifest = folder / "takes.json"
    data = json.loads(manifest.read_text())
    if change == "lead":
        data["selected"]["last_lead"]["race_s"] = 18.5
    elif change == "attempt":
        data["attempts"][1]["steps"] += 1
    elif change == "preview":
        data["previews"]["runs"][0]["rank"] = 1
    elif change == "frozen":
        path = folder / "frozen.json"
        frozen = json.loads(path.read_text())
        frozen["winners"]["world"] = "other-driver"
        path.write_text(json.dumps(frozen))
    else:
        write(folder / "camera.csv", [race(21, 1), race(32, 3)])
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        takes.verify(tmp_path, "world")


def test_selection_requires_an_actual_capture(tmp_path, monkeypatch):
    camera = setup(tmp_path, monkeypatch)
    source = tmp_path / "private"
    media = tmp_path / "media"
    with pytest.raises(ValueError, match="absent"):
        takes.build("world", source, [21], camera, media=media)
    with pytest.raises(ValueError, match="Repeated"):
        takes.build("world", source, [32, 32], camera, media=media)
    with pytest.raises(ValueError, match="separate"):
        takes.build("world", source, [32], camera, camera / "camera.csv", media)
    original = source / "world-32.json"
    original.write_text(original.read_text() + "\n")
    with pytest.raises(ValueError, match="telemetry"):
        takes.build("world", source, [32], camera, media=media)


def test_entering_first_once_does_not_imply_regaining_the_lead():
    rows = [
        {"frame": i, "t": t, "rank": r, "passes": 0}
        for i, (t, r) in enumerate([(0, 4), (0.05, 1), (0.08, 1)])
    ]
    summary = {"rank": 1, "finish_s": 0.075, "steps": 3, "passes": 0}
    assert takes.last_lead(rows, summary)["retake"] is False
    rows[1]["frame"] = 2
    with pytest.raises(ValueError, match="frame"):
        takes.last_lead(rows, summary)
