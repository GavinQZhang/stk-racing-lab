"""Rebuild numerical summaries, verify release payloads and audit recorded evidence."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.analyze import read, report
from scripts.freeze import sha256
from scripts.initials import summarize as summarize_initials
from scripts.line_study import report as report_line
from scripts.package_agent import package
from scripts.probe import summarize as summarize_probe
from scripts.scout import camera_seeds
from src.race import race_seed


def load(path):
    return json.loads(path.read_text())


def score(group):
    return np.mean(
        [
            [
                float(r["finished"]),
                -float(r["rank"]),
                float(r["win"]),
                -float(r["finish_s"] or 150),
            ]
            for r in group
        ],
        axis=0,
    ).tolist()


def selection(root, meta):
    panel = read(root / "results/selection.csv")
    candidates = {}
    assert len(panel) == 6 * 40
    for name, entry in meta["models"].items():
        folder = root / "results/training" / name
        samples = read(folder / "validation.csv")
        steps = sorted({int(x["decisions"]) for x in samples})
        assert len(steps) == 9 and len(samples) == 90
        groups = {
            step: [x for x in samples if int(x["decisions"]) == step] for step in steps
        }
        assert all(
            [int(r["seed"]) for r in g] == meta["validation"] for g in groups.values()
        )
        best = max(steps, key=lambda x: score(groups[x]))
        assert best == entry["decisions"]
        np.testing.assert_allclose(score(groups[best]), entry["score"])
        if name.startswith("full"):
            data = [r for r in panel if r["method"] == name]
            assert [int(r["seed"]) for r in data] == meta["deployment_panel"]
            candidates[name] = score(data)
            np.testing.assert_allclose(candidates[name], entry["deployment_score"])
    assert max(candidates, key=candidates.get) == meta["deployed"]


def recordings(root, meta, decode):
    folder = root / "media"
    show = load(folder / "full-race.json")
    initial = load(folder / "initial.json")
    rendered = load(folder / "benchmark.json")
    assert (
        show["seed"] == initial["seed"] == 12041 and show["fps"] == initial["fps"] == 30
    )
    assert (
        show["rank"] == 1 and show["passes"] == 3 and show["method"] == meta["deployed"]
    )
    assert rendered["seed"] == 9000 and rendered["rank"] == 4 and rendered["fps"] == 10
    demo = read(root / "results/camera.csv")
    assert [int(r["seed"]) for r in demo] == camera_seeds(meta)
    assert show["seed"] in camera_seeds(meta)
    for stem in ("full-race", "initial", "benchmark"):
        info = load(folder / (stem + ".json"))
        rows = read(folder / (stem + ".csv"))
        assert int(info["engine_seed"]) == race_seed(info["seed"])
        assert len(rows) == info["steps"] and int(rows[0]["rank"]) == info["start"] == 4
        assert int(rows[-1]["rank"]) == info["rank"]
        assert [int(x["frame"]) for x in rows] == list(range(len(rows)))
        assert [float(x["t"]) for x in rows] == sorted(float(x["t"]) for x in rows)
        assert int(rows[-1]["passes"]) == len(info["events"]) == info["passes"]
        for i, event in enumerate(info["events"], 1):
            row = next(x for x in rows if int(x["passes"]) == i)
            assert abs(float(row["t"]) - event["confirmed_s"]) < 0.001
        print(stem, info["steps"], "frames", info["finish_s"], "seconds")
    for stem, expected in (
        ("full-race", show),
        ("stream", show),
        ("benchmark", rendered),
        ("showcase", None),
    ):
        clip = folder / (stem + ".mp4")
        assert clip.stat().st_size > 100000 and clip.stat().st_size < 25000000
        if decode:
            specs = json.loads(
                subprocess.check_output(
                    ["ffprobe", "-v", "error", "-show_streams", "-of", "json", clip]
                )
            )
            (data,) = specs["streams"]
            assert data["codec_type"] == "video" and data["codec_name"] == "h264"
            if expected:
                assert int(data["nb_frames"]) == expected["steps"]
                assert data["r_frame_rate"] == f"{expected['fps']}/1"
            else:
                assert 60 <= float(data["duration"]) <= 90
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-threads",
                    "2",
                    "-i",
                    clip,
                    "-f",
                    "null",
                    "-",
                ],
                check=True,
            )
    html = (root / "index.html").read_text()
    assert "media/stream.mp4" in html and "media/full-race.mp4" in html
    assert "__TABLE__" not in html and "__ROWS__" not in html


def audit(decode):
    if not __debug__:
        raise RuntimeError(
            "Run Python without -O so evidence assertions remain active."
        )
    root = Path(".")
    meta = load(root / "checkpoints/manifest.json")
    selection(root, meta)
    with TemporaryDirectory() as work:
        out = Path(work)
        report(root, root / "results/races.csv", out)
        for f in ("probes.csv", "decisions.csv", "initials.csv"):
            shutil.copyfile(root / "results" / f, out / f)
        summarize_probe(root, out)
        summarize_initials(
            root,
            out,
            load(root / "configs/ddqn.json")["seeds"],
            meta["test"] + meta["extra_medium"],
            meta["deployed"],
        )
        shutil.copytree(root / "results/line", out / "line")
        report_line(root, out / "line")
        for name in (
            "paired",
            "summary",
            "variants",
            "probe_summary",
            "initial_paired",
            "initial_summary",
            "line/summary",
            "line/paired",
        ):
            path = Path(name + ".csv")
            assert read(out / path) == read(root / "results" / path), path
        weight = root / "checkpoints" / (meta["deployed"] + ".npz")
        for stem, profile in [
            ("stk-racing-lab", None),
            ("lighthouse", root / "results/line/profile.json"),
        ]:
            new = out / (stem + ".zip")
            package(new, weight, profile)
            assert sha256(new) == sha256(root / "agents" / new.name)
    recordings(root, meta, decode)
    print(
        "PASS: frozen policy, split integrity, race tables, agent archives and recorded telemetry"
    )
    if decode:
        print("PASS: decoded all four silent H.264 streams")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--decode", action="store_true", help="Also decode every frame with FFmpeg"
    )
    audit(p.parse_args().decode)
