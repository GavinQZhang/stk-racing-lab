"""Rebuild numerical summaries, verify release payloads and audit recorded evidence."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.analyze import read, report
from scripts.audit_release import (
    EXTENSIONS,
    cameras,
    diagnostics,
    film_timeline,
    pages,
    release_agents,
    release_studies,
    require_inventory,
    sector_telemetry,
    studies,
    telemetry,
)
from scripts.freeze import sha256
from scripts.initials import summarize as summarize_initials
from scripts.line_study import report as report_line
from scripts.package_agent import package
from scripts.probe import summarize as summarize_probe
from scripts.scout import camera_seeds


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


def recordings(root, meta, decode, complete, *, include_timing=False, release=None):
    folder = root / "media"
    showcase = complete or release is not None
    sectors = complete or (release is not None and "sector-film" in release)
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
    extra = ["world"] if showcase or include_timing else []
    if showcase:
        extra.append("hard")
    if sectors:
        extra.append("sectors")
    cameras(root, extra)
    drivers = ["full-race", "initial", "benchmark"]
    clips = [
        ("full-race", show),
        ("stream", show),
        ("benchmark", rendered),
        ("showcase", None),
    ]
    for stem in extra:
        info = load(folder / (stem + ".json"))
        clips.extend([(stem, info), (stem + "-stream", info)])
        if stem != "sectors":
            drivers.append(stem)
    if showcase or include_timing:
        from scripts import captions
        from scripts.finish import verify as verify_finish
        from scripts.finish import verify_preview
        from scripts.horizon import verify as verify_horizon

        verify_preview(folder / "finish.gif")
        films = list(captions.FRAMES) if showcase else ["finish", "horizon"]
        if release is not None:
            require_inventory(
                folder,
                ".vtt",
                (f"{film}.{lang}.vtt" for film in films for lang in captions.LANGUAGES),
            )
        captions.build(folder, folder, films, verify=True)
        clips.extend(
            [("finish", verify_finish(root)), ("horizon", verify_horizon(root))]
        )
        scenes = load(root / "results/choices/scenes.json")
        grid = {"steps": scenes["frames"], "fps": scenes["fps"], "grid": True}
        clips.extend((s["id"], grid) for s in scenes["scenes"])
    if sectors:
        from scripts.sector_agent import selected as sector_selected

        name, mode, members, _ = sector_selected(root)
        info = load(folder / "sectors.json")
        assert name == info["method"] and mode == "context" == info["mode"]
        sector_telemetry(read(folder / "sectors.csv"), info, members)
    if showcase:
        clips.append(("story", film_timeline(root)))
        if any((folder / ("podium" + ext)).exists() for ext in (".json", ".mp4")):
            from scripts import podium

            if not sectors:
                raise ValueError("The highlight requires the sector recording")
            clips.append(("podium", podium.verify(root)))
        require_inventory(folder, ".mp4", (s + ".mp4" for s, _ in clips))
    for stem in drivers:
        info = load(folder / (stem + ".json"))
        rows = read(folder / (stem + ".csv"))
        telemetry(rows, info)
        print(stem, info["steps"], "frames", info["finish_s"], "seconds")
    for stem, expected in clips:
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
            size = (1280, 720) if stem.endswith("stream") else (1600, 900)
            if expected and expected.get("grid"):
                size = (1920, 1080)
            assert (data["width"], data["height"]) == size
            assert data["pix_fmt"] == "yuv420p"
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
    return len(clips)


def diagnostic_source(root, complete=False, base_only=False):
    """Require every diagnostic when the compact release is present."""
    if complete and base_only:
        raise ValueError("Choose either --complete or --base-only")
    if base_only:
        return None
    compact = root / "results/diagnostic-source"
    timed = root / "results/efficiency"
    if compact.exists():
        if complete:
            # The complete release must agree with the compact screen and actors.
            from scripts.world_failure import inputs

            assert inputs(compact, None)[0] == inputs(timed, None)[0]
        return compact
    if complete:
        return timed
    if (root / "failure.html").exists():
        raise FileNotFoundError("Missing results/diagnostic-source for failure.html")
    return None


def audit(decode=False, complete=False, *, base_only=False, release=False):
    if not __debug__:
        raise RuntimeError(
            "Run Python without -O so evidence assertions remain active."
        )
    root = Path(".")
    if release and (base_only or complete):
        raise ValueError("--release excludes --complete and --base-only")
    active = release_studies(root) if release else None
    if release:
        print("Checking release studies", ", ".join(sorted(active)))
        skipped = (EXTENSIONS | {"cup"}) - active
        if skipped:
            print("Skipping unpublished studies", ", ".join(sorted(skipped)))
        if "sectors" in active and "sector-film" not in active:
            print("Checking sector results and archives without a sector replay")
        release_agents(root, active)
    source = diagnostic_source(root, complete or release, base_only)
    timing = (
        complete
        or release
        or (
            not base_only
            and any(
                (root / path).exists()
                for path in (
                    "results/efficiency",
                    "results/branches",
                    "world.html",
                    "lab.html",
                    "choices.html",
                )
            )
        )
    )
    if timing:
        print("Including four timed methods, action branches and their recordings")
    print("Checking DDQN, line study and primary replays")
    if source is not None:
        print("Including world-37 diagnostics from", source)
    if not complete and not release:
        print(
            "Skipping follow-up studies (use --release for the published bundle "
            "or --complete for the extended research suite)"
        )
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
        if complete:
            from scripts.check_agents import inventory

            inventory(root / "agents", complete=True)
        if timing:
            studies(root, out, timing_only=not (complete or release), release=active)
        if source is not None:
            diagnostics(root, source)
        pages(
            root,
            out,
            complete,
            include_diagnostics=source is not None,
            include_timing=timing,
            release=active,
        )
    n_clips = recordings(
        root, meta, decode, complete, include_timing=timing, release=active
    )
    print(
        "PASS: frozen policy, split integrity, race tables, agent archives and recorded telemetry"
    )
    if decode:
        print(f"PASS: decoded {n_clips} silent H.264 streams")


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Verify DDQN, the racing line, primary replays and any bundled "
        "world-37 diagnostics offline. No local training directory is needed."
    )
    p.add_argument(
        "--decode",
        action="store_true",
        help="Decode every selected MP4 frame with FFmpeg",
    )
    scope = p.add_mutually_exclusive_group()
    scope.add_argument(
        "--base-only",
        action="store_true",
        help="Verify DDQN, racing line and primary playback only",
    )
    scope.add_argument(
        "--release",
        action="store_true",
        help="Require diagnostics, timed and held studies, sprint, tail, hard replay, "
        "story, captions, every published page and agent ZIP, and any bundled extensions",
    )
    scope.add_argument(
        "--complete",
        action="store_true",
        help="Require the full research suite including guarded, free-line and "
        "turn studies, all 13 ZIPs, pages and recordings. Use --release to audit the cup.",
    )
    p.add_argument(
        "--replay-training",
        action="store_true",
        help="Also replay Sector PPO updates (requires sector tapes and pinned CPU PyTorch)",
    )
    a = p.parse_args(argv)
    if not __debug__:
        p.error("Run Python without -O so evidence assertions remain active.")
    if a.complete and not Path("results/sprint/split.json").is_file():
        p.error(
            "--complete requires the full follow-up release, including results/sprint/split.json"
        )
    if a.release and not Path("results/sprint/split.json").is_file():
        p.error("--release requires results/sprint/split.json")
    if a.replay_training:
        if a.base_only or not Path("results/sectors/baseline.csv").is_file():
            p.error(
                "--replay-training requires the Sector PPO release and excludes --base-only"
            )
        from scripts.train_sectors import verify as verify_training

        verify_training(
            Path("."), Path("results/sectors"), load(Path("configs/sectors.json"))
        )
        print("Replayed all sector updates and matched checkpoint bytes")
    if a.release:
        audit(a.decode, release=True)
    else:
        audit(a.decode, a.complete, base_only=a.base_only)


if __name__ == "__main__":
    main()
