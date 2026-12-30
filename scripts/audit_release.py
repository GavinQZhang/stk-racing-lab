"""Check generated pages, recorded race evidence and all follow-up studies offline."""

from __future__ import annotations

from html.parser import HTMLParser
from itertools import pairwise
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np

from scripts import explorer, replay
from scripts.analyze import read
from scripts.freeze import sha256
from scripts.preview import published
from scripts.sprint_eval import check, load, prior_engine_seeds
from src.race import race_seed

CORE = frozenset({"efficiency", "sprint", "tail"})
EXTENSIONS = frozenset({"transfer", "sectors", "challenge", "turn", "free", "guarded"})


def release_studies(root):
    """Select published extensions by their presence, never by passing a check."""
    from scripts.takes import ASSETS

    results = root / "results"
    active = set(CORE)
    for name in EXTENSIONS | {"cup", "line-probe", "bend"}:
        if (results / name).exists():
            active.add(name)
    if "bend" in active:
        active.add("sectors")
    # A single leftover asset must trigger a full check of the related take.
    if (
        (root / "sectors.html").exists()
        or any((root / "media" / ("sectors" + ext)).exists() for ext in ASSETS)
        or any(
            (results / "sectors" / name).exists()
            for name in ("camera.csv", "takes.json")
        )
    ):
        active.update(("sectors", "sector-film"))
    # A complete tree is useful on its own, before contextual weights ship.
    if (root / "challenge.html").exists() or replay.challenge_ready(root):
        active.update(("challenge", "challenge-page", "sectors"))
    return frozenset(active)


def require_inventory(folder, suffix, expected):
    actual = {p.name for p in folder.glob("*" + suffix) if p.is_file()}
    expected = set(expected)
    if actual != expected:
        raise ValueError(
            f"Unexpected inventory in {folder}: missing {sorted(expected - actual)}, "
            f"unverified {sorted(actual - expected)}"
        )


def release_agents(root, active):
    """Every published archive must have a corresponding rebuild in studies()."""
    from scripts.check_agents import PACKAGES, inventory

    folder = root / "agents"
    inventory(folder, complete=False)
    required = active | {"main", "line"}
    require_inventory(
        folder,
        ".zip",
        (name for name, (study, _, _) in PACKAGES.items() if study in required),
    )


def telemetry(raw, info):
    """Reconcile each pass with the stored progress of both vehicles.

    Starting locations are zeroed during the countdown. A transient pass may
    begin immediately at launch. Check for prior trailing where observable.
    """
    frames = replay.frames(raw, info)
    assert info["engine_seed"] == race_seed(info["seed"])
    assert frames[0][1] == info["start"] == 4
    assert info["finished"] and not info["truncated"]
    assert frames[-1][1] == info["rank"] and info["win"] == (info["rank"] == 1)
    assert abs(frames[-1][0] - info["finish_s"]) < 0.2
    assert abs(frames[-1][-1][4] - info["progress_m"]) < 0.002
    assert all(1 <= r[1] <= 4 for r in frames)
    assert all(a[0] <= b[0] and a[2] <= b[2] for a, b in pairwise(frames))
    first = next(i for i, r in enumerate(frames) if r[6])
    stride = round(0.3 * info["fps"])
    for start in range(first, len(frames), stride):
        group = frames[start : start + stride]
        # One tactical decision is held for three 10 Hz steering ticks.
        assert all(r[6] and r[-1][:2] == group[0][-1][:2] for r in group)
        values = np.asarray(group[0][-1][0])
        assert np.isfinite(values).all()
        if info.get("action_scores") == "probabilities":
            assert (values >= 0).all() and (values <= 1).all()
    events = info["events"]
    assert frames[-1][2] == len(events) == info["passes"]
    assert len({e["rival"] for e in events}) == len(events)
    assert [e["confirmed_s"] for e in events] == sorted(
        e["confirmed_s"] for e in events
    )
    assert info["late_passes"] == sum(e["ahead_s"] >= 5 for e in events)
    for i, event in enumerate(events, 1):
        k = event["rival"]
        onset, end = event["ahead_s"], event["confirmed_s"]
        assert k in (0, 1, 2) and end - onset >= 0.999
        # A single frame can confirm more than one opponent. Timestamps are
        # rounded to milliseconds in JSON and 0.1 ms in CSV.
        row = next(x for x in frames if x[2] >= i)
        assert abs(row[0] - end) <= 0.0006 and row[1] == event["rank"]
        sustained = [r for r in frames if onset - 0.0006 <= r[0] <= end + 0.0006]
        assert len(sustained) >= info["fps"] + 1
        # Each opponent's longitudinal position is rounded to 1 mm.
        assert min(r[7 + k] for r in sustained) >= 0.499
        assert not any(r[-1][2][-1] for r in sustained)
        if onset > 1.0:
            assert any(r[7 + k] < -0.499 for r in frames if r[0] < onset)


def cameras(root, stems):
    from scripts.film import catalog
    from scripts.takes import verify as verify_takes

    for stem in stems:
        verify_takes(root, stem)
        study, seeds, name, _ = catalog(stem, root)
        clip = load(root / "media" / (stem + ".json"))
        data = read(root / "results" / study / "camera.csv")
        assert clip["seed"] in seeds and clip["method"] == name
        assert clip["fps"] == 30 and clip["difficulty"] == 2
        assert clip["action_scores"] == "probabilities"
        assert [int(r["seed"]) for r in data] == seeds
        for row in data:
            check(row)
            assert row["method"] == name and int(row["difficulty"]) == 2


class Links(HTMLParser):
    """Only navigation can leave the portable site. Assets must work offline."""

    def __init__(self, assets):
        super().__init__()
        self.assets = assets

    def handle_starttag(self, tag, attrs):
        for k, value in attrs:
            if k not in ("href", "poster", "src") or not value:
                continue
            if value.startswith(("data:image/", "#")):
                continue
            ref = urlsplit(value)
            if ref.scheme or ref.netloc:
                assert tag == "a" and ref.scheme == "https", value
            elif ref.path:
                path = unquote(ref.path)
                assert not path.startswith("/") and ".." not in Path(path).parts, value
                assert "/" + path in self.assets, value


def pages(
    root,
    out,
    complete,
    *,
    include_diagnostics=False,
    include_timing=False,
    release=None,
):
    """Regenerate the documents with exactly the same relative asset paths."""
    showcase = complete or release is not None
    stage = out / "site"
    stage.mkdir()
    for folder in ("results", "configs", "docs", "media", "checkpoints"):
        (stage / folder).symlink_to((root / folder).resolve(), target_is_directory=True)
    replay.release(stage, stage)
    explorer.build(stage, stage / "compare.html")
    names = ["index.html", "compare.html"]
    if showcase or include_diagnostics:
        from scripts import failure_page

        failure_page.build(stage, stage / "failure.html")
        names.append("failure.html")
    if showcase or include_timing:
        from scripts import choices, lab

        lab.build(stage, stage / "lab.html")
        folder = root / "results/choices"
        scenes = load(folder / "scenes.json")
        choices.verify_exclusions(root, folder)
        assert scenes == choices.manifest(root, folder, root / "media")
        choices.build(stage, scenes, stage / "choices.html")
        names += ["lab.html", "world.html", "choices.html"]
    if showcase:
        names.append("hard.html")
    if complete or (release is not None and "sector-film" in release):
        from scripts import sector_page

        sector_page.build(stage, stage / "sectors.html")
        names.append("sectors.html")
    if complete or (release is not None and "challenge-page" in release):
        from scripts import challenge

        challenge.build(stage, stage / "challenge.html")
        names.append("challenge.html")
    if release is not None:
        require_inventory(root, ".html", names)
        require_inventory(stage, ".html", names)
    assets = published(root)
    for name in names:
        path = root / name
        assert (stage / name).read_bytes() == path.read_bytes(), f"Rebuild {name}"
        doc = path.read_text()
        assert "__BASE__" not in doc and "__DATA__" not in doc
        parser = Links(assets)
        parser.feed(doc)
        parser.close()
    print("Verified", len(names), "offline pages, links and embedded data")


def disjoint(root, active=CORE | EXTENSIONS):
    """Require fresh 16-bit engine identities across the selected panels."""
    used = prior_engine_seeds(root)
    panels = {
        name: load(root / "results" / name / "split.json")
        for name in ("sprint", "efficiency", "transfer", "sectors", "free")
        if name in active
    }
    panels["branches"] = {
        "probe": load(root / "results/branches/selection.json")["seeds"]
    }
    for name in ("guarded", "tail"):
        if name in active:
            panels[name] = {
                "test": load(root / "results" / name / "manifest.json")["seeds"]
            }
    if "cup" in active:
        panels["cup"] = load(root / "results/cup/manifest.json")["split"]
    if "line-probe" in active:
        ids = load(root / "results/line-probe/frozen.json")["panel"]
        if "free" in panels:
            assert ids == panels["free"]["test"], "Expected the registered shared panel"
        else:
            panels["line-probe"] = {"test": ids}
    for study, splits in panels.items():
        for split, seeds in splits.items():
            inner = set(map(race_seed, seeds))
            assert len(inner) == len(seeds) and inner.isdisjoint(used), (study, split)
            used.update(inner)


def tables(folder, expected, dest):
    for name in expected:
        filename = name + ".csv"
        assert read(folder / filename) == read(dest / filename), folder / filename


def studies(root, dest, *, timing_only=False, release=None):
    """Recompute all tables from training manifests, raw races and branch data."""
    from scripts import (
        branches,
        held_analysis,
        held_controls,
        known_actions,
        sprint_agent,
        sprint_analysis,
        time_eval,
        transfer_eval,
    )

    active = CORE | EXTENSIONS if release is None else release
    reports = [("efficiency", time_eval.report, ["arms", "paired", "summary"])]
    if not timing_only:
        disjoint(root, active)
        reports.append(
            ("sprint", sprint_analysis.report, ["cells", "paired", "summary"])
        )
        if "transfer" in active:
            reports.append(
                ("transfer", transfer_eval.report, ["groups", "paired", "summary"])
            )
    for study, assemble, fields in reports:
        src = root / "results" / study
        target = dest / study
        target.mkdir(exist_ok=True)
        assemble(root, src, target)
        tables(src, fields, target)
        for tag, identifier in sprint_agent.PACKAGES[study]:
            fresh = dest / (tag + ".zip")
            sprint_agent.package(src, identifier, fresh)
            assert sha256(fresh) == sha256(root / "agents" / fresh.name), fresh.name
    timed = root / "results/efficiency"
    known_actions.verify(root, timed)
    source = root / "results/branches"
    spec = load(source / "selection.json")
    frozen = load(timed / "frozen.json")
    assert spec["actor"] == frozen["winners"]["world"]
    assert spec["actors_sha256"] == sha256(timed / "actors.npz")
    target = dest / "branches"
    branches.compute(root, source, target)
    tables(source, ["forecasts", "summary", "comparators"], target)
    held_controls.verify(root, root / "results/held-controls")
    held_analysis.verify(root, root / "results/held-finish")
    if timing_only:
        return

    from scripts import tail_analysis, train_tail

    results = root / "results"
    if "sectors" in active or (results / "solo.npz").exists():
        from scripts import solo_search

        solo_search.verify(results / "solo.npz")
    if "sectors" in active or (results / "sector-dev.csv").exists():
        from scripts import sector_sweep

        sector_sweep.check(read(results / "sector-dev.csv"))
    if "sectors" in active:
        from scripts import sector_agent, sector_analysis

        sector_analysis.verify(root, results / "sectors")
        for tag, kind in sector_agent.PACKAGES:
            fresh = dest / (tag + ".zip")
            sector_agent.package(root, kind, fresh)
            assert sha256(fresh) == sha256(root / "agents" / fresh.name), fresh.name
    if release is not None and "challenge" in active and "challenge-page" not in active:
        from scripts import challenge

        # With a page the same reconstruction runs inside challenge.build().
        rows, _ = challenge.verify_tree(root, results / "challenge")
        print(f"Verified {len(rows)} challenge plans (archive only, no challenge page)")
    if "turn" in active:
        from scripts import turn_probe

        turn_probe.verify(root, results / "turn")
    if "bend" in active:
        from scripts import bend

        bend.analyze(root, results / "bend", verify=True)
    if "line-probe" in active:
        from scripts import line_probe

        line_probe.evaluate(root, results / "line-probe")
    if "free" in active:
        from scripts import free_agent, free_analysis

        free_analysis.verify(root, results / "free")
        fresh = dest / "free-line.zip"
        free_agent.build(root, fresh)
        assert sha256(fresh) == sha256(root / "agents" / fresh.name), fresh.name
    if "guarded" in active:
        from scripts import guarded_analysis, train_guarded

        train_guarded.verify(root, results / "guarded")
        guarded_analysis.verify(root, results / "guarded")
    train_tail.verify(root, results / "tail")
    tail_analysis.verify(root, results / "tail")
    if "cup" in active:
        from scripts import cup

        cup.verify(root, results / "cup")
    print("Verified held-out panels and follow-up driver archives")


def diagnostics(root, source):
    """Use the selected five-checkpoint bundle without requiring timed test races."""
    from scripts import (
        fixed_errors,
        pace_factors,
        pace_swap,
        return_gap,
        world_directions,
        world_failure,
    )

    results = root / "results"
    forks = results / "world-forks"
    snapshots = results / "world-directions"
    world_failure.run(source, None, results / "world-failure", 0, verify=True)
    pace_swap.run(source, None, results / "pace-swap", 0, verify=True)
    pace_factors.run(source, None, results / "pace-factors", 0, verify=True)
    world_directions.run(root, forks, source, None, None, snapshots, verify=True)
    fixed_errors.run(root, snapshots, results / "fixed-errors", verify=True)
    return_gap.run(root, forks, snapshots, results / "return-gap", verify=True)
    print(
        "Verified world-37 interventions, gradient summaries and fixed-action replays"
    )


def sector_telemetry(rows, info, members):
    """Re-evaluate all eight recorded states and check each confirmed pass."""
    from scripts.sector_page import recording
    from src.sectors import FEATURES, STAGES, probabilities

    data = recording(rows, info)
    assert abs(float(rows[-1]["t"]) - info["finish_s"]) < 0.2
    assert info["win"] == int(info["rank"] == 1)
    assert info["passes"] == len(data["events"])
    assert abs(float(rows[-1]["metres"]) - info["progress_m"]) < 0.002
    assert info["late_passes"] == sum(e["ahead_s"] >= 5 for e in info["events"])
    for i, decision in enumerate(info["decisions"]):
        x = np.asarray(decision["state"], np.float32)
        assert x.shape == (FEATURES,) and np.isfinite(x).all()
        assert x[i] == 2.5 and np.count_nonzero(x[: len(STAGES)]) == 1
        p = np.mean([probabilities(x, m) for m in members], axis=0)
        np.testing.assert_allclose(p, decision["p"], rtol=2e-5, atol=2e-6)
        assert int(p.argmax()) == decision["option"]
    for event, points in zip(info["events"], data["events"], strict=True):
        start, end = points["ahead"], points["confirmed"]
        assert end - start >= info["fps"]
        assert event["rank"] == int(rows[end]["rank"])
        gaps = [
            float(r["s3"]) - float(r["s" + str(event["rival"])])
            for r in rows[start : end + 1]
        ]
        assert min(gaps) >= 0.499 and not any(
            int(r["rescue"]) for r in rows[start : end + 1]
        )
    controls = (
        "steer",
        "gas",
        "brake",
        "drift",
        "rescue",
        "nitro",
        "fire",
        "gate",
        "option",
    )
    for i in range(0, len(rows), 3):
        assert all(r[k] == rows[i][k] for r in rows[i + 1 : i + 3] for k in controls)


def film_timeline(root):
    """Rebuild all 14 shots, including scores and clocks, without encoding frames."""
    import json

    from scripts import story

    folder = root / "media"
    data = load(folder / "story.json")
    # --scene-id may select any published illustration. story.choices resolves
    # it against the scene catalog, never as a file path from the edit list.
    assert isinstance(data.get("scene_id"), str) and data["scene_id"]
    cuts = story.edit(root, scene_id=data["scene_id"], probe=False)
    assert len(cuts) == 14 and [c.name for c in cuts] == list(story.CAMERAS)
    assert all(
        not c.cam.dev and c.cam.path.parent == folder and c.cam.path.suffix == ".mp4"
        for c in cuts
    )
    expected = story.edit_list(cuts, story.source_hashes(cuts))
    assert expected["fps"] == 30 and expected["frames"] == 2460
    expected["output_sha256"] = sha256(folder / "story.mp4")
    assert data.get("output_sha256") == expected["output_sha256"], "story.mp4 changed"
    assert isinstance(data.get("cuts"), list) and len(data["cuts"]) == len(cuts)
    for saved, rebuilt in zip(data["cuts"], expected["cuts"], strict=True):
        assert saved == rebuilt, f"Rebuild story.json shot {rebuilt['shot']}"
    # JSON comparison also catches changed field types such as true vs 1.
    assert json.dumps(data, sort_keys=True) == json.dumps(expected, sort_keys=True), (
        "Rebuild story.json"
    )
    return {"steps": expected["frames"], "fps": expected["fps"]}
