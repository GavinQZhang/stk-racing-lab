"""Negative checks on the published telemetry and offline browsing contract."""

import copy
from pathlib import Path

import pytest

from scripts.analyze import read
from scripts.audit_release import Links, telemetry
from scripts.sprint_eval import load


def test_pass_requires_continuous_evidence_for_the_claimed_rival():
    raw = read(Path("media/full-race.csv"))
    meta = load(Path("media/full-race.json"))
    telemetry(raw, meta)
    event = meta["events"][0]
    t = event["ahead_s"] + 0.5
    i = min(range(len(raw)), key=lambda j: abs(float(raw[j]["t"]) - t))
    altered = raw.copy()
    altered[i] = dict(raw[i], **{"s" + str(event["rival"]): raw[i]["s3"]})
    with pytest.raises(AssertionError):
        telemetry(altered, meta)
    duplicate = copy.deepcopy(meta)
    duplicate["events"][1]["rival"] = event["rival"]
    with pytest.raises(AssertionError):
        telemetry(raw, duplicate)


def test_mismatched_finish_or_tactical_tick_is_rejected():
    raw = read(Path("media/benchmark.csv"))
    meta = load(Path("media/benchmark.json"))
    telemetry(raw, meta)
    with pytest.raises(AssertionError):
        telemetry(raw, dict(meta, rank=2))
    raw[21]["q0"] = str(float(raw[21]["q0"]) - 1)
    with pytest.raises(AssertionError):
        telemetry(raw, meta)


def test_site_assets_and_internal_links_are_portable():
    site = {"/index.html", "/media/clip.mp4"}
    Links(site).feed(
        '<a href="https://github.com/">Code</a><video src="media/clip.mp4"></video>'
        '<a href="index.html?t=3.2#controls">Jump</a>'
    )
    for broken in [
        '<video src="https://example.com/film.mp4">',
        '<script src="//example.com/index.js"></script>',
        '<a href="/home/test/index.html">File</a>',
        '<a href="agents/absent.zip" download>Driver</a>',
        '<video poster="../secret.jpg">',
    ]:
        with pytest.raises(AssertionError):
            Links(site).feed(broken)


def test_scope_requires_consistent_diagnostic_evidence(tmp_path, monkeypatch):
    from scripts import verify, world_failure

    source = verify.diagnostic_source
    compact = tmp_path / "results/diagnostic-source"
    timed = tmp_path / "results/efficiency"
    assert source(tmp_path) is None
    assert source(tmp_path, complete=True) == timed
    (tmp_path / "failure.html").touch()
    with pytest.raises(FileNotFoundError, match="diagnostic-source"):
        source(tmp_path)
    compact.mkdir(parents=True)
    assert source(tmp_path) == compact
    assert source(tmp_path, base_only=True) is None
    origins = {compact: "same", timed: "same"}
    monkeypatch.setattr(world_failure, "inputs", lambda path, actors: (origins[path],))
    assert source(tmp_path, complete=True) == compact
    origins[timed] = "changed"
    with pytest.raises(AssertionError):
        source(tmp_path, complete=True)


def test_verify_cli_selects_scopes_and_training_replay(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from scripts import train_sectors, verify

    monkeypatch.chdir(tmp_path)
    audit, replay = Mock(), Mock()
    monkeypatch.setattr(verify, "audit", audit)
    monkeypatch.setattr(train_sectors, "verify", replay)
    verify.main(["--decode"])
    audit.assert_called_once_with(True, False, base_only=False)
    verify.main(["--base-only"])
    audit.assert_called_with(False, False, base_only=True)
    replay.assert_not_called()

    for path in (
        "results/sprint/split.json",
        "results/sectors/baseline.csv",
        "configs/sectors.json",
    ):
        file = Path(path)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("{}")
    verify.main(["--complete", "--replay-training", "--decode"])
    audit.assert_called_with(True, True, base_only=False)
    replay.assert_called_once_with(Path("."), Path("results/sectors"), {})
    replay.reset_mock()
    verify.main(["--release", "--replay-training", "--decode"])
    audit.assert_called_with(True, release=True)
    replay.assert_called_once_with(Path("."), Path("results/sectors"), {})


@pytest.mark.parametrize(
    "args",
    [
        ["--base-only", "--complete"],
        ["--release", "--complete"],
        ["--release", "--base-only"],
        ["--release"],
        ["--complete"],
        ["--replay-training"],
        ["--base-only", "--replay-training"],
    ],
)
def test_verify_cli_never_silently_downgrades_requested_scope(
    tmp_path, monkeypatch, args
):
    from scripts import verify

    monkeypatch.chdir(tmp_path)
    if "--base-only" in args:
        marker = Path("results/sectors/baseline.csv")
        marker.parent.mkdir(parents=True)
        marker.touch()
    with pytest.raises(SystemExit) as exc:
        verify.main(args)
    assert exc.value.code == 2


def test_release_requires_its_core_and_detects_incomplete_extensions(tmp_path):
    from scripts.audit_release import release_studies

    core = {"efficiency", "sprint", "tail"}
    assert release_studies(tmp_path) == core
    results = tmp_path / "results"
    for name in ("challenge", "cup", "transfer"):
        (results / name).mkdir(parents=True)
    archive = core | {"challenge", "cup", "transfer"}
    assert release_studies(tmp_path) == archive
    (results / "sectors").mkdir()
    for name in (
        "challenge/plans.csv",
        "challenge/tree.npz",
        "solo.npz",
        "sectors/frozen.json",
        "sectors/actors.npz",
    ):
        (results / name).write_bytes(b"data")
    page = archive | {"sectors", "challenge-page"}
    assert release_studies(tmp_path) == page
    (tmp_path / "media").mkdir()
    (tmp_path / "media/sectors-stream.mp4").touch()
    assert release_studies(tmp_path) == page | {"sector-film"}


def test_release_only_accepts_driver_zips_with_a_rebuild(tmp_path):
    from scripts.audit_release import release_agents, release_studies
    from scripts.check_agents import PACKAGES

    folder = tmp_path / "agents"
    folder.mkdir()
    for name, (study, _, _) in PACKAGES.items():
        if study in {"main", "line", "sprint", "efficiency"}:
            (folder / name).touch()
    core = release_studies(tmp_path)
    release_agents(tmp_path, core)
    with pytest.raises(ValueError, match="missing .*adapt.zip"):
        release_agents(tmp_path, core | {"transfer"})
    (folder / "adapt.zip").touch()
    with pytest.raises(ValueError, match="unverified .*adapt.zip"):
        release_agents(tmp_path, core)
    release_agents(tmp_path, core | {"transfer"})


def test_release_rejects_cup_overlap_without_requiring_unpublished_panels(
    tmp_path, monkeypatch
):
    from scripts import audit_release

    panels = {
        "sprint/split.json": {"test": [40]},
        "efficiency/split.json": {"screen": [41]},
        "branches/selection.json": {"seeds": [42]},
        "tail/manifest.json": {"seeds": [43]},
        "cup/manifest.json": {"split": {"qualify": [44], "test": [45]}},
    }
    monkeypatch.setattr(audit_release, "prior_engine_seeds", lambda root: set())
    monkeypatch.setattr(
        audit_release,
        "load",
        lambda file: panels[str(file.relative_to(tmp_path / "results"))],
    )
    active = audit_release.CORE | {"cup"}
    audit_release.disjoint(tmp_path, active)
    panels["cup/manifest.json"]["split"]["test"] = [43]
    with pytest.raises(AssertionError, match="cup"):
        audit_release.disjoint(tmp_path, active)


def test_diagnostic_suite_is_offline_and_uses_only_released_inputs(
    tmp_path, monkeypatch
):
    from unittest.mock import Mock

    from scripts import audit_release

    results = tmp_path / "results"
    source = results / "diagnostic-source"
    forks = results / "world-forks"
    snapshots = results / "world-directions"
    checks = {
        "world_failure": (source, None, results / "world-failure", 0),
        "pace_swap": (source, None, results / "pace-swap", 0),
        "pace_factors": (source, None, results / "pace-factors", 0),
        "world_directions": (tmp_path, forks, source, None, None, snapshots),
        "fixed_errors": (tmp_path, snapshots, results / "fixed-errors"),
        "return_gap": (tmp_path, forks, snapshots, results / "return-gap"),
    }
    calls = {name: Mock() for name in checks}
    for name, mock in calls.items():
        monkeypatch.setattr(f"scripts.{name}.run", mock)
    audit_release.diagnostics(tmp_path, source)
    for name, args in checks.items():
        calls[name].assert_called_once_with(*args, verify=True)


def test_diagnostic_page_must_match_its_rebuild(tmp_path, monkeypatch):
    from scripts import audit_release, failure_page

    def render(stage, dest):
        dest.write_text('<a href="index.html">Home</a>')

    monkeypatch.setattr(
        audit_release.replay,
        "release",
        lambda stage, dest: render(stage, dest / "index.html"),
    )
    monkeypatch.setattr(audit_release.explorer, "build", render)
    monkeypatch.setattr(failure_page, "build", render)
    for name in ("index.html", "compare.html"):
        render(tmp_path, tmp_path / name)
    (tmp_path / "failure.html").write_text("stale")
    out = tmp_path / "rebuild"
    out.mkdir()
    with pytest.raises(AssertionError, match="Rebuild failure.html"):
        audit_release.pages(tmp_path, out, False, include_diagnostics=True)
