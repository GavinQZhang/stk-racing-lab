"""Offline challenge compilation and validation with synthetic race histories."""

import base64
import gzip
import json

import numpy as np
import pytest

from scripts import challenge as c
from scripts import sector_eval
from scripts.analyze import read, write
from src.race import race_seed

SEED = 127


def race(code):
    """The first clip is shared. Each choice adds one, two or three frames."""
    choices = list(map(int, code))
    cuts = np.cumsum([0, 3, *(1 + a for a in choices)], dtype=np.int32)
    n = int(cuts[-1])
    motion = np.zeros((n, 16), np.float32)
    motion[:, 0] = np.arange(1, n + 1) / 10
    motion[:, 2] = 4
    motion[-1, 2] = rank = 4 - choices[-1]
    motion[cuts[1:-1] - 1, 3] = c.STAGES
    states = np.zeros((c.DEPTH, c.FEATURES), np.float32)
    states[:, : c.DEPTH] = 2.5 * np.eye(c.DEPTH)
    states[1:, 8] = choices[:-1]
    track = np.zeros((115, 4), np.float32)
    track[:, 0] = np.arange(len(track)) * 7
    track[:, 3] = 10
    row = {
        "plan": code,
        "options": code,
        "seed": SEED,
        "engine_seed": race_seed(SEED),
        "difficulty": 2,
        "start": 4,
        "steps": n + 19,
        "finished": 1,
        "truncated": 0,
        "rank": rank,
        "win": 0,
        "finish_s": n / 10,
        "offroad": 0,
        "rescues": 0,
        "passes": 0,
        "late_passes": 0,
        "events": "[]",
        "reward": 0,
        "env_return": 0,
        "max_progress_m": 880,
        "progress_m": 880,
    }
    return row, motion, cuts, states, track


@pytest.fixture
def small_tree(monkeypatch):
    """Exercise the full archive format with nine races and four decision states."""
    monkeypatch.setattr(c, "STAGES", c.STAGES[:2])
    # The race validator must use the same two gates as this synthetic course.
    monkeypatch.setattr(sector_eval, "STAGES", c.STAGES)
    monkeypatch.setattr(c, "DEPTH", 2)
    monkeypatch.setattr(c, "PLANS", 9)
    monkeypatch.setattr(c, "INTERNAL", 4)
    monkeypatch.setattr(c, "TOTAL", 13)
    monkeypatch.setattr(c, "CHUNK", 3)
    monkeypatch.setattr(
        c, "settings", lambda _: {"seed": SEED, "engine": race_seed(SEED), "hz": 10}
    )


def test_base_three_result_order_and_leaf_indices():
    assert len(list(c.paths())) == c.PLANS == 6561
    for i, code in enumerate(c.paths()):
        ids = list(c.nodes(code))
        assert len(code) == 8 and int(code, 3) == i
        assert ids[0] == 0 and ids[-1] == c.INTERNAL + i
    assert list(c.nodes("201")) == [0, 3, 10, 32]


def test_browser_codec_signed_little_endian_and_quantization():
    frame = [0.075, 90.14, 4, 72.08, 1.25, 33, 2, -1.23, 2, 3, -4, 5, 6, 7, 8, -0.1234]
    frames = np.asarray([frame, frame], np.float32)
    frames[1, 7] = 327.67
    encoded = c.pack_motion(frames)
    assert encoded == c.pack_motion(frames)
    raw = gzip.decompress(base64.b64decode(encoded, validate=True))
    fixed = np.frombuffer(raw, "<i2").reshape(2, 16)
    np.testing.assert_array_equal(
        fixed[0],
        [15, 901, 4, 721, 125, 33, 2, -123, 200, 300, -400, 500, 600, 700, 800, -1234],
    )
    assert fixed[1, 7] == 32767
    assert np.all(np.abs(fixed / c.SCALE - frames) <= 0.5 / np.asarray(c.SCALE))


@pytest.mark.parametrize("value", [327.68, -327.68, np.nan, np.inf])
def test_codec_rejects_unrepresentable_positions(value):
    frames = np.zeros((1, 16), np.float32)
    frames[0, 7] = value
    with pytest.raises(ValueError, match="overflow"):
        c.pack_motion(frames)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("offroad", -1),
        ("offroad", 0.25),
        ("rescues", -1),
        ("rescues", 1),
        ("finish_s", "nan"),
        ("finish_s", 5),
        ("rank", 2),
        ("truncated", 1),
        ("options", "00000001"),
        ("difficulty", 1),
        ("engine_seed", 0),
    ],
)
def test_inconsistent_scores_and_plan(key, value):
    row, motion, cuts, states, _ = race("00000000")
    row[key] = value
    with pytest.raises(ValueError):
        c.parts(row, motion, cuts, states, SEED)


@pytest.mark.parametrize(
    ("field", "index", "value"),
    [
        ("motion", (1, 0), 0.21),
        ("motion", (2, 7), np.nan),
        ("motion", (1, 3), 72),
        ("motion", (4, 2), 5),
        ("motion", (0, 5), 64),
        ("motion", (0, 5), 1.5),
        ("cuts", 1, 2),
        ("cuts", 2, 3),
        ("states", (1, 0), 2.5),
    ],
)
def test_reject_bad_clock_crossing_flags_and_state(field, index, value):
    row, motion, cuts, states, _ = race("00000000")
    {"motion": motion, "cuts": cuts, "states": states}[field][index] = value
    with pytest.raises(ValueError):
        c.parts(row, motion, cuts, states, SEED)


def test_simultaneous_passes_and_rescue_edges_use_whole_history():
    row, motion, cuts, states, _ = race("22000002")
    events = [
        {"rival": r, "ahead_s": 0.2, "confirmed_s": 1.2, "rank": 2} for r in (0, 1)
    ]
    row.update(
        passes=2,
        events=json.dumps(events),
        rescues=2,
        offroad=round(2 / len(motion), 6),
    )
    motion[1:, 2] = 2
    motion[11:, 6] = 2
    motion[12:16, 5] = [48, 16, 0, 48]
    clips = c.parts(row, motion, cuts, states, SEED)
    np.testing.assert_array_equal(np.concatenate(clips), motion)
    motion[4, 6] = 1  # A transient phantom pass leaves the final total unchanged.
    with pytest.raises(ValueError, match="Pass"):
        c.parts(row, motion, cuts, states, SEED)


@pytest.mark.parametrize("field", ["motion", "states"])
def test_cannot_share_similar_but_distinct_prefixes(small_tree, field):
    a, b = race("00"), race("01")
    if field == "motion":
        b[1][3, 7] = 0.00001  # Same browser pixel, different original frame.
    else:
        b[3][1, 8] = 0.00001
    with pytest.raises(ValueError, match="01, prefix length 1"):
        c.assemble([a, b], SEED)


def test_missing_reordered_and_mixed_track_records(small_tree):
    a, b = race("00"), race("01")
    with pytest.raises(ValueError, match="Expected plan 00"):
        c.assemble([b, a], SEED)
    with pytest.raises(ValueError):
        c.assemble([a], SEED)
    b[4][2, 1] += 1
    with pytest.raises(ValueError, match="track geometry"):
        c.assemble([a, b], SEED)


@pytest.fixture
def archive(tmp_path, small_tree, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    codes = list(c.paths())
    for i in range(3):
        group = [race(code) for code in codes[3 * i : 3 * i + 3]]
        c.record_chunk(cache / f"batch-{i:03d}.npz", group, SEED)
    monkeypatch.setattr(c, "isolated", lambda *_: pytest.fail("unexpected worker"))
    folder = tmp_path / "results" / "challenge"
    c.export(tmp_path, cache, folder, 0)
    return folder


def test_cache_reuse_and_lossless_prefix_sharing(tmp_path, archive):
    rows, data = c.verify_tree(tmp_path, archive)
    assert [r["plan"] for r in rows] == list(c.paths())
    np.testing.assert_array_equal(data["lengths"], [3, 1, 2, 3] + [1, 2, 3] * 3)
    clips = np.split(data["motion"], np.cumsum(data["lengths"])[:-1])
    for i, row in enumerate(rows):
        _, motion, cuts, states, _ = race(row["plan"])
        branch = 1 + i // 3
        recovered = np.concatenate([clips[0], clips[branch], clips[4 + i]])
        np.testing.assert_array_equal(recovered, motion)
        np.testing.assert_array_equal(data["states"][[0, branch]], states)
        assert row["trace_sha256"] == c.signature(motion, cuts, states)


@pytest.mark.parametrize(
    ("key", "index", "reason"),
    [
        ("motion", (-1, 7), "Reconstruction error on 22"),
        ("states", (3, 8), "Reconstruction error on 20"),
        ("lengths", 1, "Invalid challenge archive"),
        ("seed", (), "Invalid challenge archive"),
    ],
)
def test_modified_archive_data_fails_verification(
    tmp_path, archive, key, index, reason
):
    path = archive / "tree.npz"
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    data[key][index] += 1
    np.savez(path, **data)
    with pytest.raises(ValueError, match=reason):
        c.verify_tree(tmp_path, archive)


def test_swapped_csv_rows_fail_even_with_valid_hashes(tmp_path, archive):
    path = archive / "plans.csv"
    rows = read(path)
    rows[2], rows[3] = rows[3], rows[2]
    write(path, rows)
    with pytest.raises(ValueError, match="Reconstruction error on 02"):
        c.verify_tree(tmp_path, archive)


def test_offline_build_embeds_ordered_scores_and_safe_payload(
    tmp_path, archive, monkeypatch
):
    from scripts import sector_agent

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "challenge.template.html").write_text(
        "__BASE__index.html\n__TRACK_JS__\n__RACE_JSON__"
    )
    (docs / "track.js").write_text("const track = true;")
    label = "context-</script>测试"
    monkeypatch.setattr(
        sector_agent, "selected", lambda _: (label, "context", [None], None)
    )
    monkeypatch.setattr(c, "probabilities", lambda *_: [0.1, 0.2, 0.7])
    dest = tmp_path / "preview" / "challenge.html"
    c.build(tmp_path, dest)
    link, script, raw = dest.read_text().splitlines()
    assert link == "../index.html" and script == "const track = true;"
    assert "<" not in raw
    data = json.loads(raw)
    assert data["method"] == label and data["greedy"] == "22"
    assert [r[0] for r in data["results"]] == [4, 3, 2] * 3
    assert [g["m"] for g in data["gates"]] == list(c.STAGES)
    with np.load(archive / "tree.npz", allow_pickle=False) as z:
        assert data["blob"] == c.pack_motion(z["motion"])
        assert data["lengths"] == z["lengths"].tolist()


def test_policy_vote_keeps_near_tie_and_follows_selected_branch(
    small_tree, monkeypatch
):
    monkeypatch.setattr(c, "probabilities", lambda i, m: m[i])
    a = [[0.5 - 2e-9, 0.5 + 2e-9, 0], [1, 0, 0], [0.6, 0, 0.4], [1, 0, 0]]
    b = [[0.5, 0.5, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0]]
    p, greedy = c.scores(range(4), [a, b])
    assert greedy == "12"
    assert p[0][1] > p[0][0]
    np.testing.assert_allclose(p[2], [0.3, 0, 0.7])


@pytest.mark.parametrize(
    "p", [[0.7, -0.2, 0.5], [0.4, 0.4, 0.4], [np.nan, 1, 0], [0.3, 0.7]]
)
def test_invalid_probabilities_rejected(small_tree, monkeypatch, p):
    monkeypatch.setattr(c, "probabilities", lambda *_: p)
    with pytest.raises(ValueError, match="probabilities"):
        c.scores(range(4), [None])
