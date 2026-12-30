"""Enumerate a reserved race and compile a self-contained strategy challenge."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
from itertools import islice, pairwise, product
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np

from scripts.plan_race import sample
from scripts.replay import sector_ready
from src.isolation import isolated
from src.race import race_seed
from src.sectors import (
    FEATURES,
    GATE_NAMES,
    OPTION_NAMES,
    STAGES,
    load_profiles,
    probabilities,
)

DEPTH = len(STAGES)
PLANS = 3**DEPTH
INTERNAL = (PLANS - 1) // 2
TOTAL = INTERNAL + PLANS
CHUNK = 27
# Samples remain float32 in the public tree. Only browser playback is quantized.
SCALE = [200, 10, 1, 10, 100, 1, 1] + [100] * 8 + [10000]


def paths():
    return ("".join(x) for x in product("012", repeat=DEPTH))


def nodes(code):
    n = 0
    yield n
    for digit in code:
        n = 3 * n + 1 + int(digit)
        yield n


def parts(row, motion, cuts, states, seed):
    from scripts.sector_eval import validate

    validate(dict(method="plan", **row), ("plan", seed), row["plan"])
    if not (
        row["options"] == row["plan"]
        and len(row["plan"]) == DEPTH
        and states.shape == (DEPTH, FEATURES)
        and states.dtype == np.float32
        and motion.ndim == 2
        and motion.shape[1] == 16
        and motion.dtype == np.float32
        and cuts.shape == (DEPTH + 2,)
        and cuts.dtype == np.int32
        and cuts[0] == 0
        and cuts[-1] == len(motion)
        and np.all(np.diff(cuts) > 0)
        and np.isfinite(motion).all()
        and np.isfinite(states).all()
    ):
        raise ValueError("Missing or inconsistent race data")
    t = motion[:, 0]
    flags = motion[:, 5]
    if not (np.all((flags >= 0) & (flags < 64)) and np.all(flags == np.floor(flags))):
        raise ValueError("Invalid action flags")
    flags = flags.astype(np.int32)
    if not (
        0 < t[0] < 0.2
        and np.allclose(np.diff(t), 0.1, atol=2e-5)
        and motion[0, 2] == 4
        and np.isin(motion[:, 2], (1, 2, 3, 4)).all()
        and motion[-1, 6] == int(row["passes"])
        and round(np.count_nonzero(flags & 32) / len(motion), 6)
        == float(row["offroad"])
        and np.count_nonzero(np.diff(flags & 16, prepend=0) > 0) == int(row["rescues"])
    ):
        raise ValueError("Unexpected race clock or scoring")
    if int(row["finished"]) and (
        motion[-1, 2] != int(row["rank"])
        or abs(float(t[-1]) - float(row["finish_s"])) > 0.2
    ):
        raise ValueError("Finish does not match the captured motion")
    if not np.array_equal(states[:, :DEPTH], np.eye(DEPTH) * 2.5):
        raise ValueError("Incorrect gate order")
    for i, gate in enumerate(STAGES):
        if not (
            motion[cuts[i + 1] - 1, 3] >= gate
            and motion[: cuts[i + 1] - 1, 3].max(initial=0) < gate
        ):
            raise ValueError(f"Incorrect boundary at gate {i + 1}")
    # Multiple rivals can be confirmed on the same frame.
    confirmed = np.zeros(len(motion), np.int32)
    previous = 0
    for e in json.loads(row["events"]):
        j = int(np.argmin(np.abs(t - e["confirmed_s"])))
        if not (
            e["rival"] in range(3)
            and j >= previous
            and abs(float(t[j]) - e["confirmed_s"]) < 0.0006
            and np.min(np.abs(t - e["ahead_s"])) < 0.0006
            and motion[j, 2] == e["rank"]
        ):
            raise ValueError("Pass differs from captured evidence")
        confirmed[j] += 1
        previous = j
    if not np.array_equal(confirmed.cumsum(), motion[:, 6]):
        raise ValueError("Pass counts differ from captured evidence")
    return [motion[a:b] for a, b in pairwise(cuts)]


def signature(motion, cuts, states):
    digest = hashlib.sha256()
    for array, dtype in ((motion, "<f4"), (cuts, "<i4"), (states, "<f4")):
        digest.update(np.asarray(array, dtype=dtype).tobytes())
    return digest.hexdigest()


def assemble(items, seed):
    """Collapse ONLY identical prefixes. Each complete response is still auditable."""
    clips = [None] * TOTAL
    inputs = [None] * INTERNAL
    rows = []
    geometry = None
    for code, (row, motion, cuts, states, track) in zip(paths(), items, strict=True):
        if row["plan"] != code:
            raise ValueError(f"Expected plan {code}")
        if geometry is None:
            geometry = track
        if track.shape != (115, 4) or not np.array_equal(track, geometry):
            raise ValueError("Unexpected track geometry")
        segments = parts(row, motion, cuts, states, seed)
        for i, (node, segment) in enumerate(zip(nodes(code), segments, strict=True)):
            if clips[node] is None:
                clips[node] = segment.copy()
                if node < INTERNAL:
                    inputs[node] = states[i].copy()
            elif not np.array_equal(segment, clips[node]) or (
                node < INTERNAL and not np.array_equal(states[i], inputs[node])
            ):
                raise ValueError(
                    f"Cannot splice different histories at {code}, prefix length {i}"
                )
        rows.append(dict(**row, trace_sha256=signature(motion, cuts, states)))
    return rows, {
        "motion": np.concatenate(clips),
        "lengths": np.array(list(map(len, clips)), np.int32),
        "track": geometry,
        "states": np.stack(inputs),
        "seed": seed,
    }


def record_chunk(path, data, seed):
    for row, motion, cuts, states, track in data:
        parts(row, motion, cuts, states, seed)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            rows=json.dumps([x[0] for x in data], allow_nan=False),
            motion=np.concatenate([x[1] for x in data]),
            cuts=np.stack([x[2] for x in data]),
            states=np.stack([x[3] for x in data]),
            track=data[0][4],
        )
    if not all(np.array_equal(data[0][4], d[4]) for d in data):
        raise ValueError("Track data changed during the batch")
    tmp.replace(path)


def unpack(files):
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            motion, cuts, states, track = (
                z[k] for k in ("motion", "cuts", "states", "track")
            )
            rows = json.loads(z["rows"].item())
        offset = 0
        for row, c, x in zip(rows, cuts, states, strict=True):
            yield row, motion[offset : offset + c[-1]], c, x, track
            offset += c[-1]
        if offset != len(motion):
            raise ValueError("Incomplete race batch")


def settings(root):
    from scripts.freeze import sha256
    from scripts.sector_eval import split_ids
    from scripts.sprint_eval import load

    seed = split_ids(root, load(root / "configs/sectors.json"))["camera"][0]
    return {
        "seed": seed,
        "engine": race_seed(seed),
        "difficulty": 2,
        "track": "lighthouse",
        "plans": PLANS,
        "hz": 10,
        "gates": list(STAGES),
        "profiles_sha256": sha256(root / "results/solo.npz"),
    }


def collect(root, cache, workers):
    from scripts.sprint_eval import save_once

    spec = settings(root)
    cache.mkdir(exist_ok=True, parents=True)
    save_once(cache / "settings.json", spec)
    seed = spec["seed"]
    files = [cache / f"batch-{i:03d}.npz" for i in range(PLANS // CHUNK)]
    codes = list(paths())
    missing = [
        (p, codes[i * CHUNK : (i + 1) * CHUNK])
        for i, p in enumerate(files)
        if not p.exists()
    ]
    if missing:
        profiles = load_profiles(root / "results/solo.npz")
        jobs = ((profiles, seed, code) for _, group in missing for code in group)
        stream = isolated(sample, jobs, workers)
        for i, (path, group) in enumerate(missing, 1):
            data = list(islice(stream, CHUNK))
            if [x[0]["plan"] for x in data] != group:
                raise ValueError("Unexpected Plan")
            record_chunk(path, data, seed)
            done = PLANS - (len(missing) - i) * CHUNK
            print("Challenge", done, "/", PLANS, group[0], group[-1], flush=True)
        if next(stream, None) is not None:
            raise ValueError("Unexpected extra race")
    return assemble(unpack(files), seed)


def export(root, cache, out, workers):
    from scripts.analyze import write
    from scripts.freeze import sha256

    rows, data = collect(root, cache, workers)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as folder:
        stage = Path(folder)
        write(stage / "plans.csv", rows)
        np.savez_compressed(stage / "tree.npz", **data)
        verify_tree(root, stage)
        for p in stage.iterdir():
            dest = out / p.name
            if (
                dest.exists() and sha256(dest) != sha256(p)
            ) or p.stat().st_size >= 24000000:
                raise ValueError(f"Review existing or large file {p.name}")
        for p in stage.iterdir():
            p.replace(out / p.name)
    print(
        "Verified",
        len(rows),
        "plans",
        len(data["motion"]),
        "frames after prefix sharing",
        flush=True,
    )


def verify_tree(root, folder):
    """Rebuild all full races and compare digests with the pre-merge records."""
    from scripts.analyze import read

    rows = read(folder / "plans.csv")
    with np.load(folder / "tree.npz", allow_pickle=False) as z:
        data = dict(z)
    lengths = data["lengths"]
    seed = settings(root)["seed"]
    motion = data["motion"]
    if not (
        int(data["seed"]) == seed
        and lengths.shape == (TOTAL,)
        and (lengths > 0).all()
        and lengths.dtype == np.int32
        and lengths.sum() == len(motion)
        and data["states"].shape == (INTERNAL, FEATURES)
        and data["track"].shape == (115, 4)
        and np.isfinite(data["track"]).all()
        and np.all(np.diff(data["track"][:, 0]) > 0)
    ):
        raise ValueError("Invalid challenge archive")
    offsets = np.r_[0, np.cumsum(lengths)]
    for code, row in zip(paths(), rows, strict=True):
        ids = list(nodes(code))
        race = np.concatenate([motion[offsets[i] : offsets[i + 1]] for i in ids])
        cuts = np.r_[0, np.cumsum(lengths[ids])].astype(np.int32)
        states = data["states"][ids[:-1]]
        if row["plan"] != code or signature(race, cuts, states) != row["trace_sha256"]:
            raise ValueError(f"Reconstruction error on {code}")
        parts(row, race, cuts, states, seed)
    return rows, data


def scores(states, members):
    p = np.stack(
        [np.mean([probabilities(x, m) for m in members], axis=0) for x in states]
    )
    if not (
        p.shape == (INTERNAL, 3)
        and np.all((p >= 0) & (p <= 1))
        and np.allclose(p.sum(1), 1)
    ):
        raise ValueError("Invalid option probabilities")
    node = 0
    greedy = ""
    for _ in STAGES:
        action = int(p[node].argmax())
        greedy += str(action)
        node = node * 3 + 1 + action
    rounded = p.astype(float).round(8)
    if np.array_equal(p.argmax(1), rounded.argmax(1)):
        p = rounded
    return p.tolist(), greedy


def pack_motion(frames):
    fixed = np.rint(frames * np.array(SCALE, np.float64))
    if not np.isfinite(fixed).all() or np.max(abs(fixed)) > 32767:
        raise ValueError("Cannot encode a frame without overflow")
    raw = fixed.astype("<i2").tobytes()
    return base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode(
        "ascii"
    )


def rematch(root, folder):
    """Check the browser autopilot against one fresh live policy-driven race."""
    from scripts.plan_race import greedy
    from scripts.sector_agent import selected

    rows, data = verify_tree(root, folder)
    name, mode, members, profiles = selected(root)
    _, plan = scores(data["states"], members)
    seed = int(data["seed"])
    assert mode == "context"
    (actual,) = isolated(greedy, [(profiles, seed, members)], 1)
    row, motion, cuts, states, track = actual
    parts(row, motion, cuts, states, seed)
    row["trace_sha256"] = signature(motion, cuts, states)
    expected = rows[int(plan, 3)]
    if {
        k: "" if v is None else str(v) for k, v in row.items()
    } != expected or not np.array_equal(data["track"], track):
        raise ValueError(f"Live {name} race differs from the cached {plan} branch")
    return row


def build(root, dest):
    from scripts.sector_agent import selected
    from scripts.sector_page import GATES_ZH, OPTIONS_ZH

    rows, data = verify_tree(root, root / "results/challenge")
    spec = settings(root)
    name, mode, members, _ = selected(root)
    if mode != "context":
        raise ValueError("Expected the contextual PPO policy")
    p, greedy = scores(data["states"], members)
    gates = [
        {
            "m": d,
            "name": [GATES_ZH[i], GATE_NAMES[i]],
            "opts": list(zip(OPTIONS_ZH[i], OPTION_NAMES[i], strict=True)),
        }
        for i, d in enumerate(STAGES)
    ]
    payload = {
        "seed": spec["seed"],
        "engine": spec["engine"],
        "method": name,
        "hz": spec["hz"],
        "track": data["track"].astype(float).round(5).tolist(),
        "gates": gates,
        "lengths": data["lengths"].tolist(),
        "scale": SCALE,
        "blob": pack_motion(data["motion"]),
        "proba": p,
        "greedy": greedy,
        "results": [
            [
                int(r["rank"]),
                float(r["finish_s"]) if r["finish_s"] else None,
                int(r["passes"]),
                float(r["offroad"]),
                int(r["rescues"]),
            ]
            for r in rows
        ],
    }
    page = (root / "docs/challenge.template.html").read_text()
    sector = scores_link = ""
    if sector_ready(root):
        sector = '<a data-local href="__BASE__sectors.html" data-t="八次决策|Eight decisions"></a>'
        scores_link = '<a data-local href="__BASE__sectors.html" data-t="查看独立测试结果 ↗|See the independent evaluation ↗"></a>'
    page = page.replace("__SECTOR_LINK__", sector).replace("__TEST_LINK__", scores_link)
    js = (root / "docs/track.js").read_text()
    if (
        page.count("__TRACK_JS__") != 1
        or page.count("__RACE_JSON__") != 1
        or "</script" in js.lower()
    ):
        raise ValueError("Unexpected script markers")
    base = os.path.relpath(root, dest.parent)
    packed = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    page = page.replace("__BASE__", "" if base == "." else quote(base) + "/")
    page = page.replace("__TRACK_JS__", js).replace(
        "__RACE_JSON__", packed.replace("<", "\\u003c")
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    if len(page.encode()) > 24000000:
        raise ValueError("Challenge exceeds the upload limit")
    dest.write_text(page)
    print(dest, greedy, rows[int(greedy, 3)]["rank"], len(page.encode()), "bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dest", type=Path, default=Path("challenge.html"))
    parser.add_argument("--cache", type=Path, default=Path("runs/plan-races"))
    parser.add_argument("--workers", type=int, default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--collect", type=Path, metavar="OUTPUT")
    group.add_argument("--verify", type=Path, metavar="DATA")
    group.add_argument("--rematch", type=Path, metavar="DATA")
    args = parser.parse_args()
    if args.collect:
        export(args.root, args.cache, args.collect, args.workers)
    elif args.rematch:
        print(rematch(args.root, args.rematch))
    elif args.verify:
        verify_tree(args.root, args.verify)
        print("Verified all", PLANS, "race histories")
    else:
        build(args.root, args.dest)


if __name__ == "__main__":
    main()
