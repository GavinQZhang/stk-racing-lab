"""Bind released race footage to one recording, independent of other seed runs.

The camera table ranks headless candidates. Optional offscreen previews are
separate runs. Only the released take's frame trace establishes its lead changes.
Private source hashes let owners recheck the originals when available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from scripts.analyze import read
from scripts.film import priority
from scripts.sprint_eval import load
from scripts.story import inspect_video
from src.race import race_seed

STUDIES = {
    "world": ("efficiency", "world"),
    "hard": ("sprint", "2"),
    "sectors": ("sectors", "context"),
}
ASSETS = (".json", ".csv", ".mp4", "-stream.mp4", "-cover.jpg")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def outcome(row, method):
    """Parse the common fields of scout, preview and play records."""
    require(
        row["method"] == method
        and int(row["difficulty"]) == 2
        and int(row["start"]) == 4,
        "Unexpected driver, difficulty or starting rank",
    )
    seed = int(row["seed"])
    result = {
        k: int(row[k]) for k in ("seed", "engine_seed", "steps", "rank", "passes")
    }
    finish = float(row["finish_s"]) if row["finish_s"] not in (None, "") else None
    require(
        result["engine_seed"] == race_seed(seed)
        and 0 < result["steps"] <= 4500
        and 0 <= result["passes"] <= 3
        and int(row["finished"]) == int(finish is not None)
        and int(row["truncated"]) == int(finish is None)
        and int(row["win"]) == int(result["rank"] == 1)
        and (
            0 < finish < math.inf and 1 <= result["rank"] <= 4
            if finish is not None
            else result["rank"] == 5
        ),
        f"Invalid race result for seed {seed}",
    )
    return dict(result, finish_s=finish)


def last_lead(rows, result):
    """Last transition into P1 by zero-based frame and engine race clock.

    The interpolated finish time can precede the last simulation tick. The
    signed difference is time until this kart finishes, never a victory margin.
    """
    require(len(rows) == result["steps"], "Frame count differs from the recording")
    previous, clock, lead = 4, 0.0, None
    for i, row in enumerate(rows):
        rank, t = int(row["rank"]), float(row["t"])
        require(
            int(row["frame"]) == i
            and 1 <= rank <= 4
            and (i != 0 or rank == 4)
            and clock <= t < math.inf,
            f"Invalid frame, clock or rank at frame {i}",
        )
        if rank == 1 and previous != 1:
            finish = result["finish_s"]
            lead = {
                "frame": i,
                "race_s": t,
                "to_finish_s": round(finish - t, 4) if finish is not None else None,
                "retake": lead is not None,
            }
        previous, clock = rank, t
    if result["finish_s"] is not None:
        require(
            previous == result["rank"] and abs(clock - result["finish_s"]) < 0.2,
            "Recording and trace disagree at the finish",
        )
    require(int(rows[-1]["passes"]) == result["passes"], "Pass count mismatch")
    return lead


def recording(stem, method):
    meta = load(stem.with_suffix(".json"))
    require(
        meta["fps"] == 30 and meta["action_scores"] == "probabilities",
        "Expected a 30 Hz recording of a categorical policy",
    )
    result = outcome(meta, method)
    trace = read(stem.with_suffix(".csv"))
    return dict(result, last_lead=last_lead(trace, result))


def scout(path, method):
    rows = sorted(read(path), key=priority, reverse=True)
    ranks = {outcome(r, method)["seed"]: i for i, r in enumerate(rows, 1)}
    require(rows and len(ranks) == len(rows), "Missing or duplicate scout seeds")
    return ranks


def assemble(kind, camera, media, attempts, previews):
    """Recompute all public evidence without reading private files or filenames."""
    require(attempts, "Supply the actual recording order")
    stem = media / kind
    method = load(stem.with_suffix(".json"))["method"]
    published = recording(stem, method)
    assets = {kind + ext: digest(media / (kind + ext)) for ext in ASSETS}
    ranks = scout(camera, method)
    seeds = [r["seed"] for r in attempts]
    require(
        len(set(seeds)) == len(seeds) and set(seeds) <= ranks.keys(),
        "Repeated or unlisted recording seed",
    )
    require(published["seed"] in seeds, "Selected recording is absent")
    for item in attempts:
        hashes = item["source_sha256"]
        require(
            hashes.keys() == {"json", "csv", "mp4"}
            and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values())
            and item["scout_order"] == ranks[item["seed"]],
            "Invalid source metadata or scout order",
        )
    index = seeds.index(published["seed"])
    chosen = attempts[index]
    require(
        all(
            chosen["source_sha256"][ext] == assets[f"{kind}.{ext}"]
            for ext in ("json", "csv")
        )
        and all(chosen[k] == v for k, v in published.items()),
        "Released telemetry differs from the selected take",
    )
    if previews is not None:
        runs = previews["runs"]
        ids = [r["seed"] for r in runs]
        require(
            re.fullmatch("[0-9a-f]{64}", previews["csv_sha256"])
            and runs
            and len(set(ids)) == len(ids)
            and set(ids) <= ranks.keys()
            and all(r["engine_seed"] == race_seed(r["seed"]) for r in runs),
            "Invalid offscreen preview seeds",
        )
    # The checksum detects edits to the private-source summaries. Only the
    # selected JSON, CSV and published encodes are independently available.
    records = {"attempts": attempts, "previews": previews}
    return dict(
        kind=kind,
        method=method,
        difficulty=2,
        fps=30,
        scout={"count": len(ranks), "camera_sha256": digest(camera)},
        **records,
        records_sha256=hashlib.sha256(canonical(records).encode()).hexdigest(),
        selected=dict(attempt=index + 1, **published, assets_sha256=assets),
    )


def build(kind, source, attempts, camera, previews=None, media=None):
    """Read originals only when preparing a new release."""
    media = media or camera
    table = camera / "camera.csv"
    method = load(media / f"{kind}.json")["method"]
    ranks = scout(table, method)
    takes = []
    for seed in attempts:
        stem = source / f"{kind}-{seed}"
        item = recording(stem, method)
        require(item["seed"] == seed and seed in ranks, "Wrong recording seed")
        inspect_video(stem.with_suffix(".mp4"), (1600, 900), item["steps"], 30)
        hashes = {
            ext: digest(stem.with_suffix("." + ext)) for ext in ("json", "csv", "mp4")
        }
        takes.append(dict(item, scout_order=ranks[seed], source_sha256=hashes))
    separate = None
    if previews:
        require(not previews.samefile(table), "Preview and scout must be separate runs")
        runs = [
            dict(outcome(row, method), last_lead_s=float(row["last_lead"]))
            for row in read(previews)
        ]
        separate = {"csv_sha256": digest(previews), "runs": runs}
    data = assemble(kind, table, media, takes, separate)
    n = data["selected"]["steps"]
    inspect_video(media / f"{kind}.mp4", (1600, 900), n, 30)
    inspect_video(media / f"{kind}-stream.mp4", (1280, 720), n, 30)
    return data


def verify(root, kind):
    """Validate the published ledger, frozen camera pool and selected assets."""
    study, key = STUDIES[kind]
    folder = root / "results" / study
    data = load(folder / "takes.json")
    frozen = load(folder / "frozen.json")
    table = folder / "camera.csv"
    require(
        data["method"] == frozen["winners"][key]
        and [int(r["seed"]) for r in read(table)] == frozen["split"]["camera"],
        "Camera selection differs from the frozen study",
    )
    rebuilt = assemble(kind, table, root / "media", data["attempts"], data["previews"])
    require(canonical(rebuilt) == canonical(data), "Recording manifest mismatch")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=STUDIES, required=True)
    parser.add_argument("--source", type=Path, help="Private original recordings")
    parser.add_argument("--attempts", nargs="+", type=int, help="Seeds in take order")
    parser.add_argument("--camera", type=Path, help="Directory containing camera.csv")
    parser.add_argument("--previews", type=Path, help="Separate offscreen preview CSV")
    parser.add_argument(
        "--media", type=Path, help="Film directory, defaults to --camera"
    )
    parser.add_argument("--out", type=Path, help="Destination takes.json")
    parser.add_argument("--verify", action="store_true", help="Check the released data")
    args = parser.parse_args(argv)
    if args.verify:
        if any(
            (
                args.source,
                args.attempts,
                args.camera,
                args.previews,
                args.media,
                args.out,
            )
        ):
            parser.error("--verify reads the published data from the repository root")
        data = verify(Path("."), args.kind)
    else:
        if not all((args.source, args.attempts, args.camera, args.out)):
            parser.error("Provide --source, --attempts, --camera and --out")
        data = build(
            args.kind,
            args.source,
            args.attempts,
            args.camera,
            args.previews,
            args.media,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(args.kind, data["selected"]["seed"], data["selected"]["last_lead"])


if __name__ == "__main__":
    main()
