"""Pack original development logs once, or verify the archive without STK.

python -m scripts.solo_test results/solo.npz --pack path/to/original/logs
python -m scripts.solo_test results/solo.npz
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import solo_search as solo
else:
    import solo_search as solo


def pack(folder, archive):
    """Read the original JSONs, preserving all float64 vectors and measurements."""
    raw = hashlib.sha256()
    batches = []
    for g in range(solo.BATCHES):
        blob = (folder / f"g{g:03d}.json").read_bytes()
        raw.update(blob)
        batches.append(json.loads(blob))
    if raw.hexdigest() != solo.SOURCE_SHA256:
        raise ValueError("Expected the original 85 solo development logs")

    def array(group, index):
        return np.array(
            [[row[index] for row in b[group]] for b in batches], dtype=np.float64
        )

    elites = array("parents", 1)
    data = {
        "settings": np.array(json.dumps(solo.SETTINGS)),
        "candidates": array("trial", 1),
        "scores": array("trial", 0),
        "elites": elites,
        "elite_scores": array("parents", 0),
        "profiles": elites[list(solo.STAGES), 0],
    }
    solo.replay(data)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("xb") as out:
        np.savez_compressed(out, **data, allow_pickle=False)


def check(archive):
    profiles = solo.verify(archive)
    with np.load(archive, allow_pickle=False) as data:
        scores = data["scores"]
        costs = scores[:, :, 1] + 0.012 * scores[:, :, 2]
        np.testing.assert_allclose(scores[:, :, 0], costs, rtol=0, atol=1e-12)
        for g, index in ((12, 0), (84, 2)):
            np.testing.assert_array_equal(profiles[g], data["candidates"][g, index])
            np.testing.assert_array_equal(data["elite_scores"][g, 0], scores[g, index])
            print(f"g{g:03d} trial[{index}] {scores[g, index].tolist()}")
        # The last winner tied the previous cost but used a different vector.
        if data["elite_scores"][83, 0, 0] != scores[84, 2, 0] or np.array_equal(
            data["elites"][83, 0], profiles[84]
        ):
            raise ValueError("Unexpected g084 tie")
    print(
        f"Offline replay passed. {scores.shape[0]} batches, {scores.size // 5} trials."
    )
    print("Reconstructed source SHA-256", solo.SOURCE_SHA256)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify historical solo proposals and rankings"
    )
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--pack", type=Path, metavar="SOURCE", help="pack original logs first"
    )
    args = parser.parse_args()
    if args.pack is not None:
        pack(args.pack, args.archive)
    check(args.archive)
