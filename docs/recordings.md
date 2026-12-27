# Which race is on screen?

For a race film, the evidence unit is a **take**. A wrapper seed identifies the starting draw. The same seed can produce different trajectories when the engine runs with graphics. Every published clip uses the timing, position and action log captured while recording that clip.

## Three sources

| Source | How to read it |
| --- | --- |
| `camera.csv` | A headless scout at 30 Hz on a reserved set of seeds, with the selected driver already frozen. This table gives the recording order. |
| `previews` in `takes.json` | Optional extra offscreen runs for checking repeatability. They started separately from the actual recording process. The preview clock cannot timestamp the finished film. |
| `attempts` and `selected` in `takes.json` | Actual recording runs in capture order and the selected take. The release includes the selected take's original JSON and CSV, the HD and web encodes and a poster. Both videos preserve every frame. |

All three sources are separate from the 10 Hz headless test panel. Footage selection favors an interesting finish. It supplies no estimate of the probability of winning.

## A lead change just before the line

The level-2 world-model recording uses the final actor `world-37-064`. The headless scout considered 36 seeds. In [scout order](../scripts/film.py), the first five recording attempts finished P2, P2, P3, P3 and P1. The fifth was the first filmed win with three confirmed passes. Its wrapper seed is 41181 and its engine seed is 32923. A separate offscreen preview of the same seed finished in 35.9031 s with 1,138 steps. That run has its own entry under `previews`.

The **published recording** has 1,187 frames at 30 fps. Frame numbers below are zero-based. The camera starts before the engine releases the grid.

| Frame | Race clock | What changed |
| ---: | ---: | --- |
| 730 | 22.3750 s | Still fourth at 478.109 m of progress |
| 776 | 23.9083 s | Up to third |
| 922 | 28.7750 s | Up to second |
| 1,033 | 32.4750 s | First takes the lead |
| 1,064 | 33.5083 s | Third distinct rival confirmed as passed |
| 1,104–1,109 | 34.8417–35.0083 s | Lead changes three times, ending in second |
| 1,176 | 37.2417 s | Back in first, with 0.3052 s left to the driver's own finish |
| 1,186 | 37.5750 s | First recorded sample after the interpolated finish at 37.5469 s |

The 0.3052 s interval measures time from the last switch to first until this driver finishes. A winning margin would require the other kart's finish time. The lasting-pass statistic counts a rival only once. Retaking the lead does not increase it. The game's animated position indicator can lag behind. The adjacent instrument panel uses the engine rank at the recorded instant.

The 20 s edit takes frames 730–1,144 at normal speed, then repeats each of the last 42 frames three times and holds the final frame for another 59 output frames. Both effects are labeled. The shot stays on the same race. The title clock displays the interpolated finish time on the last sample.

## Rechecking the source

For each study the verifier compares the winner, reserved seeds, recording identifiers, trajectory, clock, position changes and SHA-256 digests. It also reconstructs both film edit lists from the selected material. The release does not distribute unselected videos or the pre-encode masters. Their hashes are a record for a later comparison with those files. The [recording checker](../scripts/takes.py) can rebuild the ledger from the originals.

```bash
python -m scripts.takes --kind world --verify
python -m scripts.takes --kind hard --verify
python -m scripts.takes --kind sectors --verify
python -m scripts.finish --dest runs/film/finish.mp4
python -m scripts.horizon --dest runs/film/horizon.mp4
```

A different video encoder or font version can change a rendered file's digest. Use the frame indices and event times for comparisons of a re-render. For a fresh recording, write to a new directory, use distinct reserved seeds and keep the MP4, JSON and CSV of each attempt together. The following example records the ledger for a separately prepared set of world takes using the same file naming convention.

```bash
python -m scripts.takes --kind world --source runs/raw \
    --attempts 41197 41184 41185 41167 41181 \
    --camera runs/world-camera --out runs/world-camera/takes.json
```

This expects files like `runs/raw/world-41181.mp4` and the corresponding sidecars. Add `--previews` only when a separate preview log exists. A different winning seed, rank history or crossing time requires a new edit. The [short film builder](../scripts/finish.py) checks the recorded events before putting captions on the screen.

## Two choices at one split

The [15-second side-by-side film](../media/horizon.mp4) uses two separate matched interventions from the [same camera grid](../media/fork-drift.mp4). The grid and the full world-model race share a wrapper seed but were recorded in different processes. The [edit list](../media/horizon.json) identifies cells 3 and 4, the original grid and trace hashes, all three source ranges, playback speed and labeled holds. No gameplay frames are dropped. The [comparison player](choices.md) explains the observation match and the limits of the short-window reward.
