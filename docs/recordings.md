# Which race is on screen?

The [42-second feature](../media/podium.mp4) follows **one** driver, the
context PPO ensemble in [sectors.zip](../agents/sectors.zip). It is a cut
of [the lap on the sector page](../sectors.html). The film and its
[frame list](../media/podium.json) predate the independent [Cup test](cup.md).
The 796 wins shown in the closing card belong to the [sector study](sectors.md).

The [82-second film](../media/story.mp4) follows three drivers. It opens with Double DQN and shows [a loss](../media/benchmark.mp4) at 24.6 s. The level 2 SAC specialist appears at 36.6 s. At 49.4 s the film switches to the world-model driver, cuts to a separate [nine-way comparison](../media/fork-traffic.mp4) and returns to that driver's race at 75.6 s. The [edit list](../media/story.json) traces all 14 shots to their source frames. [English and Chinese subtitles](#captions) follow the edited clock.

For each race the evidence unit is a **take**. A wrapper seed identifies the starting draw. The same seed can produce different trajectories when the engine runs with graphics. The film uses the timing, position and action log captured while recording each take.

## Three sources

| Source | How to read it |
| --- | --- |
| `camera.csv` | A headless scout at 30 Hz on a reserved set of seeds, with the selected driver already frozen. This table gives the recording order. |
| `previews` in `takes.json` | Optional extra offscreen runs for checking repeatability. They started separately from the actual recording process. The preview clock cannot timestamp the finished film. |
| `attempts` and `selected` in `takes.json` | Actual recording runs in capture order and the selected take. The release includes the selected take's original JSON and CSV, the HD and web encodes and a poster. Both videos preserve every frame. |

All three sources are separate from the 10 Hz headless test panel. The [scout ranking](../scripts/film.py) prioritizes wins, confirmed passes, fewer rescues and late passes before considering lead changes and close racing. Footage selection favors an interesting finish. It supplies no estimate of the probability of winning.

## The level 2 SAC specialist

The [Sprint qualifier](sprint-protocol.md) `sac-mixed-vote` raced on 48 reserved [scout seeds](../results/sprint/camera.csv). Wrapper seed 31293 (engine seed 23016) ranked first. The [take log](../results/sprint/takes.json) records one filming attempt, with no separate preview.

| Run | Steps | Last return to first | Own finish |
| --- | ---: | ---: | ---: |
| Headless scout | 1,194 | 36.5083 s | 37.7917 s |
| [Published race](../media/hard.mp4) | 1,189 | 36.3083 s | 37.6144 s |

The [recorded events](../media/hard.json) show three confirmed passes at 10.075, 16.042 and 34.075 s and zero rescues. The driver slipped back to second at 35.3750 s, then retook first on [frame 1,148](../media/hard.csv) with **1.3061 s** left to its own finish. This is elapsed time from the final lead change. A winning margin would require the runner-up's crossing time. All source frame numbers on this page start at zero.

## A lead change just before the line

The [level 2 world-model recording](../media/world.mp4) uses the final actor `world-37-064`. The [headless scout](../results/efficiency/camera.csv) considered 36 seeds. In scout order, the [five recording attempts](../results/efficiency/takes.json) finished P2, P2, P3, P3 and P1. The fifth was the first filmed win with three confirmed passes. Its wrapper seed is 41181 and its engine seed is 32923.

| Run | Steps | Last move into first | Own finish |
| --- | ---: | ---: | ---: |
| Headless scout | 1,140 | 30.3083 s | 35.9891 s |
| Separate offscreen preview | 1,138 | 30.4083 s | 35.9031 s |
| [Published race](../media/world.json) | 1,187 | 37.2417 s | 37.5469 s |

The [recorded trace](../media/world.csv) has one sample per frame at 30 fps. The camera starts before the engine releases the grid.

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

The [20 s edit](../media/finish.mp4) takes frames 730–1,144 at normal speed, then repeats each of the last 42 frames three times and holds the final frame for another 59 output frames. Both effects are labeled. The shot stays on the same race. The title clock displays the interpolated finish time on the last sample.

## Eight decisions in the context PPO replay

The [sector recording](../media/sectors.mp4) comes from the first of the
[40 ranked scout seeds](../results/sectors/camera.csv), 62505. The three
context policies qualified as a probability-averaged vote. The driver starts
fourth, secures its third distinct pass by 13.575 s, loses the lead and retakes
it just before the line. The last change is a repeat pass, so the counter stays
at three. Opponent actions and item effects contribute to the result.

| Seed 62505 | Frames | Last move to first | Own finish |
| --- | ---: | ---: | ---: |
| Headless 30 Hz scout | 1,143 | 35.3750 s | 36.0334 s |
| Only filmed take | 1,135 | **34.7417 s** | **35.8286 s** |

The red kart leads again at zero-based frame 1,101, with 1.0869 seconds
remaining to its own finish. The eight executed choices were `00000020`.
At 300 m the policy kept the base line. Consult the [ledger](../results/sectors/takes.json),
[per-frame controls](../media/sectors.csv) and [decision scores](../media/sectors.json).
The [interactive replay](../sectors.html) follows this single recording.

### Reading the 42-second edit

The short film uses 1,260 output frames at 30 fps. Both cuts, the shift to
one-third speed and the hold at the line are marked on screen. The bilingual
captions and the race clock are part of the picture. The pass counter
increments at output frames 247, 300 and 380. Output frame 983 shows source
frame 1,101, when the driver retakes first. The clock at the line is the
simulator's interpolated finish time. The time to the finish measures the
driver's own remaining race time. We have no measured finishing margin here.

## Rechecking the source

The [recording checker](../scripts/takes.py) compares the qualified driver, reserved seeds, recording identifiers, clock, lead changes and SHA-256 digests. Unselected takes and pre-encode masters stay out of the release. Their hashes allow a later comparison with the originals. Run the first five commands to check all three races, all six subtitle files and the 42-second edit. The remaining commands work on new copies under `runs/film/`.

```bash
python -m scripts.takes --kind world --verify
python -m scripts.takes --kind hard --verify
python -m scripts.takes --kind sectors --verify
python -m scripts.captions --verify
python -m scripts.podium --verify
python -m scripts.podium --dest runs/film/podium.mp4
python -m scripts.podium --verify --dest runs/film/podium.mp4
python -m scripts.story --dest runs/film/story.mp4 --edl runs/film/story.json --scene-id fork-traffic
python -m scripts.finish --dest runs/film/finish.mp4
python -m scripts.finish --dest runs/film/finish.gif
python -m scripts.horizon --dest runs/film/horizon.mp4
```

The GIF command always samples the published `media/finish.mp4`. The new MP4 under `runs/film/` is a separate render. A different video encoder or font version can change a rendered file's digest. Use the frame indices and event times for comparisons of a re-render. For a fresh recording, write to a new directory, use distinct reserved seeds and keep the MP4, JSON and CSV of each attempt together. The following example records the ledger for a separately prepared set of world takes using the same file naming convention.

```bash
python -m scripts.takes --kind world --source runs/raw \
    --attempts 41197 41184 41185 41167 41181 \
    --camera runs/world-camera --out runs/world-camera/takes.json
```

This expects files like `runs/raw/world-41181.mp4` and the corresponding sidecars. Add `--previews` only when a separate preview log exists. A different winning seed, rank history or crossing time requires a new edit. The [short film builder](../scripts/finish.py) checks the recorded events before putting captions on the screen.

## Two choices at one split

The [15-second side-by-side film](../media/horizon.mp4) uses two separate matched interventions from the [same camera grid](../media/fork-drift.mp4). The grid and the full world-model race share a wrapper seed but were recorded in different processes. The [edit list](../media/horizon.json) identifies cells 3 and 4, the original grid and trace hashes, all three source ranges, playback speed and labeled holds. No gameplay frames are dropped. The [comparison player](choices.md) explains the observation match and the limits of the short-window reward.

## Captions

The films are silent. Select the matching WebVTT file in a video player. Times refer to the edited video, including slow motion and pauses.

| Film | English | 简体中文 |
| --- | --- | --- |
| Three drivers, 82 s | [story.en.vtt](../media/story.en.vtt) | [story.zh-CN.vtt](../media/story.zh-CN.vtt) |
| Closing sprint | [finish.en.vtt](../media/finish.en.vtt) | [finish.zh-CN.vtt](../media/finish.zh-CN.vtt) |
| Matched split | [horizon.en.vtt](../media/horizon.en.vtt) | [horizon.zh-CN.vtt](../media/horizon.zh-CN.vtt) |

Run `python -m scripts.captions --dest runs/captions` to rebuild the six subtitle files from the three published edit lists.
