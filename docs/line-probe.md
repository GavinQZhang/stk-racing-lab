# Does a lap objective move the racing line near 300 m?

**Yes, in the opposite direction from the hand-designed option.** Where the
manual line requests +1.65 m, this trained line requests an average of
−2.26 m. Removing its four local corrections yielded 22 more wins. All three
versions finished every race. The original training run remains frozen.

![Learned line, local reset, matched win rates and paired intervals](../media/line-probe.png)

| Fixed before testing | Wins / 512 | Mean rank | Mean time | Off-road fraction |
| --- | ---: | ---: | ---: | ---: |
| Learned, final batch | 373 | 1.506 | 34.204 s | 4.34% |
| Unmodified Safe | 370 | 1.518 | 34.415 s | 4.70% |
| Learned, four knots reset | 395 | 1.414 | 33.958 s | 3.51% |

The **primary** gain over Safe was +0.6 percentage points, with a paired
95% interval of −4.3 to +5.5. The data are compatible with either order.
Against the reset, the **secondary** difference was −4.3 points
(−8.2 to −0.4). On 42 starts only the full line won, on 64 only the reset
won. The full line also spent 0.83 points more time off road. This is an
effect of four targets and all subsequent changes in traffic, conditional
on one fitted line. A separate comparison would be needed to claim that
the manual line beats the reset.

The optimizer varies 44 coordinates together and receives one score at the
end of each lap. Pairing the two signs reduces starting-grid noise, but a good
lap can still reinforce a harmful local change when another change helps
more. The [target profile](../results/line-probe/profiles.csv) and
[controlled reset](../results/line-probe/paired.csv) separate what was learned
from how well that part worked. The data do not isolate the exact reason
this run converged to these particular values.

## What was fixed in advance

This single-run probe uses the first run of the [whole-line design](free-line.md).
The [registered choice](../configs/line_probe.json) fixes the race objective,
initialization 17 and final batch 128 before training. No checkpoint, direction
or region is selected by looking at its test score. The larger comparison of
two objectives with three runs each remains a separate protocol.

Start with the safe steering controller and 44 zero corrections, one every 20 m.
At each update, perturb the whole track in 16 directions. Evaluate both signs
of each direction from the same grid. Apply the [optimizer](../src/free_line.py)
to the paired returns. This takes 4,096 starts on 2,048 distinct engine seeds.
The objective includes wins, finish position, time and time off the road.
The training inputs contain neither the hand-coded gate-four correction nor a
reward for any particular corner. The steering layer already knows the track.

On the 512 engine identities reserved for the whole-line test, race the final
line, the unchanged safe controller and the same final line with just the
300, 320, 340 and 360 m knots set back to zero. Each trial begins in fourth
against three native drivers at level 2. The primary contrast is the win-rate
difference against safe. The secondary contrast measures the effect of retaining
the four knots, including effects on subsequent traffic. Interpolation also
changes the adjacent intervals. Use paired 95% bootstrap intervals over engine
seeds. Report the learned signs and magnitudes whether or not the car improves.

This panel is reserved in the cup split. Reusing it in a larger whole-line
study would make that study dependent on this one. The learned target is a
correction to a track profile. It neither specifies an actual wheel trajectory
nor proves that the kart delayed the start of its turn.

## Reproduce

From the [pinned environment](reproduce.md), verify the recorded updates,
paired tables and chart, then drive the first test grid in a fresh engine.

```bash
python -m scripts.line_probe --verify
python -m scripts.line_probe_plot --root . --dest runs/plots
python -m scripts.play --method line-probe --seed 63217
```

To repeat the 4,096 training and 1,536 test starts in new output folders,
run both commands below. The second resumes a complete prefix of the test
table. The first command takes `--resume` in place of `--train` for an
interrupted training run.

```bash
python -m scripts.line_probe --train --workers 4
python -m scripts.line_probe --workers 4
python -m scripts.line_probe --out runs/line-probe-eval --verify
```

[Training races](../results/line-probe/train.csv) · [Frozen inputs](../results/line-probe/frozen.json) · [All test starts](../results/line-probe/test.csv) · [Target integrals](../results/line-probe/corner.csv)
