# Could the driver discover the turn without a hint?

The results below cover the original development sweep, its fixed-plan replication, a contextual PPO intervention and [one complete whole-line training run](line-probe.md). The larger six-run design is a protocol for future work.

A manual change at 300 m improved a small development panel. Can the old policies already request a similar line? Does the new sector policy use it? Can a learner discover a useful adjustment without receiving that option? These are separate questions.

## What led to the experiment

We tried each of the 16 single-gate changes and the default on 32 training scenarios, always starting fourth at level 2. On these races the default won 21 times and averaged 34.1941 s. Changing gate four alone to option 2 won 28 and averaged 33.1777 s. The developer could see every score. This is a selected exploratory result with multiple comparisons. It does not establish a general gain or show that a policy learned the change. See [all 544 races](../results/sector-dev.csv) and the [sweep](../scripts/sector_sweep.py).

The option adds a rightward target offset to the underlying driver's line. It ramps from zero at 300 m to +1.65 m at 314 m, stays there through 338 m, then returns to zero by 377 m. The steering controller can limit the request and the car may move differently. A positive number alone does not establish a later physical turn.

## Does the original improvement replicate?

**No clear gain.** A direct replication on all 1,000 sector test draws
kept the other seven choices fixed at zero. The [manual plan](../results/bend/races.csv)
`00020000` won 725 times and [Safe](../results/sectors/test.csv) with
`00000000` won 743. Both won 653 draws, only the change won 72, only Safe
won 90 and neither won 185. The win difference of −1.8 percentage points
had a [paired 95% interval](../results/bend/paired.csv) from −4.3 to +0.6.
The manual plan took 0.160 s longer on average (+0.016 to +0.307).

This exploratory replication reuses the sector test grids, which are
disjoint from the 32 development races. It tests the *same single change*
that looked promising in the sweep. A strategy that switches lines depending
on traffic can produce a different result. We evaluate that question below.

## Probe the old drivers and intervene on PPO

**The older policies did sometimes ask for rightward offsets.** In the
300–377 m window, Double DQN requested two consecutive rightward actions
in 515 of 1,000 starts and the Sprint PPO vote did so in 753. Restricting
both decision timestamps to the 314–338 m plateau gives 188 and 30 starts,
respectively. Each macro spans 0.3 s. Their nominal lines, speeds and
offset limits differ, so these counts cannot confirm a specific path.

The qualified context PPO chose the rightward option in 80 of 1,000 races.
The following interventions changed only the choice at gate four. They let
PPO choose again at later gates in response to the new traffic.

| Context PPO at gate 4 | Decisions changed | Wins | Win difference from unaltered PPO (95% paired interval) |
| --- | ---: | ---: | ---: |
| Let PPO choose | 0 | 796 | Reference |
| Remove the rightward option | 80 | 795 | −0.1 pp [−0.8, +0.5] |
| Require the rightward option | 920 | 768 | −2.8 pp [−5.4, −0.3] |

Removing the option turned six wins into losses and five losses into wins.
Forcing it turned 95 wins into losses and 67 losses into wins. The forced
version also took 0.192 s longer on average. Requiring a single line hurt
this actor. The evidence for a benefit from the 80 voluntary uses is weak.
The overall 53-win advantage over Safe therefore should not be attributed
to this one option.

[Frozen policy identities](../results/turn/manifest.json) · [Window counts](../results/turn/summary.csv) · [All 5,000 starts](../results/turn/races.csv) · [Intervention effects](../results/turn/paired.csv) · [Recorded inputs and controls](../results/turn/steps.npz)

### How the comparisons were checked

Use the [sector study](sectors.md) test panel of 1,000 engine seeds only after qualification. All five methods use one fresh engine per start.

* Inspect the original deployed Double DQN and the **PPO-only** level-2 Sprint qualification winner. Count rightward choices, time under that request and starts with at least two consecutive rightward decisions. Use [300, 377) m on the first approach and inspect the [314, 338) m plateau separately. These policies can request relative offsets every 0.3 s. Their steering layers and nominal paths differ.
* Run the frozen context PPO. Repeat with option 2 removed at gate four only, renormalizing the choice by taking the larger remaining score. Repeat again with option 2 required. Verify identical prefixes through the intervention, and identical full action histories when the choice did not change. All downstream decisions use the original policy in the resulting traffic.
* Report paired changes in win rate, rank, completion and joint-finisher time over all 1,000 seeds. Also describe the subset with changed decisions. The subset comparison is conditional. No tuning uses these races. [Probe code and field definitions](../scripts/turn_probe.py).

## Learning the line without the preset

The [completed single-run probe](line-probe.md) varied all 44 targets together. At the 340 m knot it learned −2.30 m by update 32, −3.00 m by update 64, −2.91 m at update 96 and −3.00 m at the final update. The sign was already opposite to the manually chosen line at the first saved checkpoint. [All checkpoint parameters](../results/line-probe/lines.npz) · [Target curve](../media/line-probe.png)

On 512 different draws the final line won 373 races, compared with 370 for Safe. Resetting only the four knots near the corner yielded 395 wins. A whole-lap reward credits many changes at once. Pairing the starts removes some variability, but even an improvement elsewhere on the track can be bundled with a harmful change here. This run shows the local cost of keeping those four corrections. It cannot tell us whether every training run would make the same mistake.

## Six-run follow-up design

**Protocol only.** The two-objective experiment below would reuse the single-run test panel. An independent confirmation would need new engine identities.

Use the same fixed safe steering layer for both learners. This includes the solo driving profiles, their blend, and the existing pickup and corner heuristics. Every sector option stays at zero. No gate-specific reward, manual change profile, special initial value or extra exploration budget is supplied to the optimizer. The learning problem is an **additional static racing line** on this fixed controller. The base already encodes track knowledge.

Every 20 m, give the learner one adjustable lateral target. Start all 44 at zero. Add the same correction to both underlying profiles. Smooth cyclically with weights (0.35, 1, 0.35), normalized by their Euclidean norm, and clip at ±3 m before interpolation. The projected parameter vector determines a lap policy.

Use mirrored Gaussian search in parameter space, inspired by [Sehnke et al.](https://www.sciencedirect.com/science/article/pii/S0893608009003220). For each independent direction ε and engine seed, race both μ + σε and μ − σε. Average (R₊ − R₋) ε / (2σ) over 16 pairs per batch. Apply Adam ascent to μ, annealing the exploration scale and step size over 128 batches. Only the mean is optimized. See [settings](../configs/free_line.json) and [implementation](../src/free_line.py).

| Objective | Return for a complete lap |
| --- | --- |
| win | 1 for winning, 0 otherwise |
| race | win + 0.15 × (4 − rank) + 0.05 × clip(36 − seconds, −10, 6) − 0.50 × offroad fraction |

A timeout counts as a loss, rank 5 and time 150 s. Each objective runs with initializations 17, 37 and 73 on matching engine assignments and noise, for 24,576 training races. Each run uses 2,048 distinct training identities twice, once per sign. The simulator is restarted for every race.

## Selection and the counterfactual

Use fresh engine identities after excluding prior panels, including the entire sector study. Every method starts fourth on Lighthouse at level 2.

| Stage | Engine seeds | Entries | Races |
| --- | ---: | ---: | ---: |
| Screen | 64 | Batches 32, 64, 96 and 128 for each run | 1,536 |
| Qualify | 128 | Six selected policies and two within-objective means | 1,024 |
| Test | 512 | All eight, five controls and one ablation | 7,168 |

Order by number finished, number won, lower rank and lower time, resolving ties by entry order. Freeze the best per objective and overall after qualification. Average lines directly in metres. The primary comparison is the overall winner against the safe driver. Secondary comparisons are against the same learned policy with the four knots at 300, 320, 340 and 360 m reset to zero, and against context PPO. Interpolation spreads the ablation across (280, 380) m. Other comparisons are exploratory. Controls also include static PPO, the level-2 Sprint specialist and native AI.

Compare mean requested correction and RMS distance from the manual profile over both windows using exact piecewise-linear integration. Compare test outcomes on paired seeds using 10,000 bootstrap samples. Intervals condition on these fitted policies. A similar shape and a beneficial change to the outcome require different evidence. Other parts of the line can interact with this corner.

## Commands

Use the [pinned environment](reproduce.md) from the repository root. The released Sprint and sector evaluations supply the required actors, common grids and reference races.

```bash
python -m scripts.sector_sweep
python -m scripts.bend --verify
python -m scripts.bend --out runs/bend --workers 3
python -m scripts.turn_probe --out results/turn --verify
python -m scripts.turn_probe --workers 6 --out runs/turn
python -m scripts.turn_probe --out runs/turn --verify
```

The single-run commands are in the [line probe](line-probe.md). To run the larger six-run design separately, use the following commands.

```bash
python -m scripts.train_free --smoke --workers 2
python -m scripts.train_free --workers 6 --out runs/free
python -m scripts.train_free --export runs/free-eval
python -m scripts.free_eval --workers 6 --out runs/free-eval
python -m scripts.free_analysis --out runs/free-eval
```

Training can continue from complete batches with `--resume`. Replay the stored rewards and optimization with `python -m scripts.train_free --verify runs/free-eval`. Replaying optimizer updates alone cannot verify simulated outcomes.
