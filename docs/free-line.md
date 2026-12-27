# Could the driver discover the turn without a hint?

> **Development evidence and follow-up protocol.** The 32-scenario sweep below measured a manually chosen option. The turn probe and whole-line training are separate tests with their own data requirements.

A manual change at 300 m improved a small development panel. Can the old policies already request a similar line? Does the new sector policy use it? Can a learner discover a useful adjustment without receiving that option? These are separate questions.

## What led to the experiment

We tried each of the 16 single-gate changes and the default on 32 training scenarios, always starting fourth at level 2. On these races the default won 21 times and averaged 34.1941 s. Changing gate four alone to option 2 won 28 and averaged 33.1777 s. The developer could see every score. This is a selected exploratory result with multiple comparisons. It does not establish a general gain or show that a policy learned the change. See [all 544 races](../results/sector-dev.csv) and the [sweep](../scripts/sector_sweep.py).

The option adds a rightward target offset to the underlying driver's line. It ramps from zero at 300 m to +1.65 m at 314 m, stays there through 338 m, then returns to zero by 377 m. The steering controller can limit the request and the car may move differently. A positive number alone does not establish a later physical turn.

## Probe the old drivers and intervene on PPO

Use the [sector study](sectors.md) test panel of 1,000 engine seeds only after qualification. All five methods use one fresh engine per start.

* Inspect the original deployed Double DQN and the **PPO-only** level-2 Sprint qualification winner. Count rightward choices, time under that request and starts with at least two consecutive rightward decisions. Use [300, 377) m on the first approach and inspect the [314, 338) m plateau separately. These policies can request relative offsets every 0.3 s. Their steering layers and nominal paths differ.
* Run the frozen context PPO. Repeat with option 2 removed at gate four only, renormalizing the choice by taking the larger remaining score. Repeat again with option 2 required. Verify identical prefixes through the intervention, and identical full action histories when the choice did not change. All downstream decisions use the original policy in the resulting traffic.
* Report paired changes in win rate, rank, completion and joint-finisher time over all 1,000 seeds. Also describe the subset with changed decisions. The subset comparison is conditional. No tuning uses these races. [Probe code and field definitions](../scripts/turn_probe.py).

## Learn the whole line from lap results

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

Run inside the repository using the pinned environment. Before running the turn probe or free-line evaluation, install the completed Sprint and sector evaluations under `results/sprint/` and `results/sectors/` in a separate build checkout.

```bash
python -m scripts.sector_sweep
python -m scripts.turn_probe --workers 6 --out runs/turn
python -m scripts.turn_probe --out runs/turn --verify
python -m scripts.train_free --smoke --workers 2
python -m scripts.train_free --workers 6 --out runs/free
python -m scripts.train_free --export runs/free-eval
python -m scripts.free_eval --workers 6 --out runs/free-eval
python -m scripts.free_analysis --out runs/free-eval
```

Training can continue from complete batches with `--resume`. Replay the stored rewards and optimization with `python -m scripts.train_free --verify runs/free-eval`. Replaying optimizer updates alone cannot verify simulated outcomes.
