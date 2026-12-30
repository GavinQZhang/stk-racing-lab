# Can the model tell nine tactics apart?

**The model's top pick beat a uniform draw, but its advantage over a fixed attack tactic was uncertain.** We tested the [timing study](imagination.md) winner among the three world-only runs, `world-37-064`. At each of 192 points we replayed the same approach nine times, once for each tactic. We held that tactic for 1.2 seconds and compared the forecast with the engine result.

The [regression study](directions.md) also uses 1,728 branches. It asks a different question. It changes **one** decision at an early checkpoint, then lets the original policy drive to the finish. Here we repeat the same tactic for **four** decisions using the final model and score only that short segment, without a terminal value estimate.

The [follow-through experiment](horizon.md) continued all 1,728 runs to the finish. Its 384 additional control traces show that two different pace settings sometimes send identical physical commands for the entire intervention.

## How well did it predict the effect of a choice?

At each starting point, subtract the mean return of all nine tactics from each tactic's return. Do this separately for the engine and the model. A predictor that gives every tactic the same score has zero effect for every action. A useful forecast of the **size** of the differences should have lower mean absolute error (MAE) than this simple control.

| Horizon | Model effect MAE | Equal-score MAE | Model forward speed MAE | Constant speed MAE |
| --- | ---: | ---: | ---: | ---: |
| 0.3 s | 0.121 | 0.009 | 3.08 m/s | 0.89 m/s |
| 0.6 s | 0.303 | 0.038 | 4.03 m/s | 1.77 m/s |
| 0.9 s | 0.487 | 0.076 | 4.38 m/s | 2.52 m/s |
| 1.2 s | 0.657 | 0.133 | 4.71 m/s | 2.80 m/s |

The model had larger errors at every horizon. At 1.2 seconds its effect MAE exceeded the control by **0.524** with a paired 95% interval of [0.492, 0.556]. This is the negative of `effect_gain` in the [summary](../results/branches/summary.csv). The speed measure uses the same forward velocity feature for prediction and measurement, clipped to 5–41 m/s. The HUD displays scalar speed.

## Did the top pick help?

A model can overstate differences and still favor a useful action. For each state, take the tactic with the highest forecast return, breaking ties by lowest index. Read its **measured** return from that engine branch. The table shows the mean difference from each alternative over 1.2 seconds, in discounted reward units.

| Alternative | Model pick minus alternative | Paired 95% interval |
| --- | ---: | ---: |
| Uniform choice among nine tactics | +0.10066 | [+0.08857, +0.11217] |
| Fixed center offset and attack pace | +0.00766 | [−0.00020, +0.01594] |
| Actor's greedy choice at the starting point | −0.00108 | [−0.00877, +0.00654] |

The uniform reference is the exact mean of all nine branches. The best observed tactic beat that mean by 0.15929, leaving **0.05863** between it and the model pick. The two [stronger comparisons](../results/branches/comparators.csv) were added after inspecting the initial results. They repeat action 5 or the actor's first choice for the entire segment. The fixed action alone gained 0.09300 over uniform. Neither stronger comparison establishes an advantage for planning with the model at 1.2 seconds.

## Locked design

- Use the [final model](../results/branches/selection.json) chosen by the 48-seed screen, including both its actor and its learned dynamics. No fitting on the probe.
- Reserve 12 previously unused 16-bit engine seeds, each at two difficulties. Replay the greedy actor from the last grid slot to decision counts 10, 22, 34, 46, 58, 70, 82 and 94, approximately three to 28 seconds from launch. Starting scene, rival karts, physics and cumulative progress are fixed for each set of branches.
- Start a **fresh simulator process** for each branch. Recreate the same prefix and check that all nine branches have the same 92 inputs and prefix transcript hash at intervention time. For four decisions, hold one tactic fixed. This is 12 steering ticks or 1.2 seconds. Steering, drift, nitro and pickups remain responsive. Run the same four one-hot inputs through the learned model from the shared initial state. Score only complete sets with no race boundary and disclose any exclusions.
- All 192 [prefix groups](../results/branches/prefixes.csv) matched, with [zero exclusions](../results/branches/excluded.json). These 1,728 partial laps are excluded from win and completion counts.

The [forecasts](../results/branches/forecasts.csv) sum training rewards with discount 0.993 per decision. We resample the 12 engine seeds 10,000 times, keeping both difficulties, all eight prefixes and all nine tactics together within a seed. The percentile intervals describe these scenarios under one frozen model. The deployed actor normally reconsiders every 0.3 seconds. This probe cannot establish a lap-time benefit or validate the training gradients.

## Recompute from the released data

The [analysis script](../scripts/branches.py) reads the saved dynamics and engine trajectories. For fresh simulator runs see the [reproduction guide](reproduce.md).

```bash
python -m scripts.branches --out results/branches --analyze runs/branch-check
```
