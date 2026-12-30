# Does the value at the end of an imagined rollout change the driver's behavior?

**Removing the terminal value from the actor objective gained 94 wins in 576 starts at batch 8.** The prespecified comparison on fresh race scenarios was 283 wins versus 189 with full weight, a gain of **16.3 percentage points** (paired 95% CI +11.3 to +21.4). One training initialization, 37, accounted for 88 of those 94 extra wins.

The [original diagnosis](directions.md) found that the estimated value of the state 1.2 s ahead could reverse the short-term ordering of lift and cruise. A large predicted benefit beyond that horizon can make slowing down look worthwhile even when it costs time immediately. We chose the intervention and batch 8 after examining the regression in world-37. We then fixed the comparison before testing on new race scenarios. The three training initializations are the original ones.

## How long did the effect last?

All [9,216 evaluation races](../results/tail/test.csv) finished. Each row below includes 96 engine seeds × two difficulty levels × three training initializations. Lift is the mean within-race fraction of decisions requesting a slower pace. Differences use the full-weight control at the same batch.

| Batch | Terminal weight | Wins / 576 | Lift | Mean time | Win-rate change, points [95% CI] |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 189 | 41.37% | 39.12 s | Reference |
| 8 | 0.25 | 295 | 8.24% | 38.13 s | +18.4 [+13.9, +22.9] |
| 8 | 0 | **283** | 2.42% | 38.21 s | **+16.3 [+11.3, +21.4]** |
| 16 | 1 | 274 | 36.94% | 38.52 s | Reference |
| 16 | 0.25 | 279 | 15.38% | 38.47 s | +0.9 [−4.7, +6.6] |
| 16 | 0 | 316 | 7.74% | 38.02 s | +7.3 [+2.4, +12.2] |

At batch 8, setting the weight to zero cut lift requests for initialization 37 from 88.65% to 3.56% and raised wins from 10 to 98 out of 192. Initializations 17 and 73 gained five wins and one win respectively. The original screen for 37 had 5 wins in 96 races at batch 8, on a different panel.

By batch 16, the full-weight control for 37 had recovered. Zero weight won 112 races against 108, a difference of +2.1 points [−7.3, +11.5]. Most of the pooled gain now came from initialization 73 (101 vs 62 wins). The quarter-weight arm had the most wins at batch 8 but little advantage by batch 16. The [per-run scores](../results/tail/summary.csv) and [paired intervals](../results/tail/paired.csv) support a contribution from the terminal term to the early slowdown. They leave open which weight would work best through batch 64 or on another track.

## Change one term

Use all three original training initializations (17, 37 and 73). Recreate the first four batches exactly, including the replay buffer, dynamics network, value function, optimizer and sampling schedule. Starting with update 5, keep the four-step rollout, actor sampling, model fit, real value targets, learning rate and update counts unchanged. Vary only the weight w on the last term in the actor's imagined return.

```text
sum over t = 0..3 of γᵗ [predicted reward + 0.012 H(p) − 0.22 KL(p || reference)]
+ w × γ⁴ V(predicted state at step 4)
```

The three runs use w = 1 (original), 0.25 (attenuated) and 0 (no terminal estimate in the actor objective). The value function is trained even under w = 0. All receive the same assigned race seeds and learning-rate schedule through batch 16 of the original 64-batch horizon. Changing the actor can change subsequent data, model errors and traffic. This measures the total training effect of changing the coefficient. It cannot isolate the accuracy of the critic from the accuracy of the imagined states supplied to it.

Each run repeats the shared prefix for verification. Across three training seeds and three weights there are [3,456 training starts](../results/tail/train.csv), including 864 prefix starts that repeat 288 common assignments. The weight-one runs must match the original trajectories and checkpoints at overlapping epochs. The [trainer](../scripts/train_tail.py) uses the existing [actor objective](../src/imagination.py). The [timings](../results/tail/updates.csv) include repeated work under varying system load. This experiment estimates a behavioral effect at fixed batches, with no claim of faster training.

## Freeze the comparison

Use 96 fresh engine identities after excluding earlier panels, including [the stability study](guarded.md). Evaluate each identity at both levels. The starting grid, opponents, track and greedy action selection are unchanged. Save batches 4, 5, 6, 7, 8 and 16. Run the identical batch-4 control only once per training seed. This yields 48 policies × 192 starts = 9,216 races. The [configuration](../configs/tail.json) does not select a winning checkpoint.

**Primary estimate** — subtract full-weight win rate from zero-weight win rate at batch 8. Average all three training seeds and both difficulty levels equally. Secondary outcomes include a quarter-weight comparison, individual training seeds, the other checkpoints, completion, time, rank and each race's fraction of decisions that request lift. Score a timeout as a loss, rank 5 and time 150 s. Average the within-race fractions, so slower races receive no extra weight. Report percentile intervals from 10,000 paired resamples of 96 engine identities, retaining both levels, training seeds and arms in each cluster. These pointwise intervals condition on the fitted policies. They do not measure uncertainty across future training runs.

## Verify or rerun

Check the released training records and recompute the paired comparisons without launching any races.

```bash
python -m scripts.train_tail --verify results/tail
python -m scripts.tail_analysis --out results/tail --verify
```

To retrain and race in a separate directory under `runs/`, run the following from the repository root.

```bash
python -m scripts.train_tail --smoke --workers 2
python -m scripts.train_tail --workers 6
python -m scripts.train_tail --export runs/tail-eval
python -m scripts.tail_eval --workers 6 --out runs/tail-eval
python -m scripts.tail_analysis --out runs/tail-eval
```
