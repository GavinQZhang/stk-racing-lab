# Does the value at the end of an imagined rollout change the driver's behavior?

An early diagnostic of the [selected regression](guarded.md) found that the inferred value of the state 1.2 s ahead could reverse the short-term ordering of lift and cruise. This follow-up changes a single coefficient in training and tests all policies on a separate panel. We chose the point of intervention and the checkpoint of interest after examining world-37. This is a mechanistic follow-up with a prespecified comparison on new race scenarios. It does not replicate the discovery with new training initializations.

## Change one term

Use all three original training initializations (17, 37 and 73). Recreate the first four batches exactly, including the replay buffer, dynamics network, value function, optimizer and sampling schedule. Starting with update 5, keep the four-step rollout, actor sampling, model fit, real value targets, learning rate and update counts unchanged. Vary only the weight w on the last term in the actor's imagined return.

```text
sum over t = 0..3 of γᵗ [predicted reward + 0.012 H(p) − 0.22 KL(p || reference)]
+ w × γ⁴ V(predicted state at step 4)
```

The three runs use w = 1 (original), 0.25 (attenuated) and 0 (no terminal estimate in the actor objective). The value function is trained even under w = 0. All receive the same assigned race seeds and learning-rate schedule through batch 16 of the original 64-batch horizon. Changing the actor can change subsequent data, model errors and traffic. This measures the total training effect of changing the coefficient. It cannot isolate the accuracy of the critic from the accuracy of the imagined states supplied to it.

Each run repeats the shared prefix for verification. Across three training seeds and three weights there are 3,456 training starts, including 864 prefix starts that repeat 288 common assignments. The weight-one runs must match the original trajectories and checkpoints at overlapping epochs. The [trainer](../scripts/train_tail.py) uses the existing [actor objective](../src/imagination.py).

## Freeze the comparison

Use 96 fresh engine identities after excluding earlier panels, including [the stability study](guarded.md). Evaluate each identity at both levels. The starting grid, opponents, track and greedy action selection are unchanged. Save batches 4, 5, 6, 7, 8 and 16. Run the identical batch-4 control only once per training seed. This yields 48 policies × 192 starts = 9,216 races. The [configuration](../configs/tail.json) does not select a winning checkpoint.

**Primary estimate** — subtract full-weight win rate from zero-weight win rate at batch 8. Average all three training seeds and both difficulty levels equally. Secondary outcomes include a quarter-weight comparison, individual training seeds, the other checkpoints, completion, time, rank and each race's fraction of decisions that request lift. Score a timeout as a loss, rank 5 and time 150 s. Average the within-race fractions, so slower races receive no extra weight. Report percentile intervals from 10,000 paired resamples of 96 engine identities, retaining both levels, training seeds and arms in each cluster. These pointwise intervals condition on the fitted policies. They do not measure uncertainty across future training runs.

Removing the terminal value can also make the actor short-sighted. An improvement at batch 8 need not persist to batch 16 or to a different course. A result specific to initialization 37 does not justify changing every world-model training run.

```bash
python -m scripts.train_tail --smoke --workers 2
python -m scripts.train_tail --workers 6
python -m scripts.train_tail --export runs/tail-eval
python -m scripts.tail_eval --workers 6 --out runs/tail-eval
python -m scripts.tail_analysis --out runs/tail-eval
```
