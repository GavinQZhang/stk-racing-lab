# When better predictions accompany worse driving

> **Protocol only.** This release includes the code for the gradient experiment. Its full held-out evaluation is not included. For completed interventions see the [terminal-value comparison](tail.md) and the [recorded controls](horizon.md).

This follow-up was motivated by a **selected failure** on the original [world-model screen](imagination.md). On the same 48 scenarios at both difficulty levels, world-37 went from 57 wins at batch 2 to 5 at batch 8, then to 57 at batch 32. We chose this run after seeing its outcomes. The diagnostic races below are exploratory. The comparison at the end uses a new panel with no checkpoint selection.

## Three different optimization problems

1. Fit a predictor to observations and rewards from the behavior policy. Frequent straight sections and hidden variables such as opponent intent can dominate average error.
2. Improve the actor's expected surrogate in a short rollout with a learned tail value. One update can change which states and errors the next update sees.
3. Win complete races with the greedy deployed actor in the game engine.

Suppose the model-based score for policy π is the real objective plus an error e(π). Between two policies, real improvement equals predicted improvement minus the **change** in error. A small average error under the old policy places no useful bound on this change by itself. A constant offset cancels. An error that changes with the chosen action can reverse the ranking even if it is small. A separate issue arises when the optimized reward or action sampling rule differs from the evaluation rule.

In this implementation, a 0.3 s decision can initiate 1.1 s of drifting and a cooldown. The model fits three transitions at a time. The actor differentiates four imagined decisions and a final value weighted by 0.993⁴ ≈ 0.972. That coefficient is a discount, not a percentage of the total objective. Terminal results reach this computation through the value network. The diagnostics in update row k+1 use the incoming data **before** fitting, so they describe predictor k on changing data. They are not an evaluation on a fixed test set.

### Why correct predictions can still give the wrong update

For nine actions with probabilities p = softmax(z), evaluating all actions at a fixed state gives a clean derivative for a fixed score table Q.

```text
d E[Q] / d z_i = p_i (Q_i − sum_j p_j Q_j)
```

The straight-through estimator treats the action as one-hot on the forward pass and uses a continuous surrogate on the backward pass. For a binary action a, adding c a (1 − a) changes no prediction at a = 0 or 1. It changes the derivatives at those points by +c and −c. Consequently, perfect fit at legal actions still leaves the derivative between them undetermined. This argument shows a possible failure mechanism. It cannot tell us the size of the effect in a given run.

For related reasoning see [value equivalence](https://arxiv.org/abs/2011.03506), [short rollouts from real states](https://arxiv.org/abs/1906.08253) and [categorical reparameterization](https://arxiv.org/abs/1611.01144).

## Diagnose the dip

* Reconstruct training from the original settings and check that race rows, non-timing updates and archived actor tensors agree. Keep the dynamics, value network and pre-update reference at intermediate batches.
* Drive the same screen under greedy and sampled action selection. Evaluate different actors at identical recorded inputs. Swap only the lateral or pace component between the two actors. A third intervention promotes each low-pace request by one level in batch 8. Each subsequent decision observes what was actually executed. Holding the lateral policy fixed does not fix the trajectory.
* At eight points on each of the first 12 screen seeds at both levels, execute the greedy batch-2 policy up to that point. Force exactly one of nine actions for three control ticks and return to greedy batch 2 until the finish. Check shared histories and control outcomes. Compare the effects of changing the first action while keeping the continuation rule fixed. This set has 12 engine identities even though it generates up to 1,728 races. The [separate final-model study](branches.md) holds one action for four decisions and answers a different question.

## A new stability test

Three new arms share the actor architecture, initial weights, engine schedule, reward, GAE targets, 18 actor minibatches per batch, entropy bonus and soft KL penalty of the original world-model setup. Draw actor states from the current real batch. In both model arms use the existing dynamics fit. For **each** real state, evaluate all nine legal actions at a one-step horizon. Freeze this table during the update. No gradient goes through an action input of the model.

Let b denote the frozen sampling policy, p the policy being optimized, A the observed real advantage and c the model score centered under b. The following expressions omit their shared entropy and KL terms.

| Arm | Objective at a state |
| --- | --- |
| `vertices` | Sum over all actions of p(a) c(a) |
| `blend` | Same sum plus p(aₜ) / b(aₜ) × (Aₜ − c(aₜ)) for the sampled action |
| `actor_only` | p(aₜ) / b(aₜ) × Aₜ, with zero control and no model fitting |

For a fixed control table and a fresh draw from b with full support, the two control terms in blend cancel in expectation. A useful model could reduce noise. A poor one could increase it. Fitting on the same data, estimating A with a critic and reusing a batch limit that argument. We use unclipped ratios here. The separate transfer study tests clipped PPO with a lagged model. The vertices and original world arms differ in the horizon, sampled state distribution and gradient computation, so a difference between them cannot identify a single cause.

Near the finish the model extrapolates. Its fitting windows exclude transitions that cross the finish. The score table still adds a discounted next-state value at every decision, including the last one. A predicted table entry can therefore value a continuation after the race would have ended. The real advantage in `blend` includes terminal feedback for the sampled action. The other eight actions at that state have no observed terminal outcome.

Use the [original 64 batches](../configs/imagination.json), 24 races per batch and seeds 17, 37 and 73. This costs 13,824 new training races. Reuse the existing world and PPO checkpoints as comparators. Timing from separate runs is descriptive only. No outcome from the following panel is used to select weights.

The [new panel](../configs/guarded.json) uses 128 fresh engine identities at both levels. Begin at wrapper seed 66,000 and reject 16-bit engine identities from training and all previous panels, including the free-line study. Test all five arms at batches 1, 2, 4, 8, 16, 32, 48 and 64 across the three training seeds. This gives 30,720 greedy races. All start from fourth.

The **primary endpoint** is the difference between blend and world in the arithmetic mean of win rates at the eight saved checkpoints. Each checkpoint receives equal weight despite the uneven spacing. Also compare blend with the three other methods and vertices with world. Secondary metrics are final win rate, minimum observed win rate, and largest peak-to-later-trough loss in win rate. Calculate the latter two separately per training seed before averaging. Larger drawdown is worse. Bootstrap 10,000 times over engine seeds, retaining both levels and all checkpoints, methods and initializations together. Recompute peaks and troughs in every resample. Intervals condition on three training runs and the selected track, with no multiplicity adjustment.

```bash
python -m scripts.train_guarded --smoke --workers 2
python -m scripts.train_guarded --workers 6
python -m scripts.train_guarded --export runs/guarded-eval
python -m scripts.guarded_eval --out runs/guarded-eval --workers 6
python -m scripts.guarded_analysis --out runs/guarded-eval
```

The export checks the first batch against the earlier efficiency study. Complete that study and place its public files in `results/efficiency` first.

## Check the mechanism separately

The one-step alternatives above change several features of training. A [single-coefficient intervention](tail.md) keeps the four-step actor update and varies only the weight of its final value estimate. It has its own evaluation panel. The [diagnostic walkthrough](directions.md) describes the observational and intervention tests on the original selected run.
