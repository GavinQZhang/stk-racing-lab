# From policy failure to a testable mechanism

The [training study](imagination.md) measures sample and wall-clock efficiency. Here we zoom in on one unusually large regression that we selected on its screen. Treat the race counts as descriptions of this run. To test changes to training on new scenarios, see the [terminal value experiment](tail.md) and the [stability comparison](guarded.md).

[中文详解](regression.zh-CN.md) · [Interactive file](../failure.html) · [Compact source panel](../results/diagnostic-source) · [Per-race results](../results/world-failure/races.csv)

**From batch 2 to batch 8 the greedy policy lost 52 wins in 96 races, despite lower average prediction error.** Both policies finished every race. Mean time rose by 3.070 s while the off-road fraction fell from 5.10% to 3.39%. Batch 32 won 57 races again. This was a transient regression of a separate, model-trained driver. The main film shows a Double DQN driver.

![Prediction, deployed behavior and matched controller interventions](../media/regression.png)

## Freeze the trajectories first

The original training trace scores the predictor on the next incoming batch before fitting to it. Inputs can become easier as the driver changes. The [fixed-window check](../results/fixed-errors/errors.csv) gives six reconstructed models identical initial states and recorded commands. Forecast three decisions from each of 11,628 nonterminal windows of the batch-2 greedy screen. Excluding the two commands written into the state analytically, mean absolute error on the other 46 local coordinates fell from 0.2643 to 0.2328 between batches 2 and 8. Raw forward speed error went from 1.959 to 1.979 m/s, a difference of +0.019 with paired interval [−0.009, +0.048]. A lower average over many coordinates can hide changes in those that matter for the decision.

The ordering of two actions depends on the **difference** between their score errors. For true advantage +0.03, a relative error of −0.05 reverses the ranking. Adding +1 to both scores has no effect. A policy trained to maximize an estimated score can preferentially select actions with positive errors. Its next states then change as well.

## Start with a controlled exchange

The deployed network outputs nine scores. Write the chosen index as 3 × line + pace. The line chooses between three offsets. Pace affects the throttle target, braking, permission to start drifting and permission to request nitro. A *lift* request targets 24 m/s. The car still accelerates below the target.

| Lateral choice | Pace choice | Wins in 96 | Mean seconds |
| --- | --- | ---: | ---: |
| Batch 2 | Batch 2 | 57 | 37.464 |
| Batch 8 | Batch 8 | 5 | 40.534 |
| Batch 8 | Batch 2 | 62 | 37.276 |
| Batch 2 | Batch 8 | 6 | 40.373 |
| Batch 8 | Batch 8 with lift promoted to cruise | 62 | 37.284 |

The two original rows are screen controls. Three new rows come from [288 fresh runs](../results/pace-swap/hybrids.csv). Every decision uses the **same current observation** for both networks and writes the actual hybrid choice to the driver's memory. The two crossed rows transfer most of the regression with the pace component. The final row requires no batch-2 network. There is no conclusion here that eliminating lift universally improves racing.

The [paired table](../results/pace-swap/swap.csv) uses 10,000 resamples of the 48 engine identities, keeping both difficulty levels together. For time and rank, a negative difference is favorable. Each `trace` string stores three digits per decision in the order original batch-2 request, original batch-8 request, executed request. These are live responses along a new trajectory. Replaying a recorded steering sequence would answer a different question.

## Local commands and complete laps

The [trace recorder](../scripts/world_failure.py) drives 96 races for each of five greedy policies, then repeats the batch-2 and batch-8 panels with sampled actions using the training draw rule. The immediate test feeds the batch-2 observations to each actor and copies the driver's internal state before applying the choice. It evaluates the first 0.1 s command. The complete-lap test permits feedback, including the effect of lower speed on later accelerator commands.

A third test runs all eight combinations of three low-level changes using the [factorial driver](../scripts/pace_factors.py). When the network requests lift, enable any subset of the cruise throttle and brake thresholds, cruise drift initiation, and cruise nitro eligibility. Other requests remain untouched. The network remembers **its original pace request** here, even if one or more controller rules changed. Consequently the all-on row can differ from the final row of the exchange table. Each factor's Shapley allocation is its marginal effect averaged over all six orders of enabling the three rules. This splits interactions symmetrically for this intervention set. It is not a unique physical decomposition.

| Rules restored on lift | Wins in 96 | Mean seconds |
| --- | ---: | ---: |
| None | 5 | 40.534 |
| Gas and brake thresholds | 12 | 40.095 |
| Permission to start a drift | 41 | 38.495 |
| Nitro permission | 3 | 40.713 |
| Gas, brake and drift | 60 | 37.585 |
| All three | 60 | 37.575 |

Across [all eight combinations](../results/pace-factors/masks.csv), permission to initiate drift had the largest average marginal effect, +43.1 percentage points [36.3, 49.8]. [Shapley allocations](../results/pace-factors/shapley.csv) condition on this controller and these 48 identities at two difficulty levels.

On the [same 12,012 batch-2 inputs](../results/world-failure/counterfactual.csv), probability mass on lift rose from 28.7% to 50.9%, but the frequency of a lift argmax rose from 0.2% to 82.5%. On their own trajectories, greedy drivers chose lift in 0.2% and 89.0% of decisions. With a matched random stream per seed and actions drawn from the training distribution, wins fell from 36 to 33, a paired change of −3.1 pp [−15.6, +9.4]. Greedy deployment amplified the loss in this case. Sampling also reduced the batch-2 score.

## Test a single decision

Reconstruct intermediate dynamics, value and reference networks by [replaying training](../scripts/world_replay.py). Verify the original actor tensors, training races and update log except elapsed times. The diagnostic uses 192 possible starting points from 12 engine identities, two difficulty levels and eight decisions (10, 22, 34, 46, 58, 70, 82, 94). The batch-2 greedy driver creates every prefix. A fresh process forces one of nine actions for one decision, then returns control to that driver until the finish. All nine branches must have the same prefix digest. The unmodified branch must match the screen. See [the simulator protocol](../scripts/world_forks.py).

At each point, let Δp be the change in the entire nine-action probability vector from the beginning to the end of a training batch. Evaluate three tables of scores for the **first** action.

* M uses predicted reward and the critic at the predicted next state.
* E uses the actual engine reward and the same critic at the actual next state.
* G uses actual discounted training rewards until the finish, including terminal bonuses, under greedy batch-2 continuation.

The same discount γ = 0.993 applies throughout. The [numerical audit](../scripts/world_directions.py) checks the following identity at every state.

```text
Δp · G = Δp · M + Δp · (E − M) + Δp · (G − E)
```

The middle term replaces a one-step model prediction with a real transition. The last term replaces the critic with a **specific** continuation. It combines tail-value error, differences between continuation policies and scenario noise. Even G is conditional on a single engine realization per start. No one-step calculation here equals the change in whole-policy win rate.

## Check the gradient separately

At the start of each probed actor update, freeze network parameters and vary only the initial nine logits. At one step the exact categorical derivative uses M. At four steps enumerate all 9⁴ virtual sequences per starting state. Weight each continuation by the reference policy on the states it would visit. Include future entropy and γ⁴V. Keep the immediate entropy term outside this action comparison since it has its own direct derivative. At the reference the KL and its first derivative vanish.

Independently estimate the straight-through derivative with 512 Gumbel sequences per state, keeping the dependence of future decisions on imagined states. Split the estimate into two halves as a Monte Carlo sensitivity check. A cosine near one indicates similar directions. It does not ensure accurate magnitudes or correct ranking in the real game. For comparison with the measured change in probabilities, first multiply the logit gradient by the softmax Jacobian. A lift slope is the dot product between the derivative of total lift probability and the proposed logit gradient. Positive slopes locally favor lift. The actual optimizer also changes shared weights, reuses the batch, adds regularization and carries Adam momentum. The logit calculation is a diagnostic of one ingredient.

The real branch continuations and the model tree intentionally answer different questions. The former use greedy batch 2 throughout the tail. The latter average the incoming stochastic actor at each checkpoint. Paired intervals for the direction metrics resample the 12 engine identities as clusters. They cannot remove selection bias or estimate variability across unseen courses.

The batch-8 average cosine of the straight-through and exact four-step model gradients was 0.989. For 19 of the 192 states all nine real returns were equal. The [direction table](../results/world-directions/directions.csv) counts undefined cosines as zero in the all-state rows and omits them in rows ending in `_defined`. On 173 states with a defined comparison, exact model versus engine directions averaged 0.067 [−0.038, +0.171]. The estimates concern the first logits at the start of an update. This cannot establish how much bias the estimator introduces across training.

## Where did the ordering change?

Compare lift minus cruise on the center line. In the batch-8 model tree, direct rewards and future entropy favored cruise (−0.043). Adding the predicted tail value (+0.147) flipped the sign. To match the actions, feed the model the four commands from **each recorded branch**, including real feedback after the forced first action. These future commands are available only for retrospective scoring.

| Scoring procedure | Mean difference | Paired 95% interval |
| --- | ---: | ---: |
| Four-step model tree with stochastic continuation | +0.104 | [+0.096, +0.111] |
| Recorded commands, predicted rewards and terminal state, same critic | +0.102 | [+0.095, +0.109] |
| Recorded commands, engine rewards and terminal state, same critic | −0.084 | [−0.143, −0.026] |
| Actual discounted return with greedy batch-2 continuation to finish | +0.060 | [−0.485, +0.595] |

In the [matched decomposition](../results/return-gap/returns.csv), replacing the four immediate rewards changes the comparison by −0.015. Replacing the state supplied to the same value function contributes −0.171. The [script](../scripts/return_gap.py) integrates the value gradient along the straight segment between predicted and observed features with 64-point Gaussian quadrature and checks the endpoint difference. The road-feature group accounts for −0.094 on this path. Interpolated features may describe unreachable states. These are contributions to a network score, not separate physical causes.

A single intervention followed by a different driver cannot identify the value of repeatedly choosing lift over a lap. On 64 of 192 starts lift and cruise had identical full returns. The terminal comparison remains uncertain. Both repeated use of the controller and feedback into the next trajectory matter.

## Reproduce the diagnosis

The intermediate model, critic and reference weights are **reconstructed**. The first 768 recorded training starts, 32 update rows excluding clock measurements, and seven originally archived actor checkpoints including initialization matched the replay. The original run saved no intermediate dynamics or critic weights to directly compare against the reconstruction.

From the release, recompute the tables and optionally enumerate all model paths again. The commands below use published data and leave the originals intact. Rebuild the linked web page in a separate copy as described in [the site instructions](reproduce.md).

```bash
python -m scripts.verify --decode
python -m scripts.world_directions --verify --deep --source results/diagnostic-source --forks results/world-forks --out results/world-directions
python -m scripts.mechanism_plot --regression-only --dest runs/figures
python -m scripts.fixed_errors --out runs/fixed-errors
```

To record new engine runs, keep the released source panel and use fresh output directories. Only the optional training replay step requires the original timed training folder under `runs/efficiency`.

```bash
src=results/diagnostic-source
python -m scripts.world_failure --source "$src" --out runs/world-failure --workers 2
python -m scripts.pace_swap --source "$src" --workers 3
python -m scripts.pace_factors --source "$src" --workers 3
python -m scripts.world_forks --source "$src" --screen "$src/screen.csv" --workers 3
python -m scripts.world_directions --source "$src" --snapshots results/world-directions
python -m scripts.return_gap --forks runs/world-forks --snapshots runs/world-directions
# Optional, after timed training
python -m scripts.world_replay --workers 2
```

The [four-decision intervention](branches.md) on the final selected world model is separate. It repeats the same action for 1.2 s and measures short rewards without the terminal critic.
