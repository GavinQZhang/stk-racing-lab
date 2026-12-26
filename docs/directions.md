# From policy failure to a testable mechanism

The [training study](imagination.md) measures sample and wall-clock efficiency. Here we zoom in on one unusually large regression that we selected on its screen. Treat the race counts as descriptions of this run. To test changes to training on new scenarios, see the [terminal value experiment](tail.md) and the [stability comparison](guarded.md).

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

Independently estimate the straight-through derivative with 512 Gumbel sequences per state, keeping the dependence of future decisions on imagined states. Split the estimate into two halves as a Monte Carlo sensitivity check. A cosine near one indicates similar directions. It does not ensure accurate magnitudes or correct ranking in the real game. A lift slope is the dot product between the derivative of total lift probability and the proposed logit gradient. Positive slopes locally favor lift. The actual optimizer also changes shared weights, reuses the batch, adds regularization and carries Adam momentum. The logit calculation is a diagnostic of one ingredient.

The real branch continuations and the model tree intentionally answer different questions. The former use greedy batch 2 throughout the tail. The latter average the incoming stochastic actor at each checkpoint. Paired intervals for the direction metrics resample the 12 engine identities as clusters. They cannot remove selection bias or estimate variability across unseen courses.

## Reproduce the diagnosis

Start with the original timed training folder. Keep the same environment and actor snapshots. For a released archive, the `--verify` paths in the main audit use public NPZ and CSV files without loading a local optimizer.

```bash
python -m scripts.world_replay --workers 2
python -m scripts.world_failure --source results/efficiency --out runs/world-failure --workers 3
python -m scripts.pace_swap --workers 3
python -m scripts.pace_factors --workers 3
python -m scripts.world_forks --source results/efficiency --screen results/efficiency/screen.csv --workers 3
python -m scripts.world_directions
python -m scripts.world_directions --verify --deep
```

The [four-decision intervention](branches.md) on the final selected world model is separate. It repeats the same action for 1.2 s and measures short rewards without the terminal critic.
