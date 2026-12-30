# Can a level-1 policy adapt to level 2?

The 15 runs completed 11,520 additional training races. Qualification selected
`tune-37-032` with 20 wins and 32 finishes in 32 level-2 draws. This is a
single actor chosen before testing. The training comparisons below use all
three initializations of each arm.

## What changed after the difficulty increase?

We replayed all 33 policies and three controls on the same 100 fresh draws at
both levels (7,200 starts). The selected [PPO driver](../agents/adapt.zip)
finished all 200 races. It won **49/100** at level 2 and **66/100** back at
level 1. The fixed Sprint tactic and native driver won 45 and 17 level-2
races. A single qualified actor answers which download to try from this
experiment. The following averages answer a different question about training.

| Training after the level-1 checkpoint | Level 2 after 192 races | Level 2 after 768 races | Level 1 after 768 races |
| --- | ---: | ---: | ---: |
| No update, frozen source | 37.7% | 37.7% | 62.0% |
| Fresh PPO, no checkpoint | 42.7% | 47.3% | 66.7% |
| PPO stays at level 1 | 38.0% | 40.3% | 66.0% |
| PPO switches to level 2 | 36.3% | **47.0%** | 67.3% |
| PPO switches with model assistance | 34.7% | 44.0% | 69.0% |
| Discrete SAC switches to level 2 | 40.7% | 50.7% | 62.7% |

**More practice helped. The value of changing difficulty is less certain.**
After 768 races, switching PPO gained 9.3 percentage points over the frozen
source (paired 95% interval +2.0 to +16.3). Against equally long continued
practice at level 1 the difference was +6.7 points (−1.0 to +14.3).
Model assistance changed wins by −3.0 points relative to switching PPO
(−9.7 to +3.7). Both primary intervals include zero.

SAC gained 13.0 points over the frozen actor (+5.0 to +21.0). Its advantage
over switching PPO was 3.7 points (−3.3 to +10.7), an exploratory comparison.
The result does not establish a universal optimizer advantage. None of these
intervals measures uncertainty over fresh training runs or unseen tracks.
The [training-cost study](imagination.md) separately measures time.

[![Win rates at two checkpoints and paired differences](../media/transfer.png)](../results/transfer/groups.csv)

[Actor results](../results/transfer/summary.csv) · [Group means](../results/transfer/groups.csv) · [Paired intervals](../results/transfer/paired.csv)

## What the experiment isolates

The [curriculum study](sprint-protocol.md) holds the **set** of races fixed and changes the order. This follow-up holds the **starting policy** fixed for several arms. It tests whether practice at level 2 helps more than spending the same extra budget at level 1. The difficulty setting affects both opponents and kart physics. Their individual contributions cannot be isolated by this comparison. The prior studies motivated this experiment. Its panels are separate.

## Common starting point and budget

Take the first saved PPO checkpoint in each staged run (batch 32, seeds 17, 37 and 73). It has seen exactly 768 level-1 races and no level-2 races. Keep a copy as the zero-shot control. Train for another 32 batches of 24 races. The transfer arms receive exactly the saved actor weights. All value functions and optimizer states start fresh. Use the same starting grids, wrapper seeds, steering code, reward and observation across arms, with difficulty set as follows.

| Arm | Initialization | Additional environment | Update |
| --- | --- | --- | --- |
| fresh | Random | Level 2 | PPO |
| stay | Level-1 actor | Level 1 | PPO |
| tune | Level-1 actor | Level 2 | PPO |
| assist | Level-1 actor | Level 2 | PPO with a model-based control variate |
| soft | Level-1 actor | Level 2 | Discrete SAC |

The extra seeds come from the Sprint training pool, excluding all seeds used to train the starting actor. All five arms see the same ordered list of additional seeds per initialization. The fresh arm has a smaller lifetime sample budget. The comparisons with it measure adaptation cost when a policy is already available.

## Can a model reduce update variance?

The [world model experiment](imagination.md) uses a straight-through estimator for discrete choices over four imagined decisions. Here we use a related model for a different purpose. Following the general idea of action-dependent control variates in [Q-Prop](https://arxiv.org/abs/1611.02247), use the exact nine-action expectation of a **one-step** prediction. PPO still learns from game rewards. There is no Gumbel sampling or backpropagation through an imagined trajectory in this arm.

1. Before fitting on the incoming batch, evaluate each tactic with the preceding dynamics and value function. Set q(s,a) = predicted reward + γ V(predicted next state). Center across actions using the sampling distribution, divide by the observed advantage standard deviation, weight by 0.75 and clip at ±0.70. Call this fixed table c. In the first batch c is zero.
2. For sampled action a use the normalized advantage A − c(s,a). Add back the exact old-policy expectation over actions of the clipped PPO objective for c. At the sampling policy, the expected first derivative of the subtracted control cancels that of the added term for a fixed control table. The two clipped surrogates may behave differently after a policy update. A useful prediction might reduce variance. There is no general guarantee of lower variance or unbiased gradients after clipping and fitting.
3. After the policy update, fit the residual dynamics on recent nonterminal transitions for the next batch. The model never chooses actions at deployment.

In this implementation even the scale of the control table depends on the observed batch. Updates reuse the same samples. Race results test the benefit of the whole update rule. Direct claims about gradient variance or elapsed training time would require separate measurements.

## Test before drawing conclusions

Use a disjoint qualification panel of 32 engine seeds per difficulty to select a playable level-2 actor **only** among the 15 transferred or fresh final policies, by completion, wins, rank and time, in that order. For inference ties retain the first candidate. Do not change the comparison groups. Freeze all three source actors and all five arms after 192 and 768 additional races. Test all 33 actors, fixed Sprint tactic, native AI and original DDQN on a separate 100 seeds at both levels. No winner is selected on the test.

Primary comparisons at level 2 are tune minus stay (change of difficulty) and assist minus tune (model-based control variate). Also show tune minus fresh, soft minus tune and each arm relative to the frozen source. Level 1 measures retention. Compute paired intervals over engine seeds after averaging the three training replicates for each seed. Report early and final results separately, conditional on this training panel. The only matched wall-clock experiment is the independent [four-arm study](imagination.md).
