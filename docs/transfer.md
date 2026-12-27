# Can a level-1 policy adapt to level 2?

> **Follow-up protocol.** A qualification winner and test results require the staged Sprint source weights and a separate training run. See the [reproduction guide](reproduce.md) for the required inputs.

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
