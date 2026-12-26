# Can the model tell nine tactics apart?

A racing model can predict speed quite well by assuming it stays constant. That is of limited use for learning if it cannot predict what **changes when the driver takes a different action**. This probe fixes the actor first and tests its learned dynamics directly. The [protocol](imagination.md) for training and testing the drivers is separate.

## Locked design

- Use the final world-only model chosen by the 48-seed screen, including both its actor and its learned dynamics. No fitting on the probe.
- Reserve 12 previously unused 16-bit engine seeds, each at two difficulties. Replay the greedy actor from the last grid slot to decision counts 10, 22, 34, 46, 58, 70, 82 and 94, approximately three to 28 seconds from launch. Starting scene, rival karts, physics and cumulative progress are fixed for each set of branches.
- Start a **fresh simulator process** for each branch. Recreate the same prefix and check that all nine branches have the same 92 inputs and prefix transcript hash at intervention time. For four decisions, hold one tactic fixed. This is 12 steering ticks or 1.2 seconds. Steering, drift, nitro and pickups remain responsive. Run the same four one-hot inputs through the learned model from the shared initial state. Score only complete sets with no race boundary and disclose any exclusions.
- This yields up to 192 states and 1,728 branch runs. These are partial laps. They are excluded from win and completion counts.

## Metrics

At each horizon, sum the training rewards discounted by 0.993 and compare the forecasts with observed returns. Use the same clipped forward velocity feature for prediction and measurement, converted to m/s. The range is 5 to 41 m/s. It differs from the HUD's scalar speed.

For the main comparison, subtract the nine-action mean separately from predicted and true returns at each state. The mean absolute error of these centered effects measures responsiveness to decisions. An action-blind predictor has zero centered effect. Compare against that control and report the corresponding paired interval. Also compare the realized reward under the model's best predicted action with the expectation for a uniformly random tactic. Regret is the best realized return minus realized return of the chosen action. Actions with identical outcomes need no arbitrary tie-breaking in this metric. Use the lowest action index when predictions tie. Report the mean over all states and use paired bootstrap intervals grouped by engine seed, keeping both levels and all prefixes together.

The four repeated decisions are a diagnostic intervention. The deployed actor normally reconsiders after 0.3 seconds, and its objective includes a value bootstrap. The outcome of this test cannot establish optimal lap times or evaluate the causal accuracy of gradients in general.
