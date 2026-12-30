# Can you beat the driver on one lap?

[**Plan a lap**](https://gavinqzhang.github.io/stk-racing-lab/challenge.html?lang=en) · [Policy replay](https://gavinqzhang.github.io/stk-racing-lab/challenge.html?plan=02000000&lang=en) · [All outcomes](../results/challenge/plans.csv) · [Race tree](../results/challenge/tree.npz)

On this grid the [default plan](https://gavinqzhang.github.io/stk-racing-lab/challenge.html?plan=00000000&lang=en) finishes second in 37.2245 s. The frozen context PPO changes one decision, at gate two. It wins in **35.1396 s** with three confirmed passes and no rescues. A fresh game run verified the plan `02000000` against the stored branch.

Try [changing just gate four](https://gavinqzhang.github.io/stk-racing-lab/challenge.html?plan=02020000&lang=en) to the rightward line at 300 m. This lap still wins, now in 33.4030 s. With all other choices set to zero, [the same change](https://gavinqzhang.github.io/stk-racing-lab/challenge.html?plan=00020000&lang=en) leaves the car second at 36.9045 s. Across the 2,187 possible settings of the other seven gates, the default at gate four wins 1,311 times and the rightward option wins 1,106. Those plans share one initial grid. Different traffic can change the value of the same choice.

**Give PPO control again.** After a full PPO lap, click gate 4, select the third option and hand the remaining gates back to PPO. Now it also changes gate 7. The resulting [plan 02020020](https://gavinqzhang.github.io/stk-racing-lab/challenge.html?plan=02020020&lang=en) wins in 33.1809 s. Fixing future decisions and letting the policy react answer different questions.

Start fourth against three native drivers. At each of eight points you can choose a line, change the drift plan or delegate the decision to a frozen policy. The player starts at the first decision. Replay the launch, try a different choice or share a plan with a friend. The [option guide](sectors.md) explains how each choice affects the low-level driver.

## What happens in the browser

Each decision has three options. At eight gates that gives **3⁸ = 6,561 complete plans**. A fresh SuperTuxKart process runs each plan on Lighthouse at difficulty 2 with the same initial conditions. Wrapper seed 62504 produces engine identity 48345. It was reserved for demonstration, separate from training, qualification and testing. The other drivers react throughout the race. A position change can alter what happens later.

The browser follows the branch you choose. It plays stored simulator measurements and does not run game physics. The map uses measured track geometry. All four kart positions, speeds of the controlled kart, ranks and events come from simulator records. Travel direction is inferred from the displacement between samples with a track-tangent fallback. The scenery, vehicle icons and sizes are illustrations. The display interpolates between 10 Hz records. The engine results are authoritative.

The policy recommendation at a decision is computed from the corresponding recorded observation. The actor has no access to future branch scores. If an ensemble wins qualification, average its members' probabilities before taking the maximum. All 3,280 decision nodes receive a policy evaluation. A plan string lists eight option numbers from 0 to 2 including leading zeroes. Its base-3 value gives the zero-based row in the results CSV after the header.

**One scenario can be explored many ways.** The number of plans says nothing about how often the policy wins across different races. The [sector protocol](sectors.md) specifies a separate 1,000-seed test for that question.

## How one race is stored

The [worker](../scripts/plan_race.py) records the observation at a crossing as the end of the common prefix. A choice first affects the next frame. At a node with index i, option a leads to child 3i + 1 + a. The [compiler](../scripts/challenge.py) rejects any disagreement in the common motion or gate inputs before merging. It reassembles every full race and checks its digest after writing the archive. The tree has 9,841 segments including the initial drive and the final tails.

The generated `tree.npz` contains concatenated single-precision `motion`, per-node `lengths`, decision `states`, the centerline `track` and the wrapper `seed`. Each motion sample contains time, speed in km/h, rank, distance, energy, flags, confirmed passes, four x–z position pairs in kart ID order and steering. The flag bits, from least significant, are nitro, drift, fire, brake, rescue and off-road. The browser copy quantizes positions to centimetres, time to 5 ms and steering to 0.0001. Finish times and race results come directly from the results table. The inline data use gzip. Open the HTML in a modern browser with DecompressionStream support.

## Build from experimental outputs

The first two commands collect and validate the 6,561 rows of `plans.csv` and their shared tree using the archived solo profiles. Rematching requires a trained and qualified [sector actor](sectors.md) in `results/sectors/`. Before the last command, place `plans.csv` and `tree.npz` from the verified output in `results/challenge/` in a separate build checkout.

```bash
python -m scripts.challenge --collect runs/challenge-eval --workers 6
python -m scripts.challenge --verify runs/challenge-eval
python -m scripts.challenge --rematch runs/challenge-eval
python -m scripts.challenge
```

Collection reuses completed batches from `runs/plan-races`. Use a fresh `--cache` to repeat every race. The rematch runs the actual greedy controller from the selected actor weights in a new engine and compares the whole trace with the autopilot path. Once built, `challenge.html` embeds the tree and policy recommendations for offline play.
