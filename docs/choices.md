# One situation, nine drives

The [interactive comparison](https://gavinqzhang.github.io/stk-racing-lab/choices.html) lets the viewer choose a tactic, see a different decision from the same starting context and replay both at the same instant. Each view is a crop from a synchronized three-by-three video. Every cell is a real engine capture. The world model predicts a number for each action. It never draws the road or the vehicles.

## What changes

The same [screen-selected world actor](../results/efficiency/frozen.json) and feedback controller race at difficulty 2 from fourth on the grid. Scenes are selected for illustration from the reserved camera panel. Each clip starts with six policy decisions (1.8 s). At the split, we force one line and pace combination for four decisions (1.2 s), then let the network drive independently for six more (1.8 s). Steering is still closed-loop. Combinations can produce identical commands when the speed is below both targets or when a drift has already begun.

- Frames 0–53 show the common lead-in. Frame 53 is the last frame before the intervention.
- Frames 54–89 show the four forced decisions. Each lasts nine frames. We sample speed and rank from the engine. The in-game animated position can lag behind.
- Frames 90–143 show the return to autonomous driving. Each branch now has a different state. Its next choices may also differ.

Once the first choice is forced, the right-hand policy comparison holds its **initial** greedy choice for 1.2 s under exactly the same constraint. The ordinary racing policy can change its mind every 0.3 s.

## How contexts are matched

Each action starts in a fresh process. Rendering can change some trajectories even for the same seed. For each initial take we compute an identity using the history of actor inputs and decisions from launch, all 92 features at the intervention, and the 54 preceding telemetry rows including the gaps to all three rivals. Keep the most common identity among the first nine takes. Break ties by action order. For each unmatched cell, take the first exact match within eight attempts or fail. Outcomes after the split never enter this filter. Pixel values can vary, for example in particles and lighting, and unobserved engine state is not guaranteed to match.

The [recordings](../results/choices/scenes.json) list attempt counts. The matching NPZ for each scene contains the full sequence of attempted context identifiers, per-action traces, and state arrays. The [compiler](../scripts/choices.py) checks them before generating the page. Use `numpy.load(path, allow_pickle=False)` to inspect a scene. The columns in `trace` are named by the `columns` array. Rank means instantaneous position in this clip. No clip contributes to sustained-pass scores, lap times or win counts.

## What the score measures

The game score sums the [Sprint reward](sprint-protocol.md) over 12 steering ticks with a discount of 0.993 per three ticks. It measures forward progress, rank change, road keeping and rescues. There is no finish bonus in these clips. The prediction uses the same four commanded tactics and the corresponding [learned model](imagination.md) at the shared starting state. Neither score includes the value after the fourth decision. A better score here does not ensure a better finishing position.

The camera samples three 1/30 s simulator substeps per 100 ms control period. We compute reward at control boundaries and record all frames. Training and the [whole diagnostic panel](branches.md) advance in single 100 ms steps. The physics and rendering settings can change outcomes. The intervention page illustrates this experiment visually. The separate headless panel is used for aggregate prediction errors.
