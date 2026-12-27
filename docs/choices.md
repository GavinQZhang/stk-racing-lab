# One situation, nine drives

Open the [interactive comparison](../choices.html) in the downloaded repository. Pick a tactic for A before revealing the network's choice for B. Scrub both attempts together to see where their outcomes diverge.

Each view is a crop from a synchronized three-by-three video. Every cell is a real engine capture. The world model predicts a score for each action. The game renders the road and vehicles.

## Three places to try

| Scene | Seed / decisions before split | Captures | What to compare |
| --- | ---: | ---: | --- |
| [In traffic](../choices.html?scene=fork-traffic) | 41201 / 20 | 9 | The kart has just moved up to third. Try a different pace on the same line. |
| [The 300 m turn](../choices.html?scene=fork-bend) | 41167 / 47 | 17 | The model rates base-line cruise above left cruise. In the engine their scores are 0.853 and 0.947. |
| [Chasing the pack](../choices.html?scene=fork-drift) | 41181 / 14 | 11 | The kart is still fourth. Compare attack on the two sides of the road. |

These are 27 matched views from 37 captures. At another proposed split (41181 / 51), action 3 failed to match in eight attempts. We excluded the entire scene, keeping the [22 prefix identities](../results/choices/excluded.json) for audit. The same seed also appears in the [finish film](recordings.md), which comes from a separate run.

## Why watch beyond the scoring window?

In the [15-second film](../media/horizon.mp4), both karts aim for the baseline. A lifts and B cruises. At the end of the 1.2-second hold, both are fourth. A is 3.72 m behind B and earns less reward (0.532 versus 0.973). Then the same actor takes over in both runs. B briefly stops. At 3.0 seconds A is second and 40.41 m farther along the track than B, which is fourth. Compare [the split](../choices.html?scene=fork-drift&a=3&b=policy&f=53&lang=en), [the end of the hold](../choices.html?scene=fork-drift&a=3&b=policy&f=89&lang=en) and [the last frame](../choices.html?scene=fork-drift&a=3&b=policy&f=143&lang=en).

This illustration was chosen after watching the outcomes. The two policies can issue different commands after the hold because their observations have diverged. The clip does not establish the cause of the stop, the winner of either race or how often the short-term ranking reverses. Lighting flashes vary between captures.

## What changes

The same world actor selected by the [timing screen](imagination.md) and feedback controller race at difficulty 2 from fourth on the grid. Scenes are selected for illustration from the reserved camera panel. Each clip starts with six policy decisions (1.8 s). At the split, we force one line and pace combination for four decisions (1.2 s), then let the network drive independently for six more (1.8 s). Steering is still closed-loop. Combinations can produce identical commands when the speed is below both targets or when a drift has already begun.

- Frames 0–53 show the common lead-in. Frame 53 is the last frame before the intervention.
- Frames 54–89 show the four forced decisions. Each lasts nine frames. We sample speed and rank from the engine. The in-game animated position can lag behind.
- Frames 90–143 show the return to autonomous driving. Each branch now has a different state. Its next choices may also differ.

Once the first choice is forced, the right-hand policy comparison holds its **initial** greedy choice for 1.2 s under exactly the same constraint. The ordinary racing policy can change its mind every 0.3 s.

## How contexts are matched

Each action starts in a fresh process. Rendering can change some trajectories even for the same seed. For each initial take we compute an identity using the history of actor inputs and decisions from launch, all 92 features at the intervention, and the 54 preceding telemetry rows including the gaps to all three rivals. Keep the most common identity among the first nine takes. Break ties by action order. For each unmatched cell, take the first exact match within eight attempts or fail. Outcomes after the split never enter this filter. Pixel values can vary, for example in particles and lighting, and unobserved engine state is not guaranteed to match.

The generated [scene manifest](../results/choices/scenes.json) lists attempt counts. The matching NPZ for each scene contains the full sequence of attempted context identifiers, per-action traces, and state arrays. The [compiler](../scripts/choices.py) checks them before generating the page. Use `numpy.load(path, allow_pickle=False)` to inspect a scene. The columns in `trace` are named by the `columns` array. Rank means instantaneous position in this clip. No clip contributes to sustained-pass scores, lap times or win counts.

## What the score measures

The game score sums the [Sprint reward](sprint-protocol.md) over 12 steering ticks with a discount of 0.993 per three ticks. It measures forward progress, rank change, road keeping and rescues. There is no finish bonus in these clips. The prediction uses the same four commanded tactics and the corresponding [learned model](imagination.md) at the shared starting state. Neither score includes the value after the fourth decision. A better score here does not ensure a better finishing position.

The camera samples three 1/30 s simulator substeps per 100 ms control period. We compute reward at control boundaries and record all frames. Training and the [whole diagnostic panel](branches.md) advance in single 100 ms steps. The physics and rendering settings can change outcomes. The intervention page illustrates this experiment visually. The separate headless panel is used for aggregate prediction errors.
