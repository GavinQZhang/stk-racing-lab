# STK Racing Lab

A kart starts fourth against three native SuperTuxKart drivers. Can a Double DQN learn when to change line or pace once a geometric controller already handles steering and drift?

The policy uses local simulator observations at 10 Hz and chooses from nine maneuvers every 0.3 seconds. Camera frames are reserved for replay. The race auditor tracks individual opponents through the start line and requires a sustained lead before crediting a pass.

## Experimental design

The [protocol](docs/protocol.md) defines the grid, seed separation, validation-only checkpoint selection, tiered comparisons and uncertainty estimates. It also specifies a pair of track-transfer tests and an intervention on opponent features. Each comparison uses the same kart and starting slot.
