"""Race HUD and CSV telemetry for the eight Lighthouse decisions."""

from functools import partial

from . import hud
from .hud import BG, LINE, MINT, MUTED, WHITE, draw_text
from .sectors import GATE_NAMES, N_OPTIONS, OPTION_NAMES, STAGES


def row_data(base, obs, a, actor, audit, frame, *, categorical=False):
    """Keep the last decision across render substeps, including after the final gate.

    Gate zero has no choice. Powerup and attachment are Gym type IDs. The drift
    cooldown counts control ticks, independent of recording frame rate.
    """
    gate = len(actor.decisions)
    if gate:
        _, option, probs = actor.decisions[-1]
    else:
        option, probs = -1, (0.0,) * N_OPTIONS
    return dict(
        **hud.telemetry(base, a, actor, audit, frame),
        **hud.kart_distances(base, audit),
        gate=gate,
        option=int(option),
        **{f"p{i}": float(p) for i, p in enumerate(probs)},
        energy=round(float(obs["energy"][0]), 4),
        center_m=round(float(obs["center_path_distance"][0]), 4),
        powerup=int(obs["powerup_type"]),
        powerup_count=int(obs["powerup_count"]),
        attachment=int(obs["attachment"]),
        remaining_cooldown=int(actor.driver.cool),
        mode=actor.mode,
    )


class Panel(hud.Panel):
    """The gate panel previews the first menu until the actor commits a choice."""

    def _draw_policy_labels(self, d):
        draw_text(d, 1308, 442, "OPTION", 15, MUTED, "mono")
        draw_text(d, 1575, 442, "PROBABILITY", 15, MUTED, "mono", "rm")

    def _draw_policy(self, d, obs, actor, row):
        txt = partial(draw_text, d)
        gate = row["gate"]
        stage = max(0, gate - 1)
        label = "GATE" if gate else "NEXT GATE"
        txt(
            1308,
            343,
            f"{label}  {stage + 1:02d} / {len(STAGES):02d}",
            15,
            MUTED,
            "mono",
        )
        txt(1575, 343, f"{STAGES[stage]:.0f} m", 16, WHITE, "mono", "rm")
        txt(1308, 373, GATE_NAMES[stage].upper(), 24, WHITE, "italic")
        for i in range(len(STAGES)):
            x = 1308 + 34 * i
            color = LINE if i >= gate else MINT if i == stage else MUTED
            d.polygon([(x, 403), (x + 4, 395), (x + 29, 395), (x + 25, 403)], color)

        for i, name in enumerate(OPTION_NAMES[stage]):
            y = 476 + i * 54
            selected = i == row["option"]
            p = row[f"p{i}"]
            ink = MINT if selected else MUTED
            d.rounded_rectangle(
                (1308, y - 12, 1333, y + 12), 4, MINT if selected else BG
            )
            txt(1321, y, i, 15, BG if selected else MUTED, "mono", "mm")
            txt(1343, y, name, 18, MINT if selected else WHITE)
            txt(1575, y, f"{p:.1%}" if gate else "--", 17, ink, "mono", "rm")
            d.rounded_rectangle((1308, y + 19, 1575, y + 24), 3, LINE)
            width = round(267 * p)
            if width:
                d.rounded_rectangle((1308, y + 19, 1308 + width, y + 24), 3, ink)
