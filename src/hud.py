"""An instrument panel drawn from the same engine ticks as the rendered race."""

from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .driver import LINES, PACES

BG = "#08131F"
PANEL = "#102234"
LINE = "#283D50"
MUTED = "#ACC2D2"
MINT = "#49F6C1"
GOLD = "#FFBD53"
WHITE = "#F3F8FF"
RED = "#FF7464"


@lru_cache(None)
def font(px, face="bold"):
    names = {
        "bold": "lato/Lato-Black.ttf",
        "mono": "dejavu/DejaVuSansMono.ttf",
        "italic": "lato/Lato-BlackItalic.ttf",
        "reg": "lato/Lato-Regular.ttf",
    }
    p = Path("/usr/share/fonts/truetype") / names[face]
    return (
        ImageFont.truetype(str(p), px)
        if p.exists()
        else ImageFont.load_default(size=px)
    )


def draw_text(canvas, x, y, s, size, color=WHITE, face="bold", anchor="lm"):
    canvas.text((x, y), str(s), font=font(size, face), fill=color, anchor=anchor)


def telemetry(base, a, actor, audit, frame, **strategy):
    kart = base.world.karts[base.kart_ix]
    return dict(
        frame=frame,
        t=round(base.world.time, 4),
        rank=kart.position,
        metres=round(audit.prev_dist, 3),
        passes=len(audit.events),
        v=round(kart.speed * 3.6, 3),
        **strategy,
        offset=round(actor.driver.offset, 4),
        road=int(kart.is_on_road),
        steer=round(float(a["steer"][0]), 4),
        gas=float(a["acceleration"][0]),
        brake=a["brake"],
        nitro=a["nitro"],
        fire=a["fire"],
        rescue=a["rescue"],
        drift=a["drift"],
    )


def kart_distances(base, audit):
    return {f"s{k.id}": round(audit.s[k.id], 3) for k in base.world.karts}


def row_data(base, obs, a, actor, audit, frame, *, categorical=False):
    row = telemetry(
        base,
        a,
        actor,
        audit,
        frame,
        line=LINES[actor.choice // 3],
        pace=PACES[actor.choice % 3],
    )
    return dict(
        **row,
        **{
            f"{'p' if categorical else 'q'}{i}": round(float(q), 5)
            for i, q in enumerate(actor.q if actor.q is not None else [0.0] * 9)
        },
        **kart_distances(base, audit),
    )


class Panel:
    def __init__(self, method, difficulty, seed, *, categorical=False):
        self.categorical = categorical
        self.method = method
        self.back = Image.new("RGB", (1600, 900), BG)
        d = ImageDraw.Draw(self.back)
        txt = partial(draw_text, d)
        d.rectangle((1280, 0, 1599, 899), PANEL)
        d.rectangle((1280, 0, 1283, 899), MINT)
        for i in range(3):
            x = 26 + i * 13
            d.polygon(
                [(x, 54), (x + 9, 54), (x + 20, 23), (x + 11, 23)],
                fill=[MINT, MINT, WHITE][i],
            )
        txt(87, 39, "STK RACING LAB", 32, WHITE, "italic")
        d.line((360, 20, 360, 56), LINE, 2)
        txt(387, 39, "LIGHTHOUSE", 20)
        txt(546, 39, "/  1 LAP   /   4 KARTS", 16, MUTED, "mono")
        txt(
            1252,
            39,
            f"AI LEVEL {difficulty}    /    SEED {seed}",
            17,
            MUTED,
            "mono",
            "rm",
        )
        txt(1308, 39, method, 24, MINT, "italic")
        d.line((1306, 76, 1576, 76), LINE, 2)
        txt(1308, 106, "POSITION", 15, MUTED, "mono")
        txt(1454, 106, "PASSES", 15, MUTED, "mono")
        txt(1308, 222, "SPEED", 15, MUTED, "mono")
        txt(1558, 280, "km/h", 22, MUTED, "reg", "rm")
        self._draw_policy_labels(d)
        txt(1308, 654, "STEERING", 15, MUTED, "mono")
        txt(1308, 760, "THROTTLE", 15, MUTED, "mono")
        for y in (199, 320, 420, 630):
            d.line((1306, y, 1576, y), LINE, 1)
        txt(27, 827, "LAP PROGRESS", 15, MUTED, "mono")
        txt(737, 827, "POSITION HISTORY", 15, MUTED, "mono")
        self.rank_log = []

    def render(self, frame, obs, actor, audit, row):
        out = self.back.copy()
        out.paste(Image.fromarray(frame), (0, 78))
        d = ImageDraw.Draw(out)
        txt = partial(draw_text, d)
        txt(
            1306,
            155,
            f"P{row['rank']}",
            57,
            MINT if row["rank"] == 1 else WHITE,
            "italic",
        )
        txt(1454, 155, f"{row['passes']}", 57, GOLD, "italic")
        txt(1512, 164, "/ 3", 21, MUTED)
        txt(1304, 271, f"{row['v']:.0f}", 72, WHITE, "italic")
        self._draw_policy(d, obs, actor, row)
        steer = row["steer"]
        txt(1575, 654, f"{steer:+.2f}", 17, WHITE, "mono", "rm")
        d.rounded_rectangle((1309, 692, 1574, 702), 5, LINE)
        d.line((1442, 685, 1442, 710), MUTED, 2)
        xt = int(1442 + steer * 131)
        d.line((1442, 697, xt, 697), MINT, 9)
        d.ellipse((xt - 8, 689, xt + 8, 705), WHITE)
        txt(1575, 760, f"{row['gas']:.0%}", 17, WHITE, "mono", "rm")
        d.rounded_rectangle((1309, 789, 1574, 799), 5, MINT if row["gas"] else LINE)
        for j, key in enumerate(("brake", "drift", "nitro", "fire")):
            x = 1308 + 69 * j
            d.rounded_rectangle((x, 833, x + 60, 869), 5, GOLD if row[key] else BG)
            txt(x + 30, 851, key.upper(), 14, BG if row[key] else MUTED, "mono", "mm")
        ratio = max(0.0, min(1.0, row["metres"] / audit.length))
        txt(
            680,
            827,
            f"{row['metres']:.0f} / {audit.length:.0f} m",
            16,
            WHITE,
            "mono",
            "rm",
        )
        d.rounded_rectangle((27, 854, 680, 864), 5, LINE)
        if ratio > 0.001:
            d.rounded_rectangle((27, 854, 27 + int(653 * ratio), 864), 4, MINT)
        if not self.rank_log or row["rank"] != self.rank_log[-1][1]:
            self.rank_log.append((row["t"], row["rank"]))
        scale = 464 / max(45, row["t"])
        for j in range(4):
            y = 847 + 10 * j
            d.line((737, y, 1201, y), LINE, 1)
        for idx, (t, rank) in enumerate(self.rank_log):
            following = (
                self.rank_log[idx + 1]
                if idx + 1 < len(self.rank_log)
                else (row["t"], row["rank"])
            )
            y = 837 + rank * 10
            x = 737 + int(scale * following[0])
            d.line((737 + int(t * scale), y, x, y, x, 837 + following[1] * 10), MINT, 3)
        txt(1252, 859, f"P{row['rank']}", 21, WHITE, "italic", "rm")
        if audit.events and 0 <= row["t"] - audit.events[-1]["confirmed_s"] < 1.0:
            txt(1252, 827, "PASS CONFIRMED", 16, GOLD, "mono", "rm")
        return out

    def _draw_policy_labels(self, d):
        txt = partial(draw_text, d)
        txt(1308, 342, "LINE OFFSET   /   PACE", 15, MUTED, "mono")
        txt(
            1308,
            440,
            "ACTION PROBABILITIES" if self.categorical else "ACTION VALUES",
            15,
            MUTED,
            "mono",
        )
        for i, pace in enumerate(PACES):
            txt(1395 + i * 73, 474, pace.upper(), 12, MUTED, "mono", "mm")
        for j, line in enumerate(LINES):
            txt(1308, 508 + j * 42, line.upper(), 12, MUTED, "mono")

    def _draw_policy(self, d, obs, actor, row):
        txt = partial(draw_text, d)
        running = obs["phase"] >= 2
        mode = (
            f"{row['line'].upper()}  /  {row['pace'].upper()}"
            if running
            else "ON THE GRID"
        )
        txt(1308, 382, mode, 23, MINT, "italic")
        for i in range(9):
            j, k = divmod(i, 3)
            x, y = 1361 + k * 73, 490 + j * 42
            selected = i == actor.choice and running
            d.rounded_rectangle(
                (x, y, x + 68, y + 36), 5, fill=MINT if selected else BG
            )
            value = "--"
            if actor.q is not None:
                value = f"{actor.q[i]:.1%}" if self.categorical else f"{actor.q[i]:.1f}"
            txt(x + 34, y + 18, value, 15, BG if selected else WHITE, "mono", "mm")


def rgb(base):
    return np.array(base._stk.race.render_data[0].image, copy=True)
