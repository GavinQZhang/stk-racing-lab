"""Generate bilingual WebVTT sidecars from the three published edit lists.

Offsets refer to output frames. The race clock may be paused, slowed or jump
between cuts. These captions are for the archived shots only.
"""

import argparse
import json
import textwrap
from pathlib import Path

from scripts.story import check

LANGUAGES = ("zh-CN", "en")
FRAMES = {"finish": 600, "horizon": 450, "story": 2460}


def script(stem, shots):
    if stem == "finish":
        return {
            "chase": [
                (0, "困难组，红车仍在第四。", "Hard mode. Red is fourth."),
                (
                    46,
                    "升到第三。每名对手最多记一次确认超车。",
                    "Up to third. Each rival counts for at most one confirmed pass.",
                ),
                (
                    192,
                    "追到第二，继续追赶领头车。",
                    "Now second, closing in on the leader.",
                ),
                (303, "红车第一次领跑。", "The red kart takes the lead."),
                (374, "蓝车反超。", "Blue fights back."),
            ],
            "sprint": [
                (
                    0,
                    "并排冲刺，画面放慢到三分之一。",
                    "Side by side at one-third speed.",
                ),
                (
                    93,
                    "冲线前 0.31 秒，红车重回第一。",
                    "Red retakes first with 0.31 s to go.",
                ),
            ],
        }
    if stem == "horizon":
        return {
            "lead-in": [
                (
                    0,
                    "同一组起点，分别试抬油档和巡航档。",
                    "Two matched runs. Lift on the left, cruise on the right.",
                )
            ],
            "fixed-pace": [
                (
                    0,
                    "沿基准线，各保持一个速度档。",
                    "Both keep their pace on the baseline.",
                ),
                (
                    70,
                    "巡航领先 3.72 米。",
                    "Cruise leads by 3.72 m.",
                ),
            ],
            "feedback": [
                (
                    0,
                    "交回策略，巡航组短暂停下。",
                    "Policy resumes. Cruise briefly stops.",
                ),
                (
                    66,
                    "抬油组升到第二，比赛还在继续。",
                    "Lift moves into second. The race continues.",
                ),
                (
                    159,
                    "3 秒时抬油领先 40.41 米。",
                    "At 3 s, lift leads by 40.41 m.",
                ),
            ],
        }
    check(stem == "story", "Unknown film")
    first = shots["test1"]["test_wins"]
    hard = shots["test2"]["test_wins"]
    check(
        [r[1:] for r in first] == [[18, 30], [18, 30], [6, 30], [2, 30]],
        "Changed DDQN panel",
    )
    check(
        len(hard) == 3 and all(r[2] == 150 and 0 <= r[1] <= r[2] for r in hard),
        "Changed specialist panel",
    )
    check(
        shots["duel"]["method"] == shots["test2"]["method"] == "sac-mixed-vote",
        "Recheck the level-2 captions",
    )
    wins, rule, ai = (r[1] for r in hard)
    return {
        "launch": [
            (
                0,
                "红车从第四位发车，对战三名内置 AI。",
                "Double DQN starts fourth against three native AI karts.",
            )
        ],
        "pass": [
            (
                0,
                "领先超过半米并保持一秒，才计入超车。",
                "A pass needs a lead above 0.5 m for one second.",
            )
        ],
        "charge": [
            (
                0,
                "连超两辆，红车首次领跑。",
                "Two more passes put the red kart in the lead.",
            )
        ],
        "finish": [
            (0, "最后的直道上，蓝车暂时领先。", "Blue leads on the final straight."),
            (
                82,
                "红车在冲线前 1.66 秒重回第一。",
                "Red retakes first with 1.66 s to go.",
            ),
        ],
        "policy": [
            (
                0,
                "网络每 0.3 秒选择走线和速度档。",
                "Every 0.3 s the network picks a line and a pace.",
            ),
            (
                113,
                "控制器每 0.1 秒修正转向、漂移和氮气。",
                "The controller adjusts steering, drift and nitro every 0.1 s.",
            ),
        ],
        "setback": [
            (
                0,
                "相同车手换个种子，超车后仍以第四完赛。",
                "The same driver passes a rival on another seed but finishes fourth.",
            )
        ],
        "test1": [
            (
                0,
                "难度 1 配对测试，内置 AI 赢 6 场，随机战术赢 2 场。",
                "Level 1, 30 races. Native AI wins six, random tactics two.",
            ),
            (
                105,
                "Double DQN 和固定规则各赢 18 场。",
                "Double DQN and the fixed rule each win 18.",
            ),
        ],
        "duel": [
            (
                0,
                "难度 2 同时改变对手和车辆物理。",
                "Level 2 changes both opponents and kart physics.",
            ),
            (
                96,
                "资格赛选出了离散 SAC 组合车手。",
                "A discrete SAC ensemble won qualification.",
            ),
        ],
        "test2": [
            (
                0,
                f"困难组配对 150 场，专项车手赢 {wins} 场。",
                f"In 150 paired hard races, the specialist wins {wins}.",
            ),
            (
                96,
                f"同组固定规则赢 {rule} 场，内置 AI 赢 {ai} 场。",
                f"The Sprint rule wins {rule} and native AI wins {ai}.",
            ),
        ],
        "world": [
            (
                0,
                "另一名车手训练时用世界模型预测未来四步。",
                "Another driver trains with four-step world model forecasts.",
            ),
            (
                108,
                "实跑时策略网络直接选战术。",
                "In a race, the policy picks tactics directly.",
            ),
        ],
        "fork": [
            (
                0,
                "九次引擎实跑，核对分岔前的观测和动作。",
                "Nine engine runs share the same observed history.",
            ),
            (
                108,
                "每个分支固定一项战术，执行四次。",
                "Each holds one tactic for four decisions.",
            ),
            (
                180,
                "交回策略。绿框是最初的首选。",
                "The policy resumes. Green marks its first choice.",
            ),
        ],
        "pair": [
            (
                0,
                "左边是策略首选，右边是对照。",
                "The policy's pick is on the left, the comparison on the right.",
            ),
            (
                142,
                "按实测回报差选择对照。短期回报无法判定整场胜负。",
                "We picked the widest measured gap. This score covers only 1.2 s.",
            ),
        ],
        "flag": [
            (
                0,
                "回到展示赛，红车在终点前夺回第一。",
                "Back in the selected race, red retakes first.",
            )
        ],
        "links": [
            (
                0,
                "回看比赛，尝试战术，核对逐场数据。",
                "Replay the lap, try a tactic or check the race logs.",
            )
        ],
    }


def cues(stem, plan):
    """Return [start seconds, end seconds, Chinese, English] for offline players."""
    check(
        plan["fps"] == 30 and plan["frames"] == FRAMES[stem], "Unexpected film length"
    )
    blocks = script(stem, {c["shot"]: c for c in plan["cuts"]})
    check(list(blocks) == [c["shot"] for c in plan["cuts"]], "Recheck the edit order")
    points = []
    at = 0
    for cut in plan["cuts"]:
        check(cut["output_first"] == at, "Missing or overlapping shot")
        for offset, zh, en in blocks[cut["shot"]]:
            check(0 <= offset < cut["output_frames"], "Cue outside shot")
            points.append((at + offset, zh, en))
        at += cut["output_frames"]
    check(at == plan["frames"], "Missing final frames")
    rows = []
    for (start, zh, en), end in zip(
        points, [p[0] for p in points[1:]] + [at], strict=True
    ):
        check(end > start and zh and en, "Empty caption")
        rows.append([round(start / 30, 3), round(end / 30, 3), zh, en])
    return rows


def clock(seconds):
    ms = round(seconds * 1000)
    minutes, remainder = divmod(ms, 60000)
    return f"00:{minutes:02d}:{remainder // 1000:02d}.{remainder % 1000:03d}"


def vtt(rows, language):
    data = ["WEBVTT", ""]
    for start, end, *text in rows:
        cue = text[LANGUAGES.index(language)]
        check("-->" not in cue and "<" not in cue, "Unexpected markup")
        if language == "en":
            cue = textwrap.fill(cue, width=42, break_on_hyphens=False)
        data.extend([f"{clock(start)} --> {clock(end)}", cue, ""])
    return "\n".join(data)


def build(folder, dest, films, verify=False):
    if not verify:
        dest.mkdir(exist_ok=True, parents=True)
    result = {}
    for name in films:
        data = json.loads((folder / f"{name}.json").read_text())
        result[name] = rows = cues(name, data)
        for lang in LANGUAGES:
            path = dest / f"{name}.{lang}.vtt"
            encoded = vtt(rows, lang).encode("utf-8")
            if verify:
                check(path.read_bytes() == encoded, f"Rebuild {path.name}")
            else:
                path.write_bytes(encoded)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--dest", type=Path)
    p.add_argument("--films", nargs="+", choices=FRAMES, default=list(FRAMES))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    media = args.root / "media"
    build(media, args.dest or media, args.films, args.verify)
