# STK Racing Lab · 四车竞速强化学习

[**打开交互回放**](https://gavinqzhang.github.io/stk-racing-lab/) · [逐场策略对比](https://gavinqzhang.github.io/stk-racing-lab/compare.html) · [70 秒项目短片](https://gavinqzhang.github.io/stk-racing-lab/media/showcase.mp4) · [English](README.md) · [实验复现](docs/reproduce.md)

**第四位发车，对战三辆内置 AI，跑完 Lighthouse 一圈。** 网络每 0.3 秒选择一次走线和速度档，几何控制器每 0.1 秒修正转向、漂移与氮气。输入来自 SuperTuxKart 1.5 的结构化观测，追车镜头供观众观看。

[![终点前 1.66 秒夺回第一，点击打开可交互的完整回放](media/pass.gif)](https://gavinqzhang.github.io/stk-racing-lab/)

> 比赛计时 35.44 秒，红车重新升到第一，距冲线只剩 1.66 秒。点击超车事件可回看争夺过程，拖动曲线可查看车速、九个动作价值和相对每名对手的距离。这一场从独立的 [48 场录像候选](results/camera.csv) 中选出。

[完整一圈](https://gavinqzhang.github.io/stk-racing-lab/media/full-race.mp4) · [失利复盘](https://gavinqzhang.github.io/stk-racing-lab/media/benchmark.mp4) · [逐帧数据](media/full-race.csv) · [下载 Double DQN 车手](https://gavinqzhang.github.io/stk-racing-lab/agents/stk-racing-lab.zip)

## 强化学习带来了什么？

难度 1 的独立主测试中，Double DQN **30 场全部完赛，每场至少一次确认超车，18 场夺冠**。把相同发车位交给内置 AI，只有 6 场夺冠。调优过的固定规则同样拿到 18 场冠军，说明底层驾驶能力对比赛结果有很大影响。

| 同车同起点，配对 30 场 | 冠军 | 平均名次 ↓ | 场均确认超车 ↑ | 平均用时 ↓ |
| --- | ---: | ---: | ---: | ---: |
| **Double DQN** | **18** | **1.80** | **2.67** | **39.75 秒** |
| 调优固定规则 | 18 | 1.83 | 2.50 | 39.92 秒 |
| 内置 AI | 6 | 2.43 | 1.97 | 41.86 秒 |
| 均匀随机战术 | 2 | 2.73 | 1.83 | 42.16 秒 |
| 中心线追踪 | 0 | 3.60 | 1.03 | 45.71 秒 |

[超车判定代码](src/metrics.py)逐个追踪对手。先落后，再领先超过 0.5 米且名次更好，保持至少 1 秒才算。救援和进度突跳会打断判定，每个对手最多计一次。统计包含借助道具或对手失误形成的领先。即使拿到超车记录，也可能在终点前被反超。

![难度 1 主测试的冠军数和平均名次](media/race-results.png)

### 三个相互独立的问题

1. **训练有用吗？** 录像种子上，未训练的初始网络也能获胜。于是用同一底层控制器和 150 个配对种子复测三组一步网络，训练前后平均胜率从 16.0% 提升到 54.2%。增量为 38.2 个百分点，95% 配对自助法区间为 +33.3 至 +43.3。[原始对照](results/initial_summary.csv) · [差值区间](results/initial_paired.csv)
2. **能稳定击败强规则吗？** 扩展至 150 场后，部署模型赢 87 场，规则赢 95 场。胜率相差 −5.3 个百分点，区间为 −14.7 至 +4.0。现有数据无法证明学习策略稳定胜过强规则。[逐场记录](results/races.csv) · [配对比较](results/paired.csv)
3. **策略会看对手吗？** 在 3,984 个相同状态上，单独遮住 12 维对手输入，2,262 次动作发生变化。但从头训练时，完整输入没有显示明确的胜率优势。完整输入下，回报由一步延长到五步，平均胜率下降 11.3 个百分点。[动作记录](results/decisions.csv) · [消融图](media/ablation.png)

区间以比赛种子为重采样单位，条件是这批已训练的模型。只有三次独立初始化，不能据此推断所有训练的波动。由于发现[同进程反复重置会出现差异](results/repeatability.csv)，正式评测均为每场单独启动一个进程。

## 换赛道与提高难度

- **跨赛道测试**　沿用原权重和控制器，在庄园和雪峰各跑 30 场，全部完赛，分别夺冠 18 次和 17 次。固定规则分别赢了 22 次和 25 次。[分赛道结果](results/probe_summary.csv)
- **独立走线实验**　冻结网络，用交叉熵方法搜索 37 个底层控制参数。新测试集中，难度 1 胜场从 54/100 变为 65/100，配合同样走线的固定规则也赢 65 场。难度 2 从 25 胜变为 36 胜。[研究设计](docs/line-study.md) · [800 场记录](results/line/test.csv) · [专用车手包](https://gavinqzhang.github.io/stk-racing-lab/agents/lighthouse.zip)
- **高难度训练**　原版 Double DQN 只在难度 1 训练，升到难度 2 时赢了 7/30 场。[进阶实验](docs/sprint-protocol.md)用 PPO 和离散 SAC 比较混合训练与逐级提高难度。两档比赛的数量、对手和种子相同。[训练代码](scripts/train_sprint.py) · [选模代码](scripts/sprint_eval.py)

## 跑一场比赛

使用 Linux x86-64、Python 3.11 和 [SuperTuxKart 1.5 数据包](https://supertuxkart.net/Download)。环境变量指向包含 `data/supertuxkart.1.5` 的目录。若游戏目录与仓库并列，且名称为 `SuperTuxKart-1.5-linux-x86_64`，可省去设置路径的一行。已训练车手用 NumPy 推理。

```bash
git clone https://github.com/GavinQZhang/stk-racing-lab.git
cd stk-racing-lab
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-play.txt
export SUPERTUXKART_DATADIR=/path/to/SuperTuxKart-1.5-linux-x86_64
python -m scripts.smoke
python -m scripts.play --seed 9000 --trace runs/race.csv
```

有图形桌面、Tk 和 OpenGL 时可以实时观看。直接双击 `index.html` 则可离线回放，保留相邻的 `media/` 文件夹即可。

```bash
python -m scripts.play --live --fps 30 --seed 12041
python -m scripts.play --difficulty 2 --profile results/line/profile.json --seed 9000
```

| 想了解的部分 | 入口 |
| --- | --- |
| 车辆怎样看到赛道和对手 | [特征与纯追踪](src/driver.py) · [推理](src/policy.py) · [奖励与计分](src/metrics.py) |
| 网络如何更新 | [经验回放与 Double DQN](src/qnet.py) · [PPO 与离散 SAC](src/actor_critic.py) |
| 原始 12 组实验如何选模 | [实验协议](docs/protocol.md) · [逐回合记录](results/training) · [模型清单](checkpoints/manifest.json) |
| 如何重新训练和录制 | [完整命令](docs/reproduce.md) · [训练曲线](media/learning.png) · [遥测曲线](media/telemetry.png) |
| 如何验证结果 | [自动核验](scripts/verify.py) · [测试](tests) · [引擎、美术和研究资料来源](docs/credits.md) |

主测试每秒推进 10 步。展示赛的每个控制指令对应三个 1/30 秒的模拟子步，开启渲染或改变步长可能改变轨迹。[第一个测试种子](media/benchmark.json)的 10 Hz 渲染复跑和无渲染评测都为第四名，用时相差 0.057 秒。统计表仅采用无渲染评测。
