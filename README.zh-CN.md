# STK Racing Lab · 四车竞速强化学习

[**42 秒看两次逆袭**](https://gavinqzhang.github.io/stk-racing-lab/media/podium.mp4) · [逐步看车手决策](https://gavinqzhang.github.io/stk-racing-lab/sectors.html) · [自己指挥一圈](https://gavinqzhang.github.io/stk-racing-lab/challenge.html) · [千场对战](https://gavinqzhang.github.io/stk-racing-lab/compare.html?p=cup&d=2) · [English](README.md) · [复现方法](docs/reproduce.md)

**第四位发车，一圈内追过三名内置 AI。** [推荐车手](https://gavinqzhang.github.io/stk-racing-lab/agents/sectors.zip)在 SuperTuxKart 1.5 灯塔赛道难度 2 的独立杯赛中赢得 **801/1,000 场**，完成 1,000 场，有 813 场确认超越了全部三名对手。三个 PPO 策略在每圈八处读取车况、对手和道具信息，共同选择战术。底层控制器每秒修正十次转向，追车镜头只供观众观看。

[![点击看 42 秒实录，红车夺回第一，1.09 秒后冲线](media/podium.jpg)](https://gavinqzhang.github.io/stk-racing-lab/media/podium.mp4)

**末位追到第一，跌回末位，再夺冠。** 比赛计时 34.7417 秒重回第一，35.8286 秒冲线。实录来自 40 个录像候选起点中的首选。片尾统计是[分段专项](docs/sectors.md)，下面的杯赛另用一批新场景。[八次决策逐个看](https://gavinqzhang.github.io/stk-racing-lab/sectors.html) · [镜头与同次遥测](docs/recordings.md) · [82 秒项目短片](https://gavinqzhang.github.io/stk-racing-lab/media/story.mp4)

## 灯塔杯

[12 个车手包](agents)各跑 256 场资格赛，其中两个包内容相同。分段 PPO [sectors.zip](agents/sectors.zip) 以 **199/256 胜**入选。锁定推荐车手后，再让每个包和三组对照各跑 1,000 个新起点。沿用同样的转向和道具逻辑、各段固定选默认项的 Safe 赢了 **748 场**，同位置内置 AI 赢了 **260 场**。其中 95 场只有分段 PPO 赢，42 场只有 Safe 赢。胜率差 **+5.3 个百分点**，配对 95% 区间为 +3.0 至 +7.6。区间衡量已训练车手在同一赛道不同起点的波动。

[![资格赛、全部测试成绩及与 Safe 的配对比较](media/cup.png)](https://gavinqzhang.github.io/stk-racing-lab/compare.html?p=cup&d=2)

早先的分段专项为 796 胜对 743 胜，恰好也相差 53 胜。两批测试的引擎种子没有交集，用的是同一组冻结车手。这只能验证换起点后能否复现，重新训练时还会有额外波动。

[选拔规则和限制](docs/cup.md) · [15,000 场原始记录](results/cup/test.csv) · [跑一场比赛](#跑一场比赛) · [在 300 米弯道改一次选择](https://gavinqzhang.github.io/stk-racing-lab/sectors.html#turn)

## 三个可以复核的结果

- **能否战胜同一驾驶层的固定规则？** [混合难度 SAC](agents/level-2.zip) 在专项资格赛中出线，随后在难度 2 独立测试胜出 **100/150**，对照规则赢 69 场，内置 AI 赢 37 场。两种驾驶方式都赢 54 场，只有 SAC 赢 46 场，只有规则赢 15 场。胜率净差 +20.7 个百分点，配对 95% 区间为 +11.3 至 +30.7。[选模及全部参赛者](docs/sprint-protocol.md)
- **示范能否节省 PPO 训练？** 使用已有老师，三个初始化均在 48 场训练后通过连续筛选。用满 1,536 场预算后，示范组困难场景平均胜率 **61.7%**，直接 PPO 为 49.7%。额外代价包括老师训练、筛选和更高的离道比例。[计时与成本](docs/imagination.md)
- **模型预测更准，车手为什么变慢？** 在一次退化中，模型误判了抬油后的状态价值。改变这项训练目标后，第 8 批在新赛局里从 189/576 胜提高到 283/576 胜。净增的 94 胜中，88 胜来自同一次初始化。[中文复盘](docs/regression.zh-CN.md) · [可交互干预](https://gavinqzhang.github.io/stk-racing-lab/failure.html)

## 试着改变一个弯

打开[车队指挥挑战](https://gavinqzhang.github.io/stk-racing-lab/challenge.html)，点「PPO 托管」。车手从第四位出发，35.1396 秒夺冠。再点第 4 个决策点，选第三条路线，之后重新交给 PPO。它在第 7 处也改变了决定，[这次 33.1809 秒冲线](https://gavinqzhang.github.io/stk-racing-lab/challenge.html?plan=02020020)。如果把余下四处的选择全部固定，成绩是[另一条分支的 33.4030 秒](https://gavinqzhang.github.io/stk-racing-lab/challenge.html?plan=02020000)。

八处各三选一，全部 [6,561 条路线](docs/challenge.md) 都在同一个起点用游戏引擎跑过。网页回放真实测量，地图与车辆是示意图。[分段 PPO 实录](https://gavinqzhang.github.io/stk-racing-lab/sectors.html)则来自另一次专门录像，可逐个查看八次选择的概率。

**为什么没学成每次都晚转？** 人工改线在 32 个开发场景里从 21 胜升到 28 胜。它是从 16 种单点修改里挑出来的。换成 1,000 个测试场景，其余七处沿用默认选项，只改这一个弯就从 743 胜变为 725 胜。让分段 PPO 自选，它只在 80 场用了这条线，总计 796 胜。禁用该选项后赢 795 场，强制使用赢 768 场。[五组配对复跑与适用范围](docs/free-line.md)

**没有预设路线会怎样？** 在已会驾驶的控制器上，让策略搜索算法只看整圈回报，同时调整 44 个目标偏移。一次完整训练在 314–338 米学到平均向左 2.26 米，和人工方案向右 1.65 米相反。512 场配对测试中，整圈学习方案赢 373 场，原控制器赢 370 场。只把这个弯附近四处偏移恢复为零，赢了 395 场。这个局部改动拖累了这次训练得到的路线。[走线图](media/line-probe.png) · [训练记录与配对区间](docs/line-probe.md)

## 一次决策，九条分支

**只看接下来 1.2 秒，会选错吗？** [15 秒双画面对照](media/horizon.mp4)里，两辆车都沿基准线跑。抬油组在 1.2 秒时落后 3.72 米，交回同一策略后，到第 3 秒已经领先 40.41 米。这里比较的是两个分支的赛道进度，片段结束时比赛仍在继续。这个例子按结果选取。[抬油档与巡航档](docs/horizon.md)同时改变油门、制动阈值、漂移和氮气许可。

这种反转有多常见？另取 192 个起点，抬油档在 118 处先落后，到第 3 秒有 9 处反超。把这 9 对跑到终点，7 对两边都赢，2 对两边都输。[全部 1,728 场复跑](docs/horizon.md) · [逐个起点看结果](media/horizon.png)

到 [300 米弯道](https://gavinqzhang.github.io/stk-racing-lab/choices.html?scene=fork-bend)试一次。先选走线和速度，再看车手怎么选。画面来自游戏引擎录制的九次分支，世界模型只预测每种选择的回报。九个分支在分岔前共享相同的观测和动作历史。[对齐与筛选过程](docs/choices.md)

## 早期 Double DQN 学到了什么？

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

### 初版 Double DQN 的最后一次反超

> 比赛计时 35.44 秒，红车重新升到第一，距冲线只剩 1.66 秒。点击超车事件可回看争夺过程，拖动曲线可查看车速、九个动作价值和相对每名对手的距离。这一场从独立的 [48 场录像候选](results/camera.csv) 中选出。

[完整一圈](https://gavinqzhang.github.io/stk-racing-lab/media/full-race.mp4) · [失利复盘](https://gavinqzhang.github.io/stk-racing-lab/media/benchmark.mp4) · [逐帧数据](media/full-race.csv) · [下载 Double DQN 车手](https://gavinqzhang.github.io/stk-racing-lab/agents/stk-racing-lab.zip) · [动图](media/pass.gif)

## 示范和世界模型能节省多少训练？

同一驾驶层下，每种方法训练三次，每次 1,536 场。筛选要求连续两个检查点同时达到完赛率和胜率门槛。另用 100 个新场景，在相同难度和发车条件下比较。

| 训练方法 | 三次训练首次连续达标时的场数 | 难度 2 预算用满后的合计胜场 | 筛选出的单个车手 |
| --- | --- | --- | --- |
| 直接 PPO | 768、1,152、1,536 | 149 / 300 | [60 / 100](agents/ppo-short.zip) |
| 示范预训练接 PPO | 48、48、48 | **185 / 300** | [59 / 100](agents/clone.zip) |
| 可微世界模型 | 48、48、未达标 | 134 / 300 | [59 / 100](agents/world.zip) |
| 世界模型接 PPO | 48、48、1,536 | 137 / 300 | [50 / 100](agents/warm.zip) |

有现成 Double DQN 老师时，示范组最快通过筛选，独立测试有两次初始化仍满足门槛。它的最终平均胜率比 PPO 高 12.0 个百分点，按赛局配对的 95% 区间为 +3.7 至 +20.3 个百分点，离道比例从约 3.1% 上升到 4.9%。每行右侧是提前选定的单个模型。三次训练无法精确估计重新训练的波动。

示范组的 48 场含 24 场示范，有效训练耗时约 19–21 秒，另计老师的历史训练和 192 场筛选。世界模型接 PPO 的两次早期达标都发生在交接前。[计时和独立测试](docs/imagination.md) · [逐模型成绩](results/efficiency/summary.csv) · [配对区间](results/efficiency/paired.csv)

## 当预测更准，车手却更慢

[![困难组第四位发车，在自己冲线前 0.31 秒重回第一](media/finish.gif)](https://gavinqzhang.github.io/stk-racing-lab/world.html)

**冲线前 0.305 秒夺回第一。** 世界模型车手在 37.2417 秒重回第一，37.5469 秒冲线。这个间隔量的是它自己从夺回领先到完赛的时间。36 个录像种子预选后实录五场，展示第五场。动图为三分之一速度回放。[逐帧证据](docs/recordings.md)

[20 秒冲刺](media/finish.mp4) · [同步动作回放](https://gavinqzhang.github.io/stk-racing-lab/world.html) · [困难组 SAC 实录](https://gavinqzhang.github.io/stk-racing-lab/hard.html) · [你来选战术](https://gavinqzhang.github.io/stk-racing-lab/choices.html) · [训练计时](https://gavinqzhang.github.io/stk-racing-lab/lab.html?view=time)

[打开中文复盘](docs/regression.zh-CN.md) · [下载包中的交互实验](failure.html) · [英文方法与复现](docs/directions.md)

另一个车手 world-37 借鉴 SuperMimic 的在线可微训练思路。在一组筛选赛中，它从 **57/96 胜掉到 5/96 胜**，后来恢复到 57 胜。固定 11,628 个实录窗口，0.9 秒后的状态预测误差下降 11.9%。为什么它反而慢了 3.07 秒？

1. **互换策略。** 保留低谷时的走线，让早期网络接管速度，恢复到 62 胜。反过来只恢复走线，只有 6 胜。
2. **拆解低速档。** 768 场引擎干预里，单独恢复起漂许可得到 41 胜，只改油门与制动阈值得到 12 胜。低速档同时改变了多条控制规则。
3. **检查模型。** 在 192 个相同局面各强制执行九个动作。第 8 批在基准线上给低速档的平均优势为 +0.102。沿用相同动作和价值网络，把四步预测换成实测状态和奖励，结果为 −0.084。只改变一次动作后接回早期策略跑到终点，差值区间跨过零。

![世界模型退步、速度决策互换和控制器分解](media/regression.png)

这是事后选择的单次训练诊断。保持四步想象长度不变，从第 5 批开始去掉末端价值，第 8 批在新场景上平均多赢 16.3 个百分点，配对 95% 区间为 +11.3 至 +21.4。[干预结果和局限](docs/tail.md)在解压后的目录打开 `failure.html` 可逐场查看两档难度的结果，切换控制器规则，比较六个检查点的模型评分和引擎实测。

## 换赛道与提高难度

- **跨赛道测试**　沿用原权重和控制器，在庄园和雪峰各跑 30 场，全部完赛，分别夺冠 18 次和 17 次。固定规则分别赢了 22 次和 25 次。[分赛道结果](results/probe_summary.csv)
- **独立走线实验**　冻结网络，用交叉熵方法搜索 37 个底层控制参数。新测试集中，难度 1 胜场从 54/100 变为 65/100，配合同样走线的固定规则也赢 65 场。难度 2 从 25 胜变为 36 胜。[研究设计](docs/line-study.md) · [800 场记录](results/line/test.csv) · [专用车手包](https://gavinqzhang.github.io/stk-racing-lab/agents/lighthouse.zip)
- **高难度训练**　原版 Double DQN 只在难度 1 训练，升到难度 2 时赢了 7/30 场。改变难度会同时影响对手行为和车辆物理。[进阶实验](docs/sprint-protocol.md)用 PPO 和离散 SAC 比较混合训练与逐级提高难度，两种日程使用相同的一组比赛。[训练代码](scripts/train_sprint.py) · [选模代码](scripts/sprint_eval.py)

**升难度后继续训练是否值得？** 给三个难度 1 的 PPO 车手各追加 768 场。直接转练难度 2，平均胜率从 37.7% 增至 47.0%。继续在难度 1 练同样场数，难度 2 胜率为 40.3%。两种训练安排相差 6.7 个百分点，配对 95% 区间为 −1.0 至 +14.3，尚难区分。[五组训练和两次检查](docs/transfer.md) · [保留能力与胜率差](media/transfer.png) · [选出的 PPO 车手](agents/adapt.zip)

## 跑一场比赛

使用 Linux x86-64、Python 3.11 和 [SuperTuxKart 1.5 数据包](https://supertuxkart.net/Download)。环境变量指向包含 `data/supertuxkart.1.5` 的目录。若游戏目录与仓库并列，且名称为 `SuperTuxKart-1.5-linux-x86_64`，可省去设置路径的一行。已训练车手用 NumPy 推理。

```bash
git clone https://github.com/GavinQZhang/stk-racing-lab.git
cd stk-racing-lab
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-play.txt
export SUPERTUXKART_DATADIR="${SUPERTUXKART_DATADIR:-$PWD/../SuperTuxKart-1.5-linux-x86_64}"
python -m scripts.smoke
python -m scripts.play --method cup --seed 70310 --trace runs/race.csv
python -m scripts.cup_rematch --seed 70310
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
| 如何验证结果 | [自动核验](scripts/verify.py) · [从第四位实跑下载版车手](scripts/check_agents.py) · [测试](tests) · [资料来源](docs/credits.md) |

主测试每秒推进 10 步。展示赛的每个控制指令对应三个 1/30 秒的模拟子步，开启渲染或改变步长可能改变轨迹。[第一个测试种子](media/benchmark.json)的 10 Hz 渲染复跑和无渲染评测都为第四名，用时相差 0.057 秒。统计表仅采用无渲染评测。
