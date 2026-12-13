# Gaming_project

四人暗拍模拟器位于 `auction_sim/`。运行方式、四 Bot 批跑和代码结构见[拍卖实验室 README](auction_sim/README.md)。

## 训练竞技场

**小组共用一个模型池时，只需一台电脑启动服务。** 其他组员用浏览器打开主机发来的地址，进入「训练竞技场」，输入主机终端显示的管理口令。各自在本机启动服务会得到各自的模型池。`git pull` 只更新项目代码，换机续训请按[检查点交接步骤](auction_sim/arena/TRANSFER.md)操作。

### 主机启动

首次获取代码用 `git clone https://github.com/Yuxinyuan2009/Gaming_project.git`，进入 `Gaming_project` 目录。已有仓库就在根目录执行 `git pull --ff-only`。准备 Python 3.10 或更新版本、Python 开发头文件，以及终端能找到的 C++20 编译器（g++ 或 clang++）。首次运行引擎测试会自动编译。

```sh
python -m pip install numpy pybind11 torch
python -m unittest auction_engine.test_batch
python auction_sim/server.py --host 0.0.0.0
```

保持终端开启。主机用 `http://127.0.0.1:8765/arena.html`，同一局域网的组员将 `127.0.0.1` 换成主机的局域网 IPv4 地址，端口以终端输出为准。上传的 Python 代码会在主机上执行，管理口令只给可信组员，可通过 `AUCTION_ARENA_KEY` 配置。只在本机试验时，最后一条命令改用 `python auction_sim/server.py --open`，从大厅进入「训练竞技场」。

### 第一次跑通训练和评估

下面以全新模型池和 CPU 为例。提交任务时点「加入任务队列」，等当前任务完成再做下一步。示例局数只够检查流程，判断强弱时请增加评估局数。

1. **检查环境。** 在「评估与进化」点「新建评估」，选正式池、全组合，每个四人组合填 8 局。初始只有 4 个冻结的基准 Bot，任务应完成 8 局。此时可以评估，还没有可训练的模型。
2. **接入模型。** 组员先约定各自的上传者编号 1–4。把[模型协议](auction_sim/arena/MODELS.md)和[稀疏输入与动作](auction_engine/README.md)交给写模型的人或 AI。点「上传模型」，填编号和名称，初始化 Bot 数填 2，加入实验池，选择 `model.py` 和可选的 `config.json`，点「上传并初始化」。例如 1 号首次上传会得到 `1-1-1`、`1-1-2`，三段依次是上传者、该成员的第几次上传、该模型的第几个 Bot。
3. **训练。** 点「新建任务」，选「全池训练」→「实验池」→「随机匹配」。每批 64 局，训练 4 批，同一阵容连续 1 局，每批参与 Bot 数填 0，先不勾选训练后评估。在「并行与复现设置」选 CPU、32 个并行房间、种子 42。总计 256 局。在「Bot 池」→「实验池」确认两个新 Bot 的更新次数均为 4，正式池只陪练。
4. **独立评估。** 在「评估与进化」选实验池，点「新建评估」，确认参与池为实验池，选全组合，每组 16 局，种子 43。6 个 Bot 共有 15 种四人组合，合计 240 局。每个新 Bot 参加其中 10 种组合，所以榜单上各显示 160 局。点击 Bot 编号可按角色、仪器、仓库大小等查看分组表现。
5. **进入正式比赛。** 在「Bot 池」→「实验池」给选中的 Bot 点「转正式」。重新评估正式池，等全员评估状态均为「有效」再用「淘汰与复制」。若鲁棒性权重大于 0，还需完成全员鲁棒性测试。淘汰会保留历史，手动删除会清除对应 Bot 的记录。

如果上传或转正式时提示有待处理的任务，请检查「任务队列」。已暂停的任务也会锁定模型池，想保留进度就继续跑完。要与某个 Bot 实战，可回大厅在真人房间或「4 Bot 对战」中按编号选择。

### 训练与评估选项

| 使用场景 | 操作 |
|---|---|
| 接入新架构 | [模型协议与自定义训练](auction_sim/arena/MODELS.md) · [稀疏输入与动作](auction_engine/README.md) |
| 全组合训练 | 打乱四人组合，每组进行 c 局再同步更新参赛模型。n 个 Bot 训练 k 轮，共 C(n,4) × c × k 局。 |
| 随机匹配 | 每批共 c 局，结束时更新参赛模型。k 批共 c × k 局。连续局数从 1 到 c 可调，参与数填 0 使用整个池。 |
| 单独强化 | 每批固定目标，随机抽三名陪练，仅目标更新。实验池训练时，正式池充当冻结陪练。 |
| 评估与进化 | 按局均净收益减去两项加权惩罚排名。第一项为不同对手在场时的条件均值总体标准差，第二项为鲁棒性测试中目标的正收益降幅。评估期间冻结全部参数。 |
| 鲁棒性 | 挑战者副本仅优化自己的净收益。快速模式比较训练前后，严格模式比较等训练量的普通副本和针对性副本。两次测验使用相同的独立测试种子与对手。 |
| 回溯 | 从指定历史快照逐代单训，与当代最后一名幸存者在相同对手与测试种子下比局均净收益。达到门槛后晋级，失败后可从更早一代重试。 |
| 换电脑 | [保存、通过 Git LFS 或 ZIP 移交和恢复任务](auction_sim/arena/TRANSFER.md) |

训练进度写入 `auction_sim/build/arena/`，可通过 `AUCTION_ARENA_DIR` 更换目录。每个更新批次提交参数、优化器、进度和汇总计数。每约十万局记录累计和近期均值，暂停和结束时补点。每代保留进化前的权重快照。逐局数据在并行批次用完后释放。手动删除会清除该 Bot 的记录并保留模型编号计数，其他 Bot 已有的训练成果继续有效。

## 批量自我对弈

在仓库根目录运行以下命令。首次创建环境会用 g++ 或 clang++ 自动编译 C++20 扩展，需要 Python 开发头文件。编译缓存位于 `auction_sim/build/`。网页试玩无需安装这些训练依赖。

```bash
python -m pip install numpy pybind11 torch
python -m unittest auction_engine.test_batch
python -m unittest discover -s auction_sim
python bot_training/self_play.py --envs 256 --steps 16 --updates 3 --seed 42
```

独立脚本 `bot_training/self_play.py` 的四个席位共享一套 GRU Actor-Critic 参数，各自保存记忆。该脚本的旧模型使用 32 档报价和弃权选项。每局结算时将各席净收益除以一百万作为奖励，随后清空该局记忆。PyTorch 检测到 CUDA 时自动使用 GPU，也可指定 `--device cpu`。

`--envs` 是并行房间数，`--steps` 是每次更新前推进的决策阶段数。常规轮分仪器和竞价两个阶段。输出的 `completed` 是累计结算局数，`loss` 用于观察训练过程，对战强弱需要另外评测。每次运行从头训练，默认覆盖 `auction_sim/build/self-play/model.pt`，用 `--output` 区分实验。

| 代码 | 职责 |
| --- | --- |
| `auction_engine/auction.h`、`battle_rng.h` | C++ 生成货仓、执行技能和仪器、更新可见信息、推进竞价并结算 |
| `auction_engine/bindings.cpp`、`__init__.py` | 通过 pybind11 提供批量 NumPy 接口，读取现有图鉴和规则配置 |
| `bot_training/self_play.py` | PyTorch 批量推理、自我对弈、梯度更新和模型保存 |
| `auction_sim/bots/base.py`、`controllers.py` | 定义单席动作，装配网页及原有批跑使用的 Bot |

用 `env = AuctionEnvironment(n)` 创建原生环境，执行 `obs = env.reset(seed)` 初始化。每次调用 `obs, rewards, done = env.step(actions)`。观测为 `float32[n, 4, 74]`，包括阶段、角色、仪器、公开报价历史和可见藏品汇总，暂未编码逐件位置和完整棋盘。动作是连续的 `int64[n, 4]` 数组，0 表示跳过仪器或弃权，仪器编号从 1 起，竞价直接填金额。结算时 `rewards[n, 4]` 返回原始净收益，`done[n]` 标记已自动开新局的房间。

网页房间和原有四 Bot 对战继续使用 Python 规则。可用 `Auction(..., controllers={0: bot})` 为第 0 席指定控制器，该席需标记为 Bot。实现 `action, memory = bot.act(observation, memory)`，初始记忆为 `None`。按 `observation["phase"]` 返回 `UseInstrument(slot)` 或 `SkipInstrument()`、`Bid(amount)` 或 `Pass()`。单席接口的仪器槽沿用网页从 0 开始的编号。批量模型使用张量接口，保存的权重不会自动加入网页列表。

## Bot 代码位置

**初始手写 Bot**

- `auction_sim/bots/valuation.py`：手写估值和手写出价规则（`BotStrategy.estimate`、`bid_from_estimate`）。
- `auction_sim/bots/fixed_bid.py`：固定轮转 Bot。
- `auction_sim/bots/controllers.py` 按房间或对战配置创建对应的 Bot。

**训练版 Bot**

- 运行时推理：
  - `auction_sim/bots/learned.py`：加载训练估值模型并修正手写估价。
  - `auction_sim/bots/bid_policy.py`：加载训练出价策略并调整报价。
  - `auction_sim/bots/__init__.py`：`LEARNED_VERSIONS` / `BOT_MODES`，登记所有可选训练版。
  - `auction_sim/bots/controllers.py` 为训练版席位挂载估值和出价。
- 模型文件：`auction_sim/bots/learned_value*.json`、`auction_sim/bots/learned_bid*.json`。
- 训练脚本：
  - `bot_training/train_value.py`：训练估值修正。
  - `bot_training/train_bid.py`：在冻结估值上训练出价策略。
  - `bot_training/diagnose_bid.py`：按成交、盈利和轮次拆分出价策略的收益差。

训练脚本默认把输出写到 `auction_sim/build/training*/model.json` 和 `auction_sim/build/bid-training*/policy.json`。`build/` 不进入 Git；部署时把训练产物复制到 `auction_sim/bots/`，并在 `auction_sim/bots/__init__.py` 的 `LEARNED_VERSIONS` 里登记。

## 训练估价 Bot

在仓库根目录，用安装了 `numpy` 的 Python 运行：

```bash
python bot_training/train_value.py --train-matches 100000 --test-matches 5000 --seed 1210
```

脚本使用 Python 拍卖引擎，先按局采集训练数据，再在后续独立模拟的货仓上评估。默认输出到 `auction_sim/build/training/`，可用 `--output` 更改。

采集和评估会自动分块使用多个 Python 进程。估值拟合按种子顺序读取样本。可以用 `--workers 1` 跑单进程对照，也可以用 `--workers 8` 手动指定进程数。

- `train.jsonl` 每行记录一局中第 1 席某轮出价前的可见特征和真实货值。特征顺序见 `model.json`。
- `model.json` 保存训练后的岭回归参数。模型学习在手写估价的基础上加多少或减多少。
- `report.json` 记录按轮估价误差、局均净收益、拍得率和拍得后的出价超值比例。

网页房间和 **4 Bot 对战** 从 `auction_sim/bots/__init__.py` 的 `WEB_MODES` 和竞技场模型池读取策略。两个内置训练版共用 `learned_value_100k.json`，训练出价使用 `learned_bid_100k.json`。各版介绍见[Bot 版本说明](auction_sim/README.md#bot-版本说明)。

出价文件记录了训练时冻结的估值模型指纹。校验会忽略 LF/CRLF 差异；如果估值模型和出价策略仍然不匹配，网页会记录警告并回退到手写出价，房间不会因为单个模型文件损坏而无法开局。更换估值模型后，仍应让 `train_bid.py` 用新模型重新训练出价策略。

10 万局估值训练使用种子 1210，另取 5,000 局测试，按测试轮次样本加权的平均绝对误差从 603,440 降到 558,172，局均净收益比手写估值高约 19,823 金贝铢。对应的出价训练使用种子 8128，比同一估值模型搭配手写出价的局均净收益高约 3,821 金贝铢，95% 置信区间跨过 0。[估值报告](bot_training/reports/value_100k.json) · [出价报告](bot_training/reports/bid_100k.json)

复现出价训练时，使用已发布的估值文件作为冻结模型。

```bash
python bot_training/train_bid.py --model auction_sim/bots/learned_value_100k.json --generations 8 --population 10 --train-matches 1250 --validation-matches 2000 --test-matches 5000 --seed 8128
```

## 自动训练出价

从仓库根目录运行 `python bot_training/train_bid.py`。默认冻结随项目附带的估价模型，可用 `--model auction_sim/build/training-v2/model.json` 改用 v2。程序从原出价规则出发，随机搜索约 ±15% 范围内的出价调整，保留原规则的弃权决定。它使用轮次、冻结估价、上一轮最高对手报价、已知藏品价格和合法最低报价来决定调整幅度。

默认搜索规模为 8 代，每代 10 个候选，每个候选 1,250 局，共 100,000 局候选对战。验证和最终测试另计。`--train-matches` 指每个候选在一代里的场次。

每代候选使用同一批货仓，入选的候选还要在独立验证局里超过原版才能成为下一代的搜索起点。程序最终用独立测试局比较入选策略和原版。两边使用同一个冻结估价模型，收益包含输掉和流拍的局。默认输出在 `auction_sim/build/bid-training/`，`policy.json` 保存参数和估价模型指纹，`report.json` 保存逐代结果、按对手组合的测试表现和配对收益差的近似 95% 置信区间。`conclusion` 为 `inconclusive` 表示测试结果还无法区分哪套规则更赚钱，为 `kept_original_after_validation` 表示验证阶段保留了原版。

训练、验证和最终测试共用一组 Python 工作进程。同一局的候选策略共享货仓、席位配置和起始随机状态，每个候选独立竞拍。也可以用 `--workers` 手动调整进程数。

继续优化时，把已有的 `policy.json` 传给 `--start-policy`，并用 `--model` 指定同一个估价模型。换一个 `--seed` 和 `--output` 可保留先前结果，并用新货仓评估。报告会同时比较新候选、起始策略和手写规则。`promote_candidate` 只有在新候选对两个对照的独立测试收益差置信区间下界都大于零时才为 `true`。

对手组包含 1、2 或 3 个手写估值 Bot，空余席位使用固定轮转。搜索阶段混合这三组，测试报告按阵容给出收益差。Bot 可以使用已经揭晓的对手报价，包括最高价、中位数、价差和相邻两轮中位数的变化。当轮未揭晓报价和对手策略标签都不会传入出价公式。

若只想测新增的中位数、价差和报价变化是否有用，可把 `--opponent-only` 与 `--start-policy` 搭配使用。新候选只调整这三个系数，测试仍同时输出起始策略和手写规则的对照结果。

`bot_training/diagnose_bid.py --model MODEL --policy POLICY` 重跑同种子对战，按两套规则各自是否拍得、是否盈利和成交轮次拆分收益差。针对一个手写估值对手与两个固定轮转对手，可用 `train_bid.py --trajectory-only --model MODEL --benchmark-policy POLICY`。它交换实验 Bot 和手写对手的席位，只训练逐席报价轨迹的系数，首轮沿用原出价，并单独报告两种席位上的表现。

评估的两组对战使用相同的货仓、席位配置和随机种子。第 1 席分别用手写估价或模型估价出价，两组共用出价公式和基于手写估价的仪器选择规则。第 2、3 席使用手写估值策略，第 4 席使用固定轮转。报价变化可能改变后续轮次和可见情报，所以按轮估价误差在手写策略实际看到的同一批情报上计算。净收益统计包含所有测试局。
