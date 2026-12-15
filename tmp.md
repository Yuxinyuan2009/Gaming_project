考虑到你们之后可能要训练更复杂的模型，甚至让 AI 自己学习估值、信息推断、仪器使用和竞价之间的关系，我现在更倾向于采用 **C++ 环境引擎 + Python AI 模型 + GPU 批量推理与训练** 的架构。

划分语言的依据应该是**哪些规则是固定的，哪些策略是你们需要不断研究和修改的**。

## 一、Python 和 C++ 分别负责什么

| 功能 | 推荐语言 | 原因 |
|---|---|---|
| 货仓生成、藏品抽取、摆放 | C++ | 高频执行，规则相对固定 |
| 角色技能、仪器效果 | C++ | 大量离散操作和状态更新 |
| 竞价规则、回合推进、结算 | C++ | 计算频繁，逻辑明确 |
| 玩家可见情报生成 | C++ | 当前最大的性能瓶颈之一 |
| 情报转换为数值数组 | C++ | 减少 Python 字典和对象的创建 |
| AI 模型结构 | Python | 方便尝试不同神经网络 |
| 估值、竞价、仪器决策 | Python | 允许使用统一的决策模型 |
| 强化学习、自我对弈 | Python 主导 | 方便设计训练算法和实验 |
| 梯度计算、参数更新 | Python 调用 GPU | 利用 PyTorch 等框架 |
| 实验统计、数据分析 | Python | 开发和调试方便 |
| 拍卖实验室网页服务 | Python | 现有程序可以继续使用 |

## 二、未来的 Bot 接口应该怎么设计

目前的 Bot 被明确拆分为三个部分：

```python
choose_instrument()  # 选择仪器
estimate()           # 估值
choose_bid()         # 出价
```

这个设计适合目前的手写策略和岭回归模型，但会限制以后模型的自由度。

我建议未来统一成一个决策接口：

```python
action, memory = bot.act(observation, memory)
```

其中：

- `observation`：当前玩家能够获得的全部有效信息。
- `memory`：模型在之前回合保留的内部记忆。
- `action`：当前阶段采取的动作。

动作可以包括：

```python
UseInstrument(3)   # 使用第 3 件仪器
SkipInstrument()   # 跳过仪器
Bid(1568000)       # 出价
Pass()             # 弃权
```

引擎根据当前决策阶段限制合法动作。使用仪器后，引擎更新情报，再调用模型进行竞价决策。

这样，**模型甚至可以完全没有显式的估值过程**。

例如，神经网络可能自己学会：

- 当前货仓存在极高价值藏品的概率。
- 对手的报价透露了多少私人信息。
- 自己获得的信息是否比对手更充分。
- 当前是否值得花钱使用仪器。
- 提前结束拍卖与等待下一轮哪个更有利。
- 即使货仓期望价值很高，是否也应该因为风险过大而弃权。

这些判断可以共同存在于神经网络的内部表示中，最终直接输出动作。

## 三、我建议的整体架构

```mermaid
flowchart TD
    A[Python 训练程序] --> B[AI 模型参数]
    B --> C[GPU 批量决策]
    C -->|返回一批动作| D[C++ 拍卖引擎]
    D --> E[同时运行数千个拍卖环境]
    E --> F[更新货仓情报与回合状态]
    F -->|返回一批玩家观测| C
    F -->|对局轨迹与最终收益| G[Python 训练算法]
    G -->|更新参数| B
    H[拍卖实验室网页] --> D
```

这里最重要的是**批量决策**。

### 不建议逐局调用 Python

假设 C++ 正在模拟一局拍卖，每到一个 Bot 需要决策的时候，就调用一次 Python 神经网络。

一局平均 4.4 轮，4 个 Bot，每轮最多两次决策，那么每局就可能发生约 35 次跨语言调用。

跑一亿局，就有约 **35 亿次跨语言调用**，而且每次神经网络只处理一个样本，GPU 也很难充分利用。

### 建议同时推进大量对局

例如同时模拟 4,096 个房间：

1. C++ 将所有房间推进到需要 Bot 决策的位置。
2. 将需要决策的玩家情报整理成连续的数值数组。
3. Python 一次接收数千乃至上万个玩家的观测。
4. GPU 批量计算所有玩家的动作。
5. C++ 接收动作，继续推进各自的对局。
6. 已经结束的房间立即开始下一局。

Python 侧的代码在概念上可以非常简单：

```python
env = AuctionEnvironment(num_envs=4096)

observations = env.reset()

while training:
    actions = model(observations)

    observations, rewards, done = env.step(actions)

    trainer.collect(observations, actions, rewards, done)
```

实际训练时还会保存动作前的观测、模型输出概率、玩家记忆等信息。

## 四、为什么 AI 模型我仍然建议用 Python

即使以后模型变得非常复杂，我依然建议优先使用 Python 编写模型。

因为使用 PyTorch 时，Python 主要负责定义计算过程，大规模矩阵运算已经交给底层的高性能计算库和 GPU 执行。

例如：

```python
class AuctionBot(nn.Module):
    def __init__(self):
        super().__init__()

        self.item_encoder = ItemEncoder()
        self.history_encoder = HistoryEncoder()
        self.transformer = AuctionTransformer()

        self.action_head = ActionHead()
        self.value_head = ValueHead()
```

你们可以相对方便地尝试：

- **MLP**，处理人工提取的统计特征。
- **CNN**，处理 10 × 25 的货仓格子。
- **Transformer**，处理藏品集合、线索和对手报价。
- **GRU / LSTM**，保留跨回合的信息与记忆。
- **Actor-Critic**，同时学习动作策略和预期累计收益。
- **Self-Play**，让不同版本的 AI 互相对抗。

尤其是 Actor-Critic 中的 `value_head`，可以预测当前局面下的预期净收益，无需强制要求它预测货仓的真实价格。

用 Python 的另一个优势是，你们四个人可以分别研究不同的模型，只要遵守统一的输入输出接口，就能直接放进同一个拍卖环境中进行比较。

## 五、未来的速度瓶颈会发生变化

旧 C++ 引擎曾经实测达到约 **23 万局/秒**，但当时使用的是计算量很小的手写 Bot。

未来模型越复杂，神经网络推理占用的时间就越多。

举一个假设情景，假设 C++ 环境本身能跑 20 万局/秒，每局平均需要 30 次 AI 决策，且环境与推理串行执行。

| AI 每秒能处理的决策数 | 综合模拟速度 | 一亿局耗时 |
|---:|---:|---:|
| 10 万 | 3,279 局/秒 | 8.47 小时 |
| 50 万 | 15,385 局/秒 | 1.81 小时 |
| 100 万 | 28,571 局/秒 | 58 分钟 |
| 500 万 | 90,909 局/秒 | 18 分钟 |
| 1,000 万 | 125,000 局/秒 | 13 分钟 |

以上是理论推算，尚未计入梯度更新、数据传输等额外开销。

这意味着，未来即使拥有非常快的 C++ 引擎，**模型规模、批量推理效率和训练算法也可能成为主要瓶颈**。

## 六、我建议你们项目今后的代码结构

```text
project/
├── auction_engine/             # C++ 拍卖环境
│   ├── warehouse.cpp
│   ├── auction.cpp
│   ├── effects.cpp
│   ├── observation.cpp
│   ├── batch_env.cpp
│   └── bindings.cpp            # Python 调用接口
│
├── bots/                       # Python AI
│   ├── base.py
│   ├── heuristic/
│   ├── regression/
│   ├── transformer/
│   └── checkpoints/
│
├── training/                   # Python 训练
│   ├── supervised.py
│   ├── reinforcement.py
│   ├── self_play.py
│   └── evaluate.py
│
└── auction_sim/                # 拍卖实验室
    ├── server.py
    ├── room.py
    └── ...
```

C++ 与 Python 之间可以使用 `pybind11` 连接，训练时直接交换 NumPy 数组或兼容的张量数据。

**我最建议现在就确定的一点，是彻底解耦拍卖环境和 Bot 决策。**

C++ 引擎只需要知道某个玩家看到了什么、做了什么，以及游戏规则如何响应。至于这个玩家是人类、手写 Bot、岭回归 Bot，还是拥有上亿参数的神经网络，都由外部的决策模块负责。

这样以后你们更换任何训练方法，都可以继续复用同一套高性能拍卖引擎。