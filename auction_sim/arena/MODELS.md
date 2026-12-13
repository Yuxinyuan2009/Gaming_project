# 在训练竞技场接入 PyTorch 模型

上传 UTF-8 编码的 `model.py`，也可以附上 `config.json`。模型文件包含可执行的 Python 代码，仅供可信成员使用。运行训练或迁移到另一台电脑时，需在该机安装模型依赖。

## 模型接口

`model.py` 导出 `Model` 类。以下仅列接口签名，省略网络与报价规则。

```python
import torch

class Model(torch.nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        ...

    def forward(self, obs: dict, memory) -> dict:
        ...
```

配置文件的 JSON 对象会原样传入构造函数。省略该文件时传入空字典。每次创建新 Bot 都独立调用构造函数，按自己的种子初始化。通过 `nn.Module` 注册参数和缓冲区，方便平台保存、迁移和恢复。

竞技场按模型聚合同一决策阶段仍能行动的席位，用 `B` 表示本次调用的席位数。模型接收的 `obs` 是当前设备上的张量字典，游戏隐藏信息与赛后统计由引擎和平台处理。完整的编号规则见[引擎协议](../../auction_engine/README.md)。

| 输入 | 形状 | 含义 |
|---|---|---|
| `dense` | B × 74 | float32，兼容旧特征顺序。第 1 列下标为 0，下标 1 表示仪器阶段，下标 2 为轮次，下标 15 到 22 为仪器可用标记 |
| `items` | T × 14 | 所有席位可见藏品的稀疏行，仅记录已知属性 |
| `owners` | T | 稀疏行所属席位，范围为 0 到 B−1 |
| `public` | B × 2 × 3 | 第 1、3 轮的情报编号、品质与读数 |
| `players` | B × 4 × 2 | 从自己开始按座次排列的角色与在拍状态 |
| `bids`、`tools` | B × 5 × 4 | 已公开的报价与仪器历史，自己排在第一列 |
| `minimum`、`floor` | B | 当前最低有效出价、按可见信息计算的保底估价 |
| `used`、`prices` | B × 8 | 自己的仪器使用状态与数值读数 |
| `fortune` | B × 3 | 随机技能已触发的结果编号 |

除 `dense` 外各字段均为 int64。稀疏行数 T 可为零。一个对局的四席可能由不同网络处理。每个 Bot 都有自己的局内记忆和优化器。

对稀疏输入做求和聚合的片段如下，`item_encoder` 和特征预处理由上传者实现。

```python
encoded = self.item_encoder(obs["items"].float())
pooled = encoded.new_zeros(len(obs["dense"]), encoded.shape[-1])
pooled.index_add_(0, obs["owners"], encoded)
```

## 模型直接选择动作

`forward` 返回字典，必需的 `action` 为形状 `[B]` 的 `torch.int64`。仪器阶段用 0 表示跳过，1 至 8 对应仪器所在的槽位。竞价阶段用 0 表示弃权，其他整数为最终报价，合法范围为 `obs["minimum"]` 到 1,000,000,000。模型可自行采样连续或离散分布并映射到合法整数。

通用训练器还需要 `log_prob`、`value`、`entropy` 三个形状为 `[B]` 的可微浮点张量，分别为所选动作的对数概率、预期净收益（百万为单位）和策略熵。评估、冻结与网页推理时，`self.training` 为假，可以省略这三个字段。

循环模型可实现 `initial_memory(self, size, device)` 并在输出字典中附带 `memory`。记忆由一个张量或多个张量的元组组成，第一维与当前 B 对齐。平台在玩家退出或房间结算后移除对应行，保留其余席位的顺序。无状态模型可直接接受 `memory=None`。

## 训练与自定义算法

默认训练使用完整对局的自身净收益除以一百万作为回报，每个决策按该席位的终局回报计算 Actor-Critic 损失。默认优化器为 Adam。可在 `config.json` 指定 `learning_rate`（默认 0.0003）、`entropy_coef`（默认 0.01）与 `clip_norm`（默认 1.0）。

以下方法按需覆盖。

| 方法 | 作用 |
|---|---|
| `make_optimizer(self)` | 返回 PyTorch 优化器 |
| `loss(self, steps, returns)` | 返回当前并行批次按参赛局数平均的标量损失，平台按批次样本数加权，再调用 backward |
| `accumulate(self, steps, returns, fraction, optimizer)` | 接管当前批次的梯度计算。实现后优先于 loss，负责自行调用 backward |
| `update(self, optimizer)` | 每次更新区间结束时调用一次，接管裁剪与 optimizer.step |

`returns` 是本 Bot 在当前并行批次的终局回报向量。`steps` 按决策时间排列，每个元素含 `obs`、本模型的完整输出 `out` 以及索引向量 `rows`。通过 `returns[step["rows"]]` 可以找到对应决策的回报，避免把中途退场玩家的奖励错配到其他席位。例子如下。

```python
def loss(self, steps, returns):
    total = 0
    for step in steps:
        reward = returns[step["rows"]]
        total = total - (step["out"]["log_prob"] * reward).sum()
    return total / len(returns)
```

`fraction` 为本批次参赛局数占该 Bot 整个更新区间参赛局数的比例。手动累积时可使用 `(mean_loss * fraction).backward()`。每次更新前平台清空梯度，在所有并行批次完成后统一提交权重。

## 权重和续训

训练检查点保存 `model.state_dict()`、`optimizer.state_dict()`。需要迁移的自定义训练状态应注册为模型缓冲区或放入优化器状态，仅使用张量与可由 `torch.load(weights_only=True)` 恢复的基本类型。续训会恢复优化器。复制会重置优化器，扰动复制会给每个可学习参数加上零均值、指定标准差的独立高斯噪声。
