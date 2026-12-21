# 在训练竞技场接入 PyTorch 模型

在「上传模型」中选择模型原作者。代传时也使用原作者的编号。新版竞技场导出的单 Bot ZIP 在压缩包注释中携带原作者，导入时自动填入。旧包和散装文件需要手动指定。

默认「随机初始化」上传 UTF-8 编码的 `model.py`，也可以附上 `config.json`。模型和单 Bot ZIP 含可执行的 Python 代码，仅从可信组员接收。运行训练或迁移到另一台电脑时，需在该机安装模型依赖。

### 固定策略与临时冻结

固定策略可在 `Model` 上声明 `arena_trainable = False`，或在 `config.json` 中写入 `"arena_trainable": false`。没有可求梯度参数且没有自定义 `update()` 的模型也按固定策略处理。上传时只创建一个 `a-b-0`，可参与评估和陪练，不参加复制或参数更新。再次导入其单 Bot ZIP 时选择「导入预训练权重」。可训练模型的实例从 `a-b-1` 起编号，训练过程中临时冻结保留实例号。

## 导入已有参数

**在竞技场训练的 Bot** 可从「Bot 池」点「导出 Bot」，得到包含 `model.py`、`config.json`、`weights.pt` 的 ZIP。选择「上传模型」，填写上传者、名称、数量和参与池。选择下列任一导入模式，直接选择 ZIP，无需解压。导出取最近已保存的参数。若要带走正在训练的最新批次，先「保存并暂停」并等待「已暂停」。

**在其他程序中训练的 Bot** 需用相同的 `Model(config)` 架构和配置。导入时分别选择参数文件（`.pt` / `.pth`）和源码文件（`model.py`，可同时选 `config.json`）。参数上限 512 MiB，源码、配置和表单信息合计上限 2 MiB。支持用下列方式保存。

```python
# 只带参数，用于评估或换一个优化器开始训练
torch.save(model.state_dict(), "weights.pth")

# 同时带优化器，在另一台电脑上继续训练
torch.save({
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "optimizer_type": type(optimizer).__name__,  # 可选，用于核对优化器类型
}, "checkpoint.pt")
```

- 「导入预训练权重」接受原始 `state_dict` 或带 `model`、`model_state_dict`、`state_dict` 之一的字典。文件中附带的优化器会被忽略。
- 「导入完整训练状态」还需要 `optimizer` 或 `optimizer_state_dict`。模型的 `make_optimizer()`（默认 Adam）须创建同类型、相同分组和参数顺序的优化器。加载后沿用文件中的学习率、步数和动量等状态。若文件中没有优化器，请改选「导入预训练权重」。
- 平台使用 `torch.load(..., map_location="cpu", weights_only=True)` 读取参数，并严格匹配模型的键名和张量形状。请保存状态字典，勿直接序列化模型对象。上传失败不会自动改用随机参数。组内已有的[固定线性策略](../../bot_training/linear_arena/README.md)的规则参数保存在配置里，沿用默认上传流程即可。
- 若数量大于 1，所有新 Bot 从同一个文件出发，后续各自独立更新。导入只恢复模型和所选的优化器状态。任务进度、原 Bot 的统计、外部调度器及随机数状态不会随单 Bot 导入。需要整个竞技场时见[迁移续训](TRANSFER.md)。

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

配置文件的 JSON 对象会原样传入构造函数。省略该文件时传入空字典。随机初始化时各 Bot 使用不同的种子。导入时在构造后加载权重。通过 `nn.Module` 注册参数和缓冲区，方便平台保存、迁移和恢复。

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

### 结算后监督学习

需要仓值或第五轮对手报价作为训练标签时，可定义 `accumulate_settled(self, steps, values, rivals)`。在训练模式下，把要保留到结算的数据放进 `forward` 返回值的 `sample` 字段，未返回该字段的步骤跳过。该接口优先于 `accumulate` 和 `loss`。每个并行批次的所有房间都结束后，平台将 `(rows, sample)` 列表交给模型。按本模型的参赛席位排列，`values` 为结算仓值，`rivals` 为第五轮其他三席的报价，未出价填 0。用 `rows` 对齐到该步仍在行动的席位。金额均为未缩放整数。标签不进入决策输入，也不发送给房间中的对手。

参考 [岭回归](../../bot_training/arena_models/value.py) 和 [第五轮报价](../../bot_training/arena_models/round5.py)。每个更新区间可能包含多个并行批次。自定义 `update` 可以在没有可用样本时返回 `False`，此时不保存新权重，也不增加更新次数。

### 按终局回报训练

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

### 候选出价回放

[Round45](../../bot_training/arena_models/round45.py) 使用 `accumulate_branches(self, steps)`。定义此方法后，在训练模式下的第四、第五轮报价时，可随 `action` 返回 `branch_bids` 和 `sample`。前者是每个活跃席位的合法候选报价，类型为 `torch.int64`，形状为 `[B, 候选数]`。后者由模型自定。回放接口优先于其他损失接口。

引擎分别改变一个席位的本轮报价，保留其他席位本轮决定，在独立的房间副本中继续决策至结算。相同报价只回放一次。主对局全部结束后，模型收到按轮次排列的 `(sample, net, rivals)` 列表。后两个值是 NumPy 整数数组，分别表示各候选的终局净收益和其余三席本轮报价。回放只提供训练标签，评估和真人房间不执行。对手若使用随机策略，回放使用独立随机流。

## 权重和续训

训练检查点保存 `model.state_dict()`、`optimizer.state_dict()`。需要迁移的自定义训练状态应注册为模型缓冲区或放入优化器状态，仅使用张量与可由 `torch.load(weights_only=True)` 恢复的基本类型。续训会恢复优化器。复制会重置优化器，扰动复制会给每个可学习参数加上零均值、指定标准差的独立高斯噪声。
