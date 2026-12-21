# 训练竞技场的拍卖接口

从仓库根目录运行。安装 `numpy`、`pybind11`，确保终端可找到支持 C++20 的 `g++` 或 `clang++`。首次使用时在 `auction_sim/build/` 编译扩展。用 `python -m unittest auction_engine.test_batch` 校验两个引擎的情报、动作和结算。

## 批量模拟

```python
import numpy as np
from auction_engine import AuctionEnvironment

env = AuctionEnvironment(128)
obs = env.reset_sparse(42)
while True:
    active = obs["dense"][..., 0].astype(bool)
    bidding = obs["dense"][..., 1] == 0
    # 接口示例：跳过仪器，竞价时报合法底价。
    actions = np.where(active & bidding, obs["minimum"], 0)
    obs, rewards, done, metrics = env.step_sparse(actions)
    settled = metrics["rounds"] > 0
    if done.all():
        break
```

- 可传 `seed_pairs=[(仓库种子, 角色仪器种子), ...]` 单独指定每个房间。可传 `loadouts=[[(角色编号, 仪器组编号), ...], ...]` 固定每房四席的配置，编号从 0 起。
- 动作使用连续的 `int64[N,4]` 数组。仪器阶段 0 跳过，1–8 表示槽位。竞价阶段 0 弃权，正整数为实际报价。观战或结束的席位填 0。任一动作非法时整批拒绝，所有房间停在原阶段。
- 每个房间结算一次并保持 `done=True`。结算当步 `rewards[N,4]` 给出扣除费用后的净收益，之后为 0。用 `metrics["rounds"] > 0` 定位当步结算的房间。结束后再次调用 `reset_sparse` 开新批次。
- 旧接口 `reset/step` 仍返回 74 维数组，结算后自动开新局。两种接口分别配对使用。

## 竞技场结算与统计

`Runtime.batches()` 使用内部接口 `step_arena`。每个并行批次按赛程顺序保留结算矩阵和四席净收益，直到所有房间都结束。普通 `step_sparse` 仍只在房间刚结算的那一步返回奖励。终局信息仅用于结算、统计和训练标签，不进入模型决策输入。

结算矩阵的前 26 列保持原顺序，末尾追加 4 席的 `tool_choices`。第一至第五轮各占 4 位，从低位开始。0 表示未进入，1 表示跳过，2 至 9 代表仪器组内的第 1 至第 8 个槽位。只持久化各组、轮次、动作的汇总次数。

`ArenaStats` 在一次参数更新内跨并行批次累加，按折线图间隔采集每个 Bot 的局数与收益和。收益平方和用双字累计，合并历史记录时保留 Python 任意精度整数。分组编号与 `auction_sim/arena/metrics.py` 的展示标签对应。可在 `auction_sim` 目录运行 `python -m unittest arena.test_metrics` 校验旧版逐局实现与新统计结果是否一致。

## 模型可见信息

批量引擎的前两维为房间和席位。竞技场分配到单个模型时会合并为一维 `B`，并重排 `owners`。`arena_obs.batch_view(view)` 在网页房间从该玩家的视角构建同样的输入。除 `dense` 为 float32，其余均为 int64。各字段以自身为第 0 席，其余席位沿座次循环。

| 字段 | 单模型形状 | 含义 |
| --- | --- | --- |
| dense | B × 74 | 旧模型的全局特征及汇总 |
| items | T × 14 | 同批所有席位可见的藏品，每件一行 |
| owners | T | 每一行归属的输入样本编号，按编号升序 |
| minimum | B | 可用的精确最低报价，避免 float32 舍入 |
| floor | B | 逐件按已知属性、其他可见格和浔扫描的类别计算最低候选价，再求和 |
| public | B × 2 × 3 | 第 1、3 轮各自的卡号、品质编号、数值。整仓品质填 −1，无样本均价填 −1，尚未发卡的整行填 0 |
| players | B × 4 × 2 | 各席角色编号、是否仍在竞价 |
| bids | B × 5 × 4 | 前五轮已公示的报价，未公示、弃权或已离场填 0 |
| tools | B × 5 × 4 | 前五轮已公示的仪器编号，0 表示没有记录。各组同名仪器共用编号 |
| used | B × 8 | 自己各仪器是否已经使用 |
| prices | B × 8 | 自己各仪器的精确统计读数，可为件数、格数、均价或总价。无读数填 −1 |
| fortune | B × 3 | 黑羽在第 1、3、5 轮已获得的启言编号，其他位置填 0 |

### 逐件记录

`items` 列依次为 `x, y, w, h, quality, category, value, catalog_index, known, public1, public3, marker_x, marker_y, private`。未知属性填 −1。坐标从 0 开始，轮廓已知时为左上角，只有品质或价值时为占格内均匀抽取的标记点。曾向本席透露的单格坐标保留在 `marker_x, marker_y`。同一席位按显示位置排列，避免暴露内部摆放顺序。每位玩家的可见条数可以为零。

`known` 和 `private` 是可组合的属性掩码。品质 1、轮廓 2、价值 4、类别 8、完整身份 16。完整鉴定为 31。现行十张卡均为统计卡，逐件公开掩码 `public1` 和 `public3` 始终为 0。藏品编号为 `WarehouseFactory.items` 的索引，仅在确认身份时提供。角色、仪器组、品质和类别的编号分别从 `arena_obs.ROLES_IDX`、`KITS`、`QUALITY_IDS`、`CATEGORIES` 查表，均从 0 开始。仪器编号见 `arena_obs.TOOL_IDS`。

### 公开情报

参考[即刻落槌 DB 的十种数字卡](https://ddangcalc.com/zh/guide/basics/auctioneer-and-conditions)。项目规则为第 1、3 轮各独立均匀抽一张，每张概率 10%，可重复。按 `effects.PUBLIC_CARDS` 的固定顺序，1–3 为蓝、紫、金均价，4–6 为紫品件数、蓝品件数、全仓件数，7–10 为全仓、金、紫、蓝占格。均价向下取整。

### 74 维兼容字段

前 11 列依次为在拍标记、仪器阶段标记、轮次、最低价、角色、仪器组、仪器费、总件数、总占格、紫金红合计数、浔已扫描的类别掩码。未知统计填 −1。第 11–14 列按零基编号，为两组情报编码及读数。品质统计编码为 `1 + 品质编号 + 6 × 统计类型`，件数、占格、均价的类型分别为 0、1、2。整仓统计编码为 `18 + 卡号`。

切片 `15:23` 为本阶段可用仪器，`23:31` 为仪器读数，`31:39` 为仪器单次费用，`39:59` 为已公开报价。最后 15 列依次为可见藏品数、六种品质已知件数、已知轮廓总占格、已知价格总和及六类藏品的已知件数。

## 赛后统计

仅供评估和报表使用。每房的 `area, count, value, winner, price, rounds, red, max_item, top3, sum_squares` 分别表示占格、件数、总价值、获胜席位（流拍为 −1）、成交价、轮数、红品数、最贵单件价值、最贵三件总价及各件价值的平方和。每席的 `fees, roles, kits, bids` 分别表示仪器费用、角色、仪器组及本人最后一次实际竞价（主动弃权填 0，未进入加赛的席位保留第五轮报价）。这里使用原始席位顺序。
