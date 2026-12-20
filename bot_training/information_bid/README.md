# information-bid v2 · 压价阶梯

新版见 [information-bid v3 · 分轮竞价](v3/README.md)，包括权重、训练步骤与配对评估。

基于冻结的 `learned-100k` 估值，每一轮都在同一组候选报价里选一档。候选覆盖估值的 0.4 到 1.0 倍，
从不高于估值。这是可训练的 Arena 模型，上传 `model.py` 和 `config.json`，运行环境需要本项目的
`arena`、`bots` 和 10 万局估值权重。

## 策略

- **候选 9 档**：底价；估值的 0.4、0.5、0.6、0.7、0.8、0.9、1.0 倍；倍率价，即按对手上一轮报价算出的、
  刚好满足当轮倍率的最小报价，不超过估值。
- **出价头**：对每一档预测期望净收益，评估时取最高档；训练时按 `bid_temperature`（默认 0.05）采样。
- **仪器**：每一轮都可以跳过。只有费用不超过当轮预算 `instrument_budget`（默认第 4、5 轮各 12,000）时，
  才会按原策略的规则挑一件，否则跳过。买哪件不由网络决定。
- **第六轮**：固定重复第五轮的报价，不加价。
- **特征 24 个**：估值规模、三类信息覆盖率、对手上轮报价、轮次、底价、货仓规模、8 个仪器费和 3 个仪器状态。
  标准化参数（`center`、`spread`）保存在权重里。

## 文件

| 文件 | 作用 |
|---|---|
| `model.py` | Arena 模型：特征、候选阶梯、仪器预算和三个输出头 |
| `config.json` | 仪器预算、采样温度，以及竞技场 Actor-Critic 训练用的学习率等 |
| `iter1.pt` | 训练好的权重，`train.py` 的输出，对应竞技场里的 `1-19-1` |
| `test_model.py` | 单元测试，含一次小规模竞技场训练和评估 |
| `harness.py` | 配对模拟：同一批牌局跑不同策略；给每次出价的每一档打标签；引擎回放核对 |
| `collect.py` | 用指定策略采集带标签的出价数据，保存为 `.npz` |
| `train.py` | 用这些标签训练出价头，输出可上传的权重 `.pt` |
| `search.py` | 在同一批牌局上配对比较多个策略或预算，输出局均净收益和配对差 |
| `uncertainty.py` | 估计后验宽度（估值误差）并检验它是否可预测 |
| `UNCERTAINTY.md` | 不确定度函数的验证结果和没有启用的原因，供报告使用 |

`build/` 不进 Git：训练数据、`train.py` 新输出的权重和配对比较的中间结果都放在这里。
100 万局评估的完整排行在 [`../reports/information_bid_v2_arena_1m.json`](../reports/information_bid_v2_arena_1m.json)。

## 训练流程

在仓库根目录运行，需要 NumPy、PyTorch 和已编译的 `auction_engine`。

```sh
export PYTHONPATH=auction_sim:.
M=bot_training/information_bid

# 1. 配对比较策略和仪器预算（策略写法见 harness.py 开头）
python $M/search.py shade:0.7:0,0,0,12000,12000,0 --games 100000 --save budget
python $M/search.py compare $M/build/search/budget/*.npy

# 2. 采集带标签的出价
python $M/collect.py 150000 --seed 20261217 --policy patient:0.7:0,0,0,12000,12000,0 --out $M/build/patient_a.npz

# 3. 训练出价头（目录里的 iter1.pt 就是这样训练出来的）
python $M/train.py $M/build/patient_a.npz $M/build/shade_b.npz --out $M/build/iter1.pt

# 4. 检验后验宽度
python $M/uncertainty.py $M/build/patient_a.npz $M/build/shade_b.npz

python -m unittest $M/test_model.py
```

上传竞技场时选「导入预训练权重」，文件为 `model.py`、`config.json` 和 `iter1.pt`。

## 标签怎么来

`harness.py` 记录每局每一步四个席位的动作。给某次出价的某一档打标签时，把对手这一轮的暗拍原样代入：

- 这一档会让拍卖当场结束：净收益是精确的，`collect.py` 会抽样用引擎回放核对。
- 不会当场结束：沿用实际那一局的结局。这是近似，假设对手不因为改价而改变后续行为。

`iter1.pt` 用两份各 15 万局的数据训练（种子 20261217 和 20261219），共约 120 万次出价决策。

## 结果

正式竞技场 100 万局评估（任务 `cef281947155`，种子 20261222，25 个 Bot，不含 GRU）：`1-19-1` 局均净收益
29,156（标准误 1,452），按竞技场评分排第 6。它的仪器费最低（7,512），成交率最低（10.4%），盈利局占比最高（34.4%）。
完整排行见 [`../reports/information_bid_v2_arena_1m.json`](../reports/information_bid_v2_arena_1m.json)。

其他实测结论：

- 仪器只在第 4、5 轮买最划算，比完全不买每局多约 9.0k；在前几轮买会摊薄收益。
- 后验宽度不可靠：最好的模型和真实估值误差的秩相关只有 0.24，加进训练也没有改善，所以没有用它驱动出价。

## 已知局限

- 没有弃权候选，也没有“刚好挡住对手成交”的候选。池里最强的 `4-2-0` 第 4 轮有 22% 的决策用的是挡价或清场价。
- 训练数据采集自当时的对手阵容，阵容变化后需要重新采集。
- 模型仍可用竞技场的 Actor-Critic 继续训练，但这种方式在当前信噪比下几乎学不动，出价头靠 `train.py` 训练。

## 历史

v1 是「信息感知双模式」：第 4、5 轮在保守和竞争两组候选之间选模式，前 3 轮固定竞争，并且强制使用仪器。
它在 10 万局评估中局均 -8,548，主要问题是仪器费高达约 36k、前 3 轮选不到保守候选，以及模式平衡项和不确定度都
没有提供有效信号。v2 去掉了双模式，改为全轮次压价阶梯。
