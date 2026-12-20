# information-bid v3 · 分轮竞价

本机实验池中的 `1-20-1` 使用这里的 [model.py](model.py)、[config.json](config.json) 和 [weights.pt](weights.pt)。v2 的 `1-19-1` 仍可用。换电脑时在 Arena 选择「导入预训练权重」，上传这三个文件，或直接导入[单 Bot ZIP](information-bid-v3.zip)。新池会自行分配编号。

[实验权重](experimental_1450k.pt)使用额外采集的 40 万局重新拟合第四、第五轮网络。它沿用相同的源码和配置，尚未单独上榜。下方评估结果均对应 ZIP 中的发布版。

## 策略变化

- v2 在旧估值的九档候选里选价。v3 从本席可见的逐件线索、公开统计和历史报价预测对手最高价分布，再估计不同对手报价下的仓值和继续竞价的收益。
- 前三轮共享网络，常规报价上限依次为 650,013、750,013、850,013。第三轮根据估值调整上限，并在值得继续时尝试挡住上轮最高价。可见保底价值足够高时允许突破常规限制。
- 第四、第五轮各用独立网络。第四轮比较当场成交与再等一轮的收益。第五轮计入对手拍贵时未拍得者的补偿。第六轮重复第五轮报价。
- 首轮使用全仓随机鉴定，第四轮只在品质仪器可用且费用不超过 2,000 时追加。其他轮次跳过仪器。
- 上传版本使用 50 万局探索数据与 55 万局候选策略对局，每组按整局留出 10% 验证。结算仓值和本轮暗拍只用于赛后训练。另采集的 40 万局用于后续实验，未合入这个版本。

## Arena 实验池排名

[100 万局评估](../../reports/information_bid_v3_arena_1m.json)（任务 `347d04fc1797`）中，v3 按综合评分排第 1/26。v3 实际参赛 154,039 局，局均净收益 124,251，综合评分 110,438。综合评分为局均净收益减去对手间收益离散度的 0.5 倍。

## 独立配对测试

每个版本使用相同的仓库、座位和对手安排。每局的随机情报可能随仪器动作改变。下表金额为局均净收益，括号内是配对差的近似 95% 置信区间。

| 阵容 | 每版局数 | v2 | v3 | v3 提升 |
|---|---:|---:|---:|---:|
| 24 名对手随机抽三人 | 500,000 | 32,449 | 128,230 | 95,781（92,526 至 99,036） |
| 上期榜单前三名一起参赛 | 100,000 | 14,354 | 90,149 | 75,796（69,278 至 82,313） |

随机组中仓值至少 400 万的对局只占 2.11%，贡献了约 63% 的收益提升。其余 489,444 局中，v3 的局均净收益为 41,807，v2 为 5,620。样本少时，个别高价值仓会显著影响均值。详见[配对统计](../../reports/information_bid_v3_paired.json)。

在仓库根目录用 Bash 复测。其他机器上的对手池或权重可能不同。

```bash
export PYTHONPATH=auction_sim:.
python -m unittest bot_training.information_bid.v3.test_model bot_training.information_bid.test_model
python -m bot_training.information_bid.v3.simulate --games 500000 --seed 321007 --exclude 1-19-1 1-20-1
python -m bot_training.information_bid.v3.simulate --games 100000 --seed 320107 --rivals 4-2-0 1-2-0 0-2-0 --out bot_training/information_bid/build/v3/strong.json
```

## 离线训练

从相同的 25 人初始池复现时，保留 v2，排除新上传的 v3。数据写在 Git 忽略的 `build/` 下。下列命令在新目录生成权重，不会改动已上传的 Bot。

```bash
export PYTHONPATH=auction_sim:.
M=bot_training.information_bid.v3
D=bot_training/information_bid/build/v3/retrain
python -m $M.collect --games 250000 --seed 313001 --exclude 1-20-1 --out $D/a.npy
python -m $M.collect --games 250000 --seed 313002 --plans F-QS-,F--QS,F--SQ,--FQS,-FSQ-,-FPQS,FQ-S-,F-Q-S --exclude 1-20-1 --out $D/b.npy
python -m $M.train $D/a.npy $D/b.npy --threads 2 --pilot $D/pilot.pt --out $D/base.pt
python -m $M.collect --games 250000 --seed 313011 --policy pilot --weights $D/pilot.pt --exclude 1-20-1 --out $D/c.npy
python -m $M.collect --games 300000 --seed 313012 --policy capped --weights $D/base.pt --exclude 1-20-1 --out $D/d.npy
python -m $M.train $D/a.npy $D/b.npy $D/c.npy $D/d.npy --base $D/base.pt --out $D/weights.pt
```

如需复现实验权重，在上面的环境中继续执行以下命令。采集这批对局时使用发布版。

```bash
python -m $M.collect --games 400000 --seed 313021 --policy trained --weights bot_training/information_bid/v3/weights.pt --exclude 1-20-1 --out $D/e.npy
python -m $M.train $D/a.npy $D/b.npy $D/c.npy $D/d.npy $D/e.npy --base $D/base.pt --late-seed 315027 --late-epochs 35 --out $D/experimental_1450k.pt
```

Arena 续训只收到各局仓值和第五轮对手暗拍。完整训练使用上面的离线流程。要复测发布版，请使用随附权重，浮点计算可能造成微小的重训差异。
