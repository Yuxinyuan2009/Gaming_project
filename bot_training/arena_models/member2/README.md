# TransferBid 和 ValueNet

每个目录保存一份参赛时的模型代码、配置和预训练权重。以下编号来自原实验池的评估任务 `5612b29a08cd`。保留原目录名以兼容旧脚本。小组按 [GitHub 首次提交](https://github.com/Yuxinyuan2009/Gaming_project/commit/91bd74ef620b0f98edc26ce71c1d08fc577dd433) 将这四款模型归到 1 号 yuxinyuan。

| 模型 | 原池编号 | 说明 |
|---|---|---|
| [TransferBid-v1](TransferBid-v1/) | `2-1-1` | 据作者说明，基于 [information-bid v3](../../information_bid/v3/) 迁移学习，预测仓库价值和对手最高报价分布。 |
| [TransferBid-v2-experimental](TransferBid-v2-experimental/) | `2-2-1` | 保留 v1 的预测网络，在第四、第五轮增加反事实动作价值网络，辅助比较候选出价。 |
| [ValueNet-3.2](ValueNet-3.2/) | `2-3-0` | 固定策略，使用随附权重评估。 |
| [ValueNet-60K](ValueNet-60K/) | `2-4-0` | 固定策略，使用随附权重评估。 |

在 Arena 选择「上传模型」→「导入预训练权重」，原作者选 1，名称使用目录名，数量填 1，选择实验池。每次上传同一目录中的 `model.py`、`config.json` 和 `weights.pt`。Arena 按目标池已有编号自动分配新编号。已有这四个 Bot 的池无需重复导入。

这些文件可用于复现参赛模型。任务历史、排名和训练进度保存在原 Arena 数据库中，Git 拉取不会自动修改本机模型池。
