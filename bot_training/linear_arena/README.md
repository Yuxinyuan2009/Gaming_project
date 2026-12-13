# 在训练竞技场使用线性 Bot

这里是把 `auction_sim/bots/linear_bid.py` 包装成竞技场模型的适配器，规则本身没有可训练参数。

## 上传

1. 打开网页的「训练竞技场」页面。
2. 点右上角的「上传模型」，输入本机管理口令后表单才会解锁。
3. 填写上传者编号、模型名称和初始化 Bot 数。
4. 「加入」选择实验池或正式池。
5. 模型文件一次选中本目录的 `model.py` 和 `config.json`。
6. 点「上传并初始化」。

上传后平台会为每个 Bot 独立初始化权重，模型立刻可以加入房间或评估任务。

## 参数

`config.json` 默认是 50 万局联合训练得到的一组参数：

```json
{
  "factors": [3500, 4250, 8250, 10750, 10600],
  "threshold": 1163888,
  "include_self": false,
  "recovery_threshold": 1188888
}
```

省略 `config.json` 时，`model.py` 内置同样的默认值。想换规则时直接改配置即可，也可以改用 `bot_training/reports/linear_bid_*.json` 里的 `parameters`。

这个模型固定规则，不需要创建训练任务；它适合直接放进房间评测，或作为评估任务里的对手。
