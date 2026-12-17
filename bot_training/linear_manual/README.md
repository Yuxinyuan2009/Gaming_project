# 手动设定参数的线性 Bot

和 [`bot_training/linear_arena`](../linear_arena/README.md) 使用同一份 `model.py`，规则没有可训练参数，
区别只在 `config.json`：这里的参数是手工填写的整数，不是训练得到的。

```json
{
  "factors": [11000, 11000, 12000, 11000, 10500],
  "threshold": 888888,
  "include_self": false,
  "recovery_threshold": 1000000
}
```

对应训练竞技场正式池里的 `1-1-0`「手动线性bot」。上传方法见 `linear_arena` 的说明，模型文件选本目录的
`model.py` 和 `config.json`。

在正式竞技场 100 万局评估（任务 `cef281947155`，[完整排行](../reports/information_bid_v2_arena_1m.json)）中，
它局均净收益 -26,310（标准误 3,483），25 个 Bot 里按评分排第 24。
