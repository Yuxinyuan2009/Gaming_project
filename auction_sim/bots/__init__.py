"""Strategy options shared by rooms and batch battles."""

from dataclasses import dataclass

LEARNED_MODE = "learned"


@dataclass(frozen=True)
class LearnedVersion:
    name: str
    detail: str
    value: str
    bid: str | None = None


# Every deployable training run. ``value`` is the valuation checkpoint name in
# this folder; ``bid`` is the matching bid-adjustment policy, or None to use the
# original hand-written bidding rule.
LEARNED_VERSIONS = {
    "learned-100k": LearnedVersion(
        "训练版估值竞价（10 万局估值 + 出价）",
        "10 万局估值模型，搭配同一估值模型上训练的出价策略。",
        "learned_value_100k.json", "learned_bid_100k.json"),
    "learned-100k-value": LearnedVersion(
        "训练版估值竞价（10 万局估值 + 手写竞价）",
        "10 万局估值模型，搭配原始手写出价，便于比较出价策略。",
        "learned_value_100k.json"),
    "learned": LearnedVersion(
        "训练版估值竞价（v2 估值 + v4 出价）",
        "v2 估值修正 + v4 训练出价。独立测试里局均净收益高于手写出价。",
        "learned_value.json", "learned_bid.json"),
    "learned-v2": LearnedVersion(
        "训练版估值竞价（v2 估值 + 手写竞价）",
        "v2 估值修正 + 原始手写竞价，也就是接入 v4 出价前的训练版。",
        "learned_value_v2.json"),
    "learned-v1": LearnedVersion(
        "训练版估值竞价（v1 估值 + 手写竞价）",
        "第一版训练估值 + 原始手写竞价。",
        "learned_value_v1.json"),
    "learned-v2-bid-v3": LearnedVersion(
        "训练版估值竞价（v2 + 出价 v3）",
        "v2 估值 + 出价训练 v3；独立测试无法区分它与手写出价。",
        "learned_value_v2.json", "learned_bid_v3.json"),
    "learned-v2-bid-v5": LearnedVersion(
        "训练版估值竞价（v2 + 出价 v5）",
        "v2 估值 + 出价训练 v5；独立测试无法区分它与手写出价。",
        "learned_value_v2.json", "learned_bid_v5.json"),
    "learned-v2-bid-v1": LearnedVersion(
        "训练版估值竞价（v2 + 出价 v1）",
        "v2 估值 + 第一版出价训练；独立测试无法区分它与手写出价。",
        "learned_value_v2.json", "learned_bid_v1.json"),
    "learned-v2-bid-v2": LearnedVersion(
        "训练版估值竞价（v2 + 出价 v2）",
        "v2 估值 + 第二版出价训练；独立测试收益低于手写出价。",
        "learned_value_v2.json", "learned_bid_v2.json"),
    "learned-v2-opponent": LearnedVersion(
        "训练版估值竞价（v2 + 对手中位数出价）",
        "v2 估值 + 只训练对手中位数、价差和变化系数的出价策略；独立测试无法区分。",
        "learned_value_v2.json", "learned_bid_opponent.json"),
    "learned-v2-trajectory": LearnedVersion(
        "训练版估值竞价（v2 + 逐席轨迹出价）",
        "v2 估值 + 训练逐席报价轨迹系数的出价策略；独立测试无法区分。",
        "learned_value_v2.json", "learned_bid_trajectory.json"),
}


BOT_MODES = {
    "estimate": ("估值竞价", "根据掉率、自己的线索和已公开报价估值。按预算选用仪器。"),
    **{mode: (version.name, version.detail) for mode, version in LEARNED_VERSIONS.items()},
    "fixed": ("固定轮转", "报价在 666、667、668、669 之间循环。每个常规轮随机用一件未用过的仪器。"),
}


def default_bot_modes(count):
    return ["estimate" if offset == 0 else "fixed" for offset in range(count)]
