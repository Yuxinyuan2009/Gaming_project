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
    "learned-round5": LearnedVersion(
        "第五轮神经网络竞价",
        "沿用 10 万局估值和竞价策略，仅在第五轮比较八档报价的预期净收益。",
        "learned_value_100k.json", "learned_bid_100k.json"),
    "learned-100k-value": LearnedVersion(
        "训练版估值竞价（10 万局估值 + 手写竞价）",
        "10 万局估值模型，搭配原始手写出价，便于比较出价策略。",
        "learned_value_100k.json"),
    "learned": LearnedVersion(
        "训练版估值竞价（默认组合 · v2 估值 + v4 出价）",
        "先用 v2 模型修正估价，再用从出价 v3 继续搜索得到的参数调整手写报价。"
        "在覆盖两种对手阵容的 6,000 局对照中，较同估价的手写出价每局多赚约 7,474。"
        "面对一个手写估值和两个固定轮转的 10,000 局对照，平均每局少赚约 6,683。",
        "learned_value.json", "learned_bid.json"),
    "learned-v2": LearnedVersion(
        "训练版估值竞价（v2 估值 + 手写竞价）",
        "用 10,000 局数据训练的模型修正估价，再按原手写规则出价。"
        "在一个手写估值和两个固定轮转的 10,000 局对照中，比估值 v1 每局多赚约 14,606。",
        "learned_value_v2.json"),
    "learned-v1": LearnedVersion(
        "训练版估值竞价（v1 估值 + 手写竞价）",
        "用 2,000 局数据训练的首版模型修正估价，再按原手写规则出价。",
        "learned_value_v1.json"),
    "learned-v2-bid-v3": LearnedVersion(
        "训练版估值竞价（v2 + 出价 v3）",
        "使用 v2 估值，在手写报价附近搜索小幅调整。4,000 局独立测试中，"
        "平均每局多赚约 6,113，收益差的区间跨过零。",
        "learned_value_v2.json", "learned_bid_v3.json"),
    "learned-v2-bid-v5": LearnedVersion(
        "训练版估值竞价（v2 + 出价 v5）",
        "使用 v2 估值，从 v4 出发在三种对手阵容上训练。"
        "入选参数沿用了已有的出价特征。6,000 局测试中，相对 v4 的收益差区间跨过零。",
        "learned_value_v2.json", "learned_bid_v5.json"),
    "learned-v2-bid-v1": LearnedVersion(
        "训练版估值竞价（v2 + 出价 v1）",
        "使用 v2 估值和首轮自动搜索保存的参数。网页将这些参数用于调整手写报价，"
        "采用当前版本共用的调整公式。",
        "learned_value_v2.json", "learned_bid_v1.json"),
    "learned-v2-bid-v2": LearnedVersion(
        "训练版估值竞价（v2 + 出价 v2）",
        "使用 v2 估值和扩大评估样本后保存的第二轮搜索参数。"
        "网页将这些参数用于调整手写报价，采用当前版本共用的调整公式。",
        "learned_value_v2.json", "learned_bid_v2.json"),
    "learned-v2-opponent": LearnedVersion(
        "训练版估值竞价（v2 + 对手报价统计）",
        "使用 v2 估值，在 v4 上只训练三个系数，分别对应已公开的对手报价中位数、"
        "价差和相邻两轮中位数的变化。6,000 局测试中，相对 v4 的收益差区间跨过零。",
        "learned_value_v2.json", "learned_bid_opponent.json"),
    "learned-v2-trajectory": LearnedVersion(
        "训练版估值竞价（v2 + 逐席轨迹出价）",
        "使用 v2 估值，按席位追踪公开报价，根据领头对手的近期报价、涨幅和第二名的报价调整出价。"
        "首轮沿用手写报价。交换前两席的 6,000 局测试中，相对手写出价和 v4 的收益差区间均跨过零。",
        "learned_value_v2.json", "learned_bid_trajectory.json"),
}


BOT_MODES = {
    "estimate": ("估值竞价", "用图鉴掉率和本席线索做手写估价，按轮次和已公开的对手报价决定出价。按预算选仪器。"),
    **{mode: (version.name, version.detail) for mode, version in LEARNED_VERSIONS.items()},
    "fixed": ("固定轮转", "按席位从 666、667、668 或 669 起步，之后逐轮循环。"
              "加赛遵守最低报价，常规轮随机用一件未用过的仪器。"),
}


WEB_MODES = {key: BOT_MODES[key] for key in ("estimate", "learned-100k", "learned-100k-value", "learned-round5")}


def default_bot_modes(count):
    return ["estimate" if offset == 0 else "fixed" for offset in range(count)]
