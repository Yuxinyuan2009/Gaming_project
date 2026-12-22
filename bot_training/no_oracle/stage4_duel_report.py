"""Render stage-four head-to-head duel results against existing repository strategies."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DUEL = ROOT / "runs" / "stage4" / "duel"
LOCKED = "A0:sample"
VARIANT_ORDER = ("A0:sample", "A0:median", "A1:sample", "A1:median",
                 "B:sample", "B:median", "Beq:sample", "Beq:median")
BUILTINS = {
    "estimate", "fixed", "learned-100k", "learned-round5", "learned-100k-value",
    "learned", "learned-v1", "learned-v2", "learned-v2-bid-v1", "learned-v2-bid-v2",
    "learned-v2-bid-v3", "learned-v2-bid-v5", "learned-v2-opponent",
    "learned-v2-trajectory",
}
LEGACY_PREFIX = ("old-E", "stage2-", "stage3-")


def money(value, signed=False):
    if value is None:
        return "—"
    return f"{value:+,.0f}" if signed else f"{value:,.0f}"


def ci(values):
    return f"[{values[0]:+,.0f}, {values[1]:+,.0f}]"


def percent(value):
    return f"{value * 100:.1f}%"


def category(name):
    if name in BUILTINS:
        return "竞技场内置"
    if name in ("linear", "round45"):
        return "仓库独立模型"
    if name.startswith(LEGACY_PREFIX):
        return "前代无 Oracle 导出"
    return "其他"


def significance(entry):
    lower, upper = entry["pooled"]["ci95"]
    if lower > 0:
        return "win"
    if upper < 0:
        return "loss"
    return "tie"


def tag_for(entry):
    kind = significance(entry)
    if kind == "win":
        return "*"
    if kind == "loss":
        return "†"
    return ""


def make(summary):
    lines = []
    add = lines.append
    variants = [v for v in VARIANT_ORDER if v in summary["results"]]
    rivals = list(summary["rivals"])
    locked = summary["results"][LOCKED]
    total_games = (len(variants) * len(summary["training_seeds"]) * len(rivals)
                   * summary["scenarios_per_rival"] * summary["rotations"])
    add("# 无 Oracle 第四阶段与仓库已有策略的同桌对比测试")
    add("")
    add("2026 年 12 月 18 日 · 依据主分支 `db45a85` · `paratera`（hostname：`ecs-uvyulnrl`）完成")
    add("")
    add("## 一、测试口径")
    add("")
    add("沿用仓库已有的同桌配对评测方式（`bot_training/no_oracle/duel_stage2.py`、"
        "`bot_training/round5/duel.py`）：每局四席为 `[待测策略, 对手, learned-100k 锚点, estimate 锚点]`，"
        "对每个新场景轮换四次座位，使每个策略在每个座次各出现一次。"
        f"测试场景由独立随机种子 `{summary['duel_seed']}` 生成，未用于第四阶段训练、开发、复核或正式外测。")
    add("")
    add(f"- 每个“训练种子 × 对手”使用 {summary['scenarios_per_rival']:,} 个场景 × 4 次座位轮换 = "
        f"{summary['games_per_seed_per_rival']:,} 局；三个训练种子合计 "
        f"{summary['games_per_rival']:,} 局/对手。")
    add(f"- 待测策略固定使用训练种子 6121801 / 6121802 / 6121803 的权重与导出模型，"
        "通过竞技场 `Runtime` 以 `inference={\"sample\"|\"median\"}` 的导出配置运行。"
        f"本报告共 {len(variants)} 个第四阶段变体 × {len(rivals)} 个仓库已有对手，合计 {total_games:,} 局。")
    add("- 对手覆盖：仓库全部 14 个内置 Bot 模式（`estimate`、`fixed`、`learned-100k`、"
        "`learned-100k-value`、`learned-round5` 以及各 `learned*` 版本）、`linear` 联合训练线性 Bot、"
        "`round45` 强化第四五轮模型，以及工作区 `build/` 中已有的前代无 Oracle 导出权重"
        "（第一阶段 `old-E`、第二阶段 `stage2-6121601/2/3`、第三阶段 `stage3-6121601/2/3`）。"
        "前代导出权重不属于 git 跟踪文件，已复制到服务器 `runs/stage4/legacy_models/` 并以同一竞技场接口加载。")
    add("- 统计：在同一场景、同一训练种子下先对四次座位轮换取均值，再计算 `待测净收益 − 对手净收益`。"
        "汇总区间按场景分层同步重采样 5,000 次（三个训练种子共用同一组场景重采样）；正差值表示待测策略在"
        "同一桌对局中比对手多赚。绝对净收益只用于本场对局内部对照，因不同对手阵容的锚点与竞争结构不同，"
        "不应把不同行的绝对净收益当作跨对局排名。")
    add("")
    add("## 二、锁定策略 `A0:sample` 对仓库已有策略")
    add("")
    add("| 排名 | 对手策略 | 类别 | 待测−对手（金贝铢/局） | 95% 区间 | 三训练种子差值（6121801 / 6121802 / 6121803） | 待测净收益 / 对手净收益 | 待测胜率 / 对手胜率 | 待测仪器费 / 对手仪器费 |")
    add("|---:|---|---|---:|---|---|---:|---:|---:|")
    ordered = sorted(rivals, key=lambda name: locked[name]["pooled"]["gain"], reverse=True)
    for rank, name in enumerate(ordered, 1):
        entry = locked[name]
        pooled = entry["pooled"]
        seeds = " / ".join(money(entry["seeds"][str(seed)]["gain"], True)
                           for seed in summary["training_seeds"])
        add(f"| {rank} | {entry['label']} (`{name}`) | {category(name)} | "
            f"{money(pooled['gain'], True)} | {ci(pooled['ci95'])} | {seeds} | "
            f"{money(pooled['new_net'])} / {money(pooled['rival_net'])} | "
            f"{percent(pooled['new_win_rate'])} / {percent(pooled['rival_win_rate'])} | "
            f"{money(pooled['new_fee'])} / {money(pooled['rival_fee'])} |")
    add("")
    wins = [name for name in ordered if significance(locked[name]) == "win"]
    losses = [name for name in ordered if significance(locked[name]) == "loss"]
    ties = [name for name in ordered if significance(locked[name]) == "tie"]
    add("### 判读")
    add("")
    add(f"- 锁定策略的汇总配对差值在 95% 区间下界高于零（显著多赚）的对手共 **{len(wins)}** 个："
        + ("、".join(f"`{name}`" for name in wins) if wins else "无") + "。")
    add(f"- 汇总区间上界低于零（显著少赚）的对手共 **{len(losses)}** 个："
        + ("、".join(f"`{name}`" for name in losses) if losses else "无") + "。")
    add(f"- 区间跨零、当前样本不能判定差异的对手共 **{len(ties)}** 个："
        + ("、".join(f"`{name}`" for name in ties) if ties else "无") + "。")
    add("- 锁定策略在开发/复核/外测中的目标对手 `learned-100k`、`learned-round5`、`round45`、`linear`、"
        "`estimate` 均位于本表；其中对强基线 `round45`、`learned-round5`、`learned-100k` 的差值明显为负，"
        "说明当前无 Oracle 自博弈模型仍不及仓库中已有的成熟训练/规则模型。"
        "对前代无 Oracle 导出权重则多数显著为正，表明第四阶段长训 C 相对早期自博弈版本有提升。")
    add("")
    if len(variants) > 1:
        add("## 三、第四阶段其他变体对仓库已有策略（补充矩阵）")
        add("")
        add("表中数值为各变体相对对手的汇总配对差值（金贝铢/局）；`*` 表示该变体汇总 95% 区间下界 > 0，"
            "`†` 表示汇总 95% 区间上界 < 0，无标记为区间跨零。行按 `A0:sample` 的差值降序排列。")
        add("")
        header = "| 对手策略 | " + " | ".join(f"`{variant}`" for variant in variants) + " |"
        add(header)
        add("|---|" + "---:|" * len(variants))
        for name in ordered:
            cells = []
            for variant in variants:
                entry = summary["results"][variant][name]
                cells.append(f"{money(entry['pooled']['gain'], True)}{tag_for(entry)}")
            add(f"| {locked[name]['label']} (`{name}`) | " + " | ".join(cells) + " |")
        add("")
        add("### 各变体显著胜负计数")
        add("")
        add("| 变体 | 显著多赚对手数 | 显著少赚对手数 | 区间跨零对手数 | 对 `round45` 差值 | 对 `learned-100k` 差值 | 对 `linear` 差值 | 对 `estimate` 差值 |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|")
        for variant in variants:
            table = summary["results"][variant]
            n_win = sum(significance(table[name]) == "win" for name in rivals)
            n_loss = sum(significance(table[name]) == "loss" for name in rivals)
            n_tie = len(rivals) - n_win - n_loss
            def cell(name):
                entry = table[name]
                return f"{money(entry['pooled']['gain'], True)} {ci(entry['pooled']['ci95'])}{tag_for(entry)}"
            add(f"| `{variant}` | {n_win} | {n_loss} | {n_tie} | {cell('round45')} | "
                f"{cell('learned-100k')} | {cell('linear')} | {cell('estimate')} |")
        add("")
    add("## 四、产物与复现")
    add("")
    add("- 代码：`bot_training/no_oracle/stage4_duel.py`（同桌测试与汇总）、`stage4_duel_report.py`（本报告）。")
    add("- 汇总 JSON：`bot_training/reports/no_oracle_stage4_duel.json`；服务器原始逐局数组：`runs/stage4/duel/raw/*.npz`。")
    add("- 复现（仓库根目录）：")
    add("")
    add("```sh")
    add("export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1")
    add("python bot_training/no_oracle/stage4_duel.py --variants A0:sample,A0:median,A1:sample,A1:median,B:sample,B:median,Beq:sample,Beq:median --rivals all --scenarios 1500 --workers 4 --skip-existing")
    add("python bot_training/no_oracle/stage4_duel_report.py")
    add("```")
    add("")
    return "\n".join(lines)


def main():
    summary = json.loads((DUEL / "summary.json").read_text(encoding="utf8"))
    text = make(summary)
    path = ROOT / "bot_training" / "no_oracle" / "STAGE4_DUEL.md"
    path.write_text(text + "\n", encoding="utf8")
    print("wrote", path)


if __name__ == "__main__":
    main()
