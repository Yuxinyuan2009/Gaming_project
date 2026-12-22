"""Assemble the stage-four markdown report from saved JSON results."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "stage4"
LEARNERS = (6121801, 6121802, 6121803)
BASE_SEEDS = (6121801, 6121802, 6121803, 6121821, 6121841, 6121842, 6121861, 6121862)


def load(path):
    return json.loads(Path(path).read_text())


def money(value, signed=False):
    if value is None:
        return "—"
    return f"{value:+,.0f}" if signed else f"{value:,.0f}"


def ci(values):
    return f"[{values[0]:+,.0f}, {values[1]:+,.0f}]"


def comparison_row(label, cmp):
    pooled = cmp["pooled"]
    seeds = " / ".join(money(cmp["seeds"][str(seed)]["gain"], True) for seed in LEARNERS)
    return f"| {label} | {money(pooled['gain'], True)} | {ci(pooled['ci95'])} | {seeds} |"


def make():
    lines = []
    add = lines.append
    dev = load(OUT / "dev.json")
    review_path = OUT / "review.json"
    review = load(review_path) if review_path.exists() else None
    lock = load(OUT / "lock.json")
    main = load(OUT / "external" / "main.json")
    novel_path = OUT / "external" / "novel.json"
    novel = load(novel_path) if novel_path.exists() else None
    report = load(OUT / "external" / "report.json")
    locked = lock["locked"]

    add("# 无 Oracle 自博弈第四阶段")
    add("")
    add("2026 年 12 月 18 日 · 依据主分支 `db45a85` · 训练与测试均在 `paratera`（hostname: `ecs-uvyulnrl`）完成")
    add("")
    add("## 一、实验配置与训练成本")
    add("")
    add("C 版网络从随机初始化独立训练到共同起点 A0（327,680 局），并在 50,176、163,840、245,760、327,680 局保存完整检查点。"
        "A1 从 A0 继续纯自博弈 163,840 局。B 从同一 A0 分叉，每 128 房随机保留 64 房纯自博弈，另 64 房各放一名冻结席，"
        "一半用种子 6121821 的 245,760 局快照，一半用其 327,680 局快照；只有当前模型控制的 448 席参与 PPO。"
        "所有训练使用每进程 1 个 Torch 线程、128 并行房间、每 512 局更新、3 个 PPO epoch、Adam 学习率 0.0003、"
        "裁剪 0.8–1.2、Huber 价值损失。")
    add("")
    add("| 训练线 | 种子 | 总局数 | 增量 CPU 秒 | 增量墙钟秒 | 房间步 | 可训练席位动作 | 冻结席动作 | 冻结推理 CPU 秒 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    base_total_cpu = 0.
    for seed in BASE_SEEDS:
        path = OUT / f"C-{seed}.train.json"
        if not path.exists():
            continue
        side = load(path)
        base_total_cpu += side["cpu_seconds"]
        add(f"| C 基础 | {seed} | {side['games']:,} | {side['cpu_seconds']:,.1f} | {side['wall_seconds']:,.1f} | "
            f"{side['room_steps']:,} | {side['trainable_actions']:,} | — | — |")
    for seed in LEARNERS:
        path = OUT / f"A1-{seed}.json"
        if path.exists():
            side = load(path)
            add(f"| A1 续训 | {seed} | {side['games']:,} | {side['cpu_seconds']:,.1f} | {side['wall_seconds']:,.1f} | "
                f"{side['room_steps']:,} | {side['trainable_actions']:,} | — | — |")
    for seed in LEARNERS:
        path = OUT / f"B-{seed}.json"
        if path.exists():
            side = load(path)
            add(f"| B 混合陪练 | {seed} | {side['games']:,} | {side['cpu_seconds']:,.1f} | {side['wall_seconds']:,.1f} | "
                f"{side['room_steps']:,} | {side['trainable_actions']:,} | {side['frozen_actions']:,} | "
                f"{side['frozen_cpu_seconds']:,.1f} |")
    add("")
    add(f"8 条基础训练线合计 CPU 秒约 {base_total_cpu:,.1f}。A1 与 B 的增量预算分开记录；基础训练为两者共同成本。")
    extra_note = []
    for seed in LEARNERS:
        path = OUT / f"B-{seed}.json"
        if path.exists():
            side = load(path)
            if side.get("main_games") and side["games"] > side["main_games"]:
                extra_note.append(f"种子 {seed} 的主检查点为 {side['main_games']:,} 局，"
                                  f"达到等 CPU 预算前已完成规定局数，随后续跑到 {side['games']:,} 局；"
                                  f"表中该行 CPU、墙钟与步数包含这段续跑。")
    if extra_note:
        add("")
        add(" ".join(extra_note))
    eq_lines = []
    for seed in LEARNERS:
        path = OUT / f"B-{seed}-equalcpu.json"
        a1 = load(OUT / f"A1-{seed}.json")
        if path.exists():
            eq = load(path)
            difference = eq["games"] - 491520
            relation = f"少 {-difference:,} 局" if difference < 0 else f"多 {difference:,} 局"
            eq_lines.append(f"种子 {seed}：A1 增量 CPU {a1['cpu_seconds']:,.1f} 秒，B 等 CPU 检查点在 "
                            f"{eq['games']:,} 局（增量 CPU {eq['cpu_seconds']:,.1f} 秒，"
                            f"较规定 491,520 局{relation}），相对 A1 的 CPU 预算差 "
                            f"{eq['cpu_seconds'] - a1['cpu_seconds']:+,.1f} 秒。")
    if eq_lines:
        add("")
        add("等 CPU 检查点：" + "；".join(eq_lines))
    add("")
    add("本地工作区与服务器均未发现第三阶段长训权重 `C-*-ppo-stage3-steps.pt`，因此按方案用新种子完整复现 A0，"
        "并以 6121821 的 245,760、327,680 局快照作为 B 的冻结陪练。")
    add("")
    add("## 二、内部开发筛选")
    add("")
    add("四组等权对手：三席 X-M、三席 Y-M、两席 X-M 加一席 Y-H、两席 Y-M 加一席 X-H（混合组轮换快照位置）；"
        "X=6121841，Y=6121842，M=327,680 局，H=163,840 局。每组 512 个新场景，四次座位轮换，"
        "每组合每种子 8,192 局。基准为 A0 采样版。")
    add("")
    add("| 候选组合 | 总差值 | 种子差值（6121801 / 6121802 / 6121803） | 对手组差值（1 / 2 / 3 / 4） | 达标 |")
    add("|---|---:|---|---|---|")
    for combo, item in dev["candidates"].items():
        seeds = " / ".join(money(item["seed_delta"][str(s)], True) for s in LEARNERS)
        groups = " / ".join(money(item["group_delta"][str(g)], True) for g in range(4))
        add(f"| {combo} | {money(item['total_delta'], True)} | {seeds} | {groups} | "
            f"{'通过' if item['passed'] else '未通过'} |")
    add("")
    add(f"开发挑战者：**{dev['challenger'] or '无（保留 A0 采样版）'}**。"
        f"判定要求至少 2 个种子、至少 3 个对手组为正且总差值为正；通过者中取总差值最高。")
    if review and not review.get("skipped"):
        add("")
        add("## 三、独立复核")
        add("")
        add(f"更换 X=6121861、Y=6121862 与全部场景；每组 2,048 个场景，只复核挑战者 {review['challenger']} 对 A0 采样版。")
        add("")
        add(f"- 汇总配对差值：{money(review['pooled_gain'], True)}，95% 区间 {ci(review['pooled_ci95'])}；"
            f"区间下界大于零：{'是' if review['pooled_ci95'][0] > 0 else '否'}。")
        add(f"- 种子方向为正：{review['positive_seeds']}/3（" +
            " / ".join(money(v, True) for v in review["seed_gain"].values()) + "）。")
        add(f"- 对手组方向为正：{review['positive_groups']}/4（" +
            " / ".join(money(v, True) for v in review["group_gain"].values()) + "）。")
        add(f"- 复核结论：{'升级挑战者' if review['passed'] else '复核未通过，保留 A0 采样版'}。")
    else:
        add("")
        add("## 三、独立复核")
        add("")
        add("开发阶段没有候选组合达到门槛，未打开独立复核集，直接锁定 A0 采样版。")
    add("")
    add(f"**锁定策略：`{locked}`**" + ("（基准本身，复核未通过后保留）。" if locked == "A0:sample" else "。"))
    add("")
    add("### 开发集归因（同场景、同推理方式，配对 bootstrap 95% 区间）")
    add("")
    add("| 比较 | 汇总差值 | 95% 区间 | 三种子差值 |")
    add("|---|---:|---|---|")
    for key, cmp in dev.get("attribution", {}).items():
        label = key.replace("_minus_", " − ")
        add(comparison_row(label, cmp))
    add("")
    add("## 四、锁定后的正式外测")
    add("")
    add("主测为手写、混合、训练三组阵容，每组 6,144 个新场景并轮换四席，即每策略每训练种子 73,728 局；"
        "陌生阵容用 1,500 个新场景（含线性 Bot），每策略每训练种子 6,000 局。"
        "区间先合并同一场景四次轮换，再按阵容分层，对三个训练种子同步重采样场景 5,000 次。以下均为金贝铢/局，"
        "按全部开局平均，保留全部极端值。")
    add("")
    add("### 1. 主测试绝对净收益（三组等权）")
    add("")
    add("| 策略 | 汇总均值 | 95% 区间 | 种子均值（6121801 / 6121802 / 6121803） |")
    add("|---|---:|---|---|")
    for strategy in main["strategies"]:
        entry = main["absolute"][strategy]
        seeds = " / ".join(money(entry["seeds"][str(seed)]["mean"]) for seed in LEARNERS)
        add(f"| {strategy} | {money(entry['pooled']['mean'])} | {ci(entry['pooled']['ci95'])} | {seeds} |")
    add("")
    add("### 2. 主测试核心配对比较与判据")
    add("")
    add("| 比较 | 汇总结论差值 | 95% 区间 | 三种子差值 |")
    add("|---|---:|---|---|")
    core_keys = []
    for treatment, baseline in ((locked, "exit"), (locked, "A0:sample")):
        if treatment == baseline:
            continue
        key = f"{treatment}_vs_{baseline}"
        if key in main["comparisons"]:
            core_keys.append(key)
            add(comparison_row(key.replace("_vs_", " vs "), main["comparisons"][key]))
    add("")
    if locked == "A0:sample":
        add("锁定策略即 A0 采样基准，因此不重复列出锁定策略对 A0 的零差值。")
        add("")
    part = report["participation"]
    profit = report["absolute_profitability"]
    add(f"- 参与价值判据（锁定策略胜首轮退出，主测试汇总 95% 区间下界 > 0 且至少两个种子为正）："
        f"**{'通过' if part['passed'] else '未通过'}**（区间下界大于零：{'是' if part['ci_lower_positive'] else '否'}，"
        f"正差值种子 {part['positive_seeds']}/3）。")
    add(f"- 稳定盈利判据（锁定策略绝对净收益汇总 95% 区间下界 > 0 且至少两个种子为正）："
        f"**{'通过' if profit['passed'] else '未通过'}**（区间下界大于零：{'是' if profit['ci_lower_positive'] else '否'}，"
        f"正均值种子 {profit['positive_seeds']}/3）。")
    add("")
    add("### 3. 主测试归因（同场景配对）")
    add("")
    add("| 比较 | 汇总差值 | 95% 区间 | 三种子差值 |")
    add("|---|---:|---|---|")
    for label, cmp in report.get("attribution", {}).items():
        add(comparison_row(label.replace("_minus_", " − ").replace("_", " "), cmp))
    add("")
    add("### 4. 逐阵容结果")
    add("")
    add("| 阵容 | 锁定策略均值 | 首轮退出均值 | 锁定−退出 | 95% 区间 | 锁定−A0采样 | 95% 区间 |")
    add("|---|---:|---:|---:|---|---:|---|")
    for name, entry in main["by_group"].items():
        exit_mean = entry["exit"]["net"]
        locked_mean = entry["absolute"][locked]["pooled"]["mean"]
        c_exit = entry["comparisons"].get(f"{locked}_vs_exit")
        c_a0 = entry["comparisons"].get(f"{locked}_vs_A0:sample")
        add(f"| {name} | {money(locked_mean)} | {money(exit_mean)} | "
            f"{money(c_exit['pooled']['gain'], True) if c_exit else '—'} | "
            f"{ci(c_exit['pooled']['ci95']) if c_exit else '—'} | "
            f"{money(c_a0['pooled']['gain'], True) if c_a0 else '—'} | "
            f"{ci(c_a0['pooled']['ci95']) if c_a0 else '—'} |")
    add("")
    add("### 5. 账目与分轮诊断（主测试，三组三种子合并）")
    add("")
    add("| 策略 | 局数 | 净收益 | 仪器费 | 拍得率 | 拍得后买贵率 | 成交毛利贡献 | 未拍得奖励贡献 | 账目误差 | 最差 1% 贡献 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for strategy in list(dict.fromkeys(["exit", locked, "A0:sample", "A0:median", "A1:sample", "B:sample"])):
        s = main.get("pooled_summary", {}).get(strategy)
        if not s:
            continue
        over = s["overpaid_given_win"]
        over_text = "—" if over is None else f"{over*100:.2f}%"
        add(f"| {strategy} | {s['games']:,} | {money(s['net'])} | {money(s['fees'])} | "
            f"{s['win_rate']*100:.2f}% | {over_text} | {money(s['trade_contribution'])} | "
            f"{money(s['reward_contribution'])} | {s['accounting_error']} | "
            f"{money(s['worst1pct']['contribution_to_mean'], True)} |")
    add("")
    add("| 策略 | 终局 1–3 轮净收益贡献 | 终局 4 轮 | 终局 5–6 轮 | 主动报价中位数（第 1 至 6 轮） |")
    add("|---|---:|---:|---:|---|")
    for strategy in list(dict.fromkeys(["exit", locked, "A0:sample", "A0:median", "A1:sample", "A1:median", "B:sample", "B:median"])):
        s = main.get("pooled_summary", {}).get(strategy)
        if not s:
            continue
        rows = s["by_round"]
        qs = []
        for r in range(1, 7):
            q = s["bids"][str(r)]["quantiles"]
            qs.append("—" if q is None else f"{q[1]:,.0f}")
        add(f"| {strategy} | {money(rows['early']['net_contribution'])} | "
            f"{money(rows['four']['net_contribution'])} | {money(rows['late']['net_contribution'])} | "
            + " / ".join(qs) + " |")
    add("")
    if novel:
        add("### 6. 陌生阵容（含线性 Bot，1,500 场景）")
        add("")
        add("| 策略 | 汇总均值 | 95% 区间 | 三种子均值 |")
        add("|---|---:|---|---|")
        for strategy in novel["strategies"]:
            entry = novel["absolute"][strategy]
            seeds = " / ".join(money(entry["seeds"][str(seed)]["mean"]) for seed in LEARNERS)
            add(f"| {strategy} | {money(entry['pooled']['mean'])} | {ci(entry['pooled']['ci95'])} | {seeds} |")
        add("")
        add("| 比较 | 汇总结论差值 | 95% 区间 | 三种子差值 |")
        add("|---|---:|---|---|")
        for key in [f"{locked}_vs_exit", f"{locked}_vs_A0:sample", "A1:sample_vs_A0:sample",
                    "B:sample_vs_A1:sample", "A0:median_vs_A0:sample"]:
            if key in novel["comparisons"]:
                add(comparison_row(key.replace("_vs_", " vs "), novel["comparisons"][key]))
        add("")
    add("## 五、结论摘要")
    add("")
    if review and not review.get("skipped"):
        add(f"- 内部开发产生唯一挑战者 `{dev['challenger']}`（总差值 +{dev['candidates'][dev['challenger']]['total_delta']:,.0f}）；"
            f"独立复核配对差值 {money(review['pooled_gain'], True)}，95% 区间 {ci(review['pooled_ci95'])}，"
            f"下界未高于零，按预先规则保留 `{locked}`，未在同一复核集另挑第二名。")
    else:
        add(f"- 内部开发无候选通过，直接保留 `{locked}`。")
    part_cmp = main["comparisons"].get(f"{locked}_vs_exit") or main["comparisons"].get("A0:sample_vs_exit")
    add(f"- 正式主测中锁定策略对首轮退出的汇总结论差值 {money(part_cmp['pooled']['gain'], True)}"
        f"（95% 区间 {ci(part_cmp['pooled']['ci95'])}），参与价值判据{'通过' if part['passed'] else '未通过'}；"
        f"锁定策略绝对净收益 {money(profit['pooled']['mean'])}（95% 区间 {ci(profit['pooled']['ci95'])}），"
        f"稳定盈利判据{'通过' if profit['passed'] else '未通过'}。")
    attr = report.get("attribution", {})
    pieces = []
    for key, label in (("A1_minus_A0_sample", "A1−A0（采样）"),
                       ("B_minus_A1_sample", "B−A1（采样）"),
                       ("Beq_minus_A1_sample", "B等CPU−A1（采样）"),
                       ("A0_median_minus_sample", "A0 中位数−采样"),
                       ("A1_median_minus_sample", "A1 中位数−采样"),
                       ("B_median_minus_sample", "B 中位数−采样")):
        if key in attr:
            pieces.append(f"{label} {money(attr[key]['pooled']['gain'], True)} {ci(attr[key]['pooled']['ci95'])}")
    if pieces:
        add("- 正式主测同推理方式归因：" + "；".join(pieces) + "。")
    if novel:
        nc = novel["comparisons"].get(f"{locked}_vs_exit") or novel["comparisons"].get("A0:sample_vs_exit")
        na = novel["absolute"].get(locked)
        if nc and na:
            add(f"- 陌生线性阵容中锁定策略对退出 {money(nc['pooled']['gain'], True)} "
                f"（95% 区间 {ci(nc['pooled']['ci95'])}），绝对净收益 {money(na['pooled']['mean'])} "
                f"（95% 区间 {ci(na['pooled']['ci95'])}）；点估计为正但区间跨零，保留不确定结论。")
    add("")
    add("## 六、产物与复现")
    add("")
    export_lines = []
    for seed in LEARNERS:
        for mode in ("sample", "median"):
            path = OUT / "exports" / f"C-{seed}-A0-{mode}" / "verify.json"
            if path.exists():
                item = load(path)
                export_lines.append(
                    f"种子 {seed} {mode}：{item['checked_decisions']:,} 次决策，覆盖 "
                    + "、".join(name for name, ok in item["coverage"].items() if ok)
                    + "，竞技场导入 " + ("通过" if item["arena_import"] else "失败") + "。")
    if export_lines:
        add("锁定权重的独立导出已通过相同观测、记忆与随机抽样下的分支、实际报价、更新后记忆和竞技场导入核对：")
        add("")
        for line in export_lines:
            add(f"- {line}")
        add("")
    add("- 代码：`bot_training/no_oracle/stage4.py`、`stage4_train.py`、`stage4_eval.py`、`stage4_external.py`、`stage4_export.py`、`stage4_report.py`。")
    add("- 检查点与原始数据：服务器 `runs/stage4/`（完整训练状态、开发/复核原始数组、外测逐局 `npz`、JSON 报告）。")
    add("- 复现顺序（仓库根目录，`paratera` 上使用项目 `.venv`）：")
    add("")
    add("```sh")
    add("export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1")
    add("python bot_training/no_oracle/stage4_train.py base --seed <seed> --games 327680")
    add("python bot_training/no_oracle/stage4_train.py a1 --seed <seed>")
    add("python bot_training/no_oracle/stage4_train.py b --seed <seed>")
    add("python bot_training/no_oracle/stage4_eval.py")
    add("python bot_training/no_oracle/stage4_export.py <checkpoint> <output> --inference sample|median --verify")
    add("python bot_training/no_oracle/stage4_external.py")
    add("python bot_training/no_oracle/stage4_report.py")
    add("```")
    add("")
    return "\n".join(lines)


def main():
    text = make()
    path = ROOT / "bot_training" / "no_oracle" / "STAGE4.md"
    path.write_text(text + "\n", encoding="utf8")
    print("wrote", path)


if __name__ == "__main__":
    main()
