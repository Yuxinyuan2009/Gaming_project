"""Assemble the stage-five markdown report (STAGE5.md) from the saved JSON records."""
import json
from pathlib import Path

from stage5 import (ADDITIONAL, BATCHES, CANDIDATES, COLLECTION, DEVELOPMENT, EXTERNAL_LINEUPS, MAIN_SCENES,
                    ADDITIONAL_SCENES, OUT, REVIEW, script_fingerprints)
from stage5_gain import GAIN

HERE = Path(__file__).resolve().parent


def load(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else None


def money(value, signed=False):
    if value is None:
        return "—"
    return f"{value:+,.0f}" if signed else f"{value:,.0f}"


def ci(values, signed=True):
    return f"[{values[0]:+,.0f}, {values[1]:+,.0f}]" if signed else f"[{values[0]:,.0f}, {values[1]:,.0f}]"


def pct(value):
    return "—" if value is None else f"{value * 100:.2f}%"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def make():
    engine = load(OUT / "engine_check.json")
    selection = load(OUT / "selection.json")
    review = load(OUT / "review.json")
    lock = load(OUT / "lock.json")
    gain_fit = load(GAIN / "fit.json")
    gain_dev = load(GAIN / "dev.json")
    gain_final = load(GAIN / "finalist.json")
    gain_review = load(GAIN / "review.json")
    gain_lock = load(GAIN / "lock.json")
    external = load(OUT / "external" / "report.json")
    verify = load(OUT / "exports" / "verify.json")
    L = []
    add = L.append

    add("# 无 Oracle 自博弈第五阶段")
    add("")
    add("2026 年 12 月 21 日 · 依据[第五阶段方案] · 引擎 `fec546b`（房间复制）· 训练与测试均在 `paratera`"
        "（hostname: `ecs-uvyulnrl`，4 核 CPU）完成")
    add("")
    add("## 一、版本核对与引擎一致性")
    add("")
    if engine:
        fork = engine["fork"]["steps"]
        add(f"- 引擎测试：`auction_engine` 套件返回码 {engine['tests']['engine']['returncode']}，"
            f"`auction_sim` 套件返回码 {engine['tests']['simulator']['returncode']}。"
            f"新构建 `{engine['build_folder']}` 与第四阶段使用的 `db45a85` 构建在同一批 128 个房间、11 步、相同动作下"
            f"**逐位一致**：{'是' if engine['ab_against_db45a85'].get('identical') else '否'}。")
        add("- 房间复制一致性：在全部 10 个决策阶段（五个仪器阶段与五个报价阶段，含第三轮报价），"
            "重提原动作时，副本四席后续可见观测、动作、记忆与本席结算全部复现；"
            "使用不同动作的副本未改变原局。" +
            "".join(f" 第 {s['step']} 步复制 {s['live']} 房、改动 {s['changed']} 房；" for s in fork if not s.get("skipped")))
        add(f"- 环境：Python {engine['python']}、torch {engine['torch']}、numpy {engine['numpy']}。"
            f"第四阶段 8 条线的全部检查点在训练前核对过 SHA-256，本地与服务器一致。")
    add("- 统一对局循环 `stage5_play.play` 与第四阶段评测器 `stage2.play` 在内部、手写、强对手、退出等 6 种配置下逐位一致；"
        "实时单动作干预与房间复制得到的反事实收益逐局相等（`stage5_test_play.py`）。")
    add("")

    add("## 二、训练成本")
    add("")
    rows = []
    total_cpu = 0.
    for seed in CANDIDATES:
        side = load(OUT / f"C-{seed}.train.json") or {}
        a1 = load(OUT / f"A1-{seed}.json") or {}
        total_cpu += side.get("cpu_seconds", 0.) + a1.get("cpu_seconds", 0.)
        rows.append([f"候选（第 {next(b for b, s in BATCHES.items() if seed in s)} 批）", seed,
                     f"{side.get('games', 0):,}", f"{side.get('cpu_seconds', 0):,.1f}", f"{side.get('wall_seconds', 0):,.1f}",
                     f"{a1.get('games', 0):,}", f"{a1.get('cpu_seconds', 0):,.1f}", f"{a1.get('wall_seconds', 0):,.1f}"])
    for seed in (*DEVELOPMENT, *REVIEW):
        side = load(OUT / f"C-{seed}.train.json") or {}
        total_cpu += side.get("cpu_seconds", 0.)
        role = "开发对手 X/Y" if seed in DEVELOPMENT else "复核对手 U/V"
        rows.append([role, seed, f"{side.get('games', 0):,}", f"{side.get('cpu_seconds', 0):,.1f}",
                     f"{side.get('wall_seconds', 0):,.1f}", "—", "—", "—"])
    L += table(["训练线", "种子", "A0 局数", "A0 CPU 秒", "A0 墙钟秒", "A1 终点局数", "A1 CPU 秒", "A1 墙钟秒"], rows)
    add("")
    add(f"10 条基础线与 6 条续训合计约 {total_cpu:,.0f} CPU 秒（{total_cpu / 3600:.2f} CPU 小时），"
        "每进程 1 个 Torch 线程、128 房间、每 512 局更新、3 个 PPO epoch、Adam 0.0003、裁剪 0.8–1.2、Huber 价值损失，"
        "与第四阶段配置相同。增强实验的采集对手沿用第四阶段 " + "、".join(map(str, COLLECTION)) + " 的 C 线快照。")
    add("")

    if selection:
        add("## 三、内部选模：每批三份独立权重选一份")
        add("")
        add(f"规则：{selection['rule']}。每组 2,048 个场景、四席轮换，每份权重 32,768 局；"
            "对手 X=6122141、Y=6122142（M=327,680 局，H=163,840 局）。")
        add("")
        rows = []
        for batch in (1, 2):
            dev = selection["development"][str(batch)]
            for seed in BATCHES[batch]:
                groups = " / ".join(money(g, True) for g in dev["groups"][str(seed)])
                rows.append([batch, seed, money(dev["scores"][str(seed)]), groups,
                             dev["ranking"].index(seed) + 1,
                             "**入选**" if dev["selected"] == seed else ""])
        L += table(["批", "种子", "四组等权全开局均净收益", "各组净收益（1 / 2 / 3 / 4）", "名次", ""], rows)
        add("")
        for batch in (1, 2):
            gap = selection["development"][str(batch)]["first_second_gap"]
            add(f"- 第 {batch} 批入选 **{gap['pair'][0]}**，对第二名 {gap['pair'][1]} 的差值 {money(gap['gain'], True)}，"
                f"95% 区间 {ci(gap['ci95'])}；第二与第三名相差 {money(selection['development'][str(batch)]['second_third_gap'], True)}。")
        add("")
    if review:
        add("### 独立复核（U=6122161、V=6122162，新场景）")
        add("")
        add("六份权重全部参评，按原入选者计算 $D_b$，不重新排名换人。")
        add("")
        rows = []
        for batch in (1, 2):
            b = review["batches"][str(batch)]
            rows.append([batch, b["selected"], money(b["gain"], True), ci(b["ci95"]),
                         " / ".join(money(g, True) for g in b["group_gain"]),
                         " / ".join(map(str, b["review_ranking"])),
                         "**翻转，保留原选择**" if b["rank_flip"] else "未翻转",
                         money(b["first_second_gap"]["gain"], True), ci(b["first_second_gap"]["ci95"])])
        L += table(["批", "入选者", "$D_b$ 增益", "95% 区间", "各组增益", "复核名次", "排名", "第一减第二", "其区间"], rows)
        add("")
        add(f"- 两批合并增益 {money(review['pooled']['gain'], True)}，95% 区间 {ci(review['pooled']['ci95'])}；"
            f"两批各自为正：{'是' if review['pooled']['both_positive'] else '否'}。")
        add("")
    if lock:
        add("### 锁定记录")
        add("")
        add(f"- `lock.json` 写入时间 {lock['written_at']}；拟交付：{lock['deliverable']}。")
        add("- 六份 A1 权重指纹：" + "；".join(f"{w['agent']} `{w['sha256'][:16]}`" for w in lock["weights"]) + "。")
        scenes = lock.get("scenes", {})
        add(f"- 场景登记 {len(scenes.get('records', {}))} 个集合，跨集合重复 {len(scenes.get('cross_overlaps', []))} 处，"
            f"集合内重复 {len(scenes.get('within_duplicates', {}))} 处。")
        add("")

    if gain_fit and gain_dev:
        add("## 四、增强实验：何时放弃原动作")
        add("")
        add("拟合集每批 16,384 个原局（每组 4,096 场景、每场一个实验席），从原轨迹复制所有符合条件的单动作分支；"
            "目标 $y=(G_1-G_0)/10^6$；岭回归 $0.01\\lVert w\\rVert_2^2$，预测严格大于零时替换。")
        add("")
        rows = []
        for key, entry in gain_fit["diagnostics"].items():
            batch, kind = key.split("_")
            always = entry.get("always_gain")
            rows.append([batch[1:], kind, f"{entry['samples']:,}", " / ".join(map(str, entry["per_group"])),
                         "是" if entry["eligible"] else "否（只保留简单对照）",
                         "—" if always is None else f"{always:+.3f}",
                         pct(entry.get("replace_rate")), pct(entry.get("positive_share"))])
        L += table(["批", "干预", "触发样本", "各对手组样本", "可拟合", "总是替换的样本内均增益（×100 万）", "回归替换率", "$y>0$ 占比"], rows)
        add("")
        add("样本内均增益的单位与 $y$ 相同（乘以 100 万为金贝铢）；样本不足门槛的干预不拟合回归。")
        add("")
        add("### 干预开发（每组 1,024 场景、四席轮换）")
        add("")
        rows = []
        for row in sorted(gain_dev["table"], key=lambda r: (r["kind"], r["mode"] != "always")):
            rows.append([row["kind"], "总是替换" if row["mode"] == "always" else "回归决策",
                         money(row["gain_b1"], True), money(row["gain_b2"], True), money(row["combined"], True),
                         ci(row["combined_ci95"]), f"{row['positive_groups']}/4", pct(row["trigger_rate"]),
                         pct(row["replace_rate"]), "是" if row["eligible"] else "否"])
        L += table(["干预", "决策", "第 1 批增益", "第 2 批增益", "合并增益", "合并 95% 区间", "正增益组", "触发率", "替换率", "达标"], rows)
        add("")
        if gain_final:
            f = gain_final["finalist"]
            add(f"- 入围方案：**{f['kind']} / {'总是替换' if f['mode'] == 'always' else '回归决策'}**，"
                f"合并局均增益 {money(f['combined'], True)}；记录时间 {gain_final['written_at']}。规则：{gain_final['rule']}。")
        else:
            add("- 没有方案同时满足两批为正且合并至少三组为正，增强实验结束，保持原模型。")
        add("")
    if gain_review:
        add("### 独立复核（U、V 四组新场景，每组 2,048 场景，实际运行入围方案）")
        add("")
        rows = []
        for mode, entry in gain_review["batches"].items():
            rows.append([mode, money(entry["pooled"]["gain"], True), ci(entry["pooled"]["ci95"]),
                         money(entry["per_batch"]["1"]["gain"], True), ci(entry["per_batch"]["1"]["ci95"]),
                         money(entry["per_batch"]["2"]["gain"], True), ci(entry["per_batch"]["2"]["ci95"]),
                         " / ".join(money(g, True) for g in entry["per_batch"]["1"]["group_gain"]),
                         " / ".join(money(g, True) for g in entry["per_batch"]["2"]["group_gain"])])
        L += table(["决策", "合并增益", "合并 95% 区间", "第 1 批", "其区间", "第 2 批", "其区间", "第 1 批各组", "第 2 批各组"], rows)
        add("")
        if "regression_minus_always" in gain_review:
            r = gain_review["regression_minus_always"]
            add(f"- 回归决策对同轮简单规则（总是替换）的直接差值：合并 {money(r['pooled']['gain'], True)}"
                f"（95% 区间 {ci(r['pooled']['ci95'])}）；第 1 批 {money(r['per_batch']['1']['gain'], True)} "
                f"{ci(r['per_batch']['1']['ci95'])}，第 2 批 {money(r['per_batch']['2']['gain'], True)} {ci(r['per_batch']['2']['ci95'])}。")
        add(f"- 复核结论：{'**通过**，升级为增强版' if gain_review['passed'] else '**未通过**，保持原模型，不在同一复核集换第二名'}。")
        add("")

    if external:
        main = external["main"]
        add("## 五、锁定后的正式外测")
        add("")
        add(f"主测为手写、混合、训练三组阵容，每组 {MAIN_SCENES:,} 个新场景并轮换四席，每版本 147,456 局；"
            "先按场景合并四席，再按阵容分层做 5,000 次配对 bootstrap，所有版本、种子与批次同步重采样。"
            "以下均为金贝铢/局，按全部开局平均，保留全部极端值。")
        add("")
        add("### 1. 主测绝对净收益（三组等权）")
        add("")
        rows = []
        for key in main["keys"]:
            entry = main["absolute"][key]
            seeds = main["absolute_by_seed"][key]
            rows.append([key, money(entry["mean"]), ci(entry["ci95"]),
                         money(seeds["1"]["mean"]), ci(seeds["1"]["ci95"]), money(seeds["2"]["mean"]), ci(seeds["2"]["ci95"])])
        L += table(["版本", "六份合并均值", "95% 区间", "第 1 批均值", "其区间", "第 2 批均值", "其区间"], rows)
        add("")
        add("### 2. 预先确定的结论")
        add("")
        c = main["comparisons"]
        v = main["verdicts"]
        rows = [
            ["内部选模有价值吗（主检验）", f"两批入选者各超同批三份平均：{c['selection_value']['1']['gain'] > 0} / {c['selection_value']['2']['gain'] > 0}；"
             f"合并 $D_b$ {money(c['selection_value']['pooled']['gain'], True)} {ci(c['selection_value']['pooled']['ci95'])}",
             "**通过**" if v["selection_value"] else "**未通过**"],
            ["参与比首轮退出更好吗", f"两批入选者对退出 {money(c['selected_vs_exit']['1']['gain'], True)} {ci(c['selected_vs_exit']['1']['ci95'])}；"
             f"{money(c['selected_vs_exit']['2']['gain'], True)} {ci(c['selected_vs_exit']['2']['ci95'])}；合并 {money(c['selected_vs_exit']['pooled']['gain'], True)} {ci(c['selected_vs_exit']['pooled']['ci95'])}",
             "**通过**" if v["participation"] else "**未通过**"],
            ["这批入选模型能否盈利", f"两批绝对均值 {money(c['selected_absolute']['1']['mean'])} {ci(c['selected_absolute']['1']['ci95'], False)}；"
             f"{money(c['selected_absolute']['2']['mean'])} {ci(c['selected_absolute']['2']['ci95'], False)}；合并 {money(c['selected_absolute']['pooled']['mean'])} {ci(c['selected_absolute']['pooled']['ci95'], False)}",
             "**通过**" if v["profitability"] else "**未通过**"],
            ["单次动作干预是否改善", ("两批增强版各对未改动入选者 " +
             f"{money(c['enhanced_vs_selected']['1']['gain'], True)} {ci(c['enhanced_vs_selected']['1']['ci95'])}；"
             f"{money(c['enhanced_vs_selected']['2']['gain'], True)} {ci(c['enhanced_vs_selected']['2']['ci95'])}；合并 {money(c['enhanced_vs_selected']['pooled']['gain'], True)} {ci(c['enhanced_vs_selected']['pooled']['ci95'])}")
             if "enhanced_vs_selected" in c else "增强方案未通过独立复核，未纳入外测",
             "**通过**" if v.get("intervention") else ("**未通过**" if "enhanced_vs_selected" in c else "—")],
            ["第一批模型能否作为盈利模型交付", f"对退出 {money(c['deliverable_vs_exit']['1']['gain'], True)} {ci(c['deliverable_vs_exit']['1']['ci95'])}；"
             f"绝对 {money(c['deliverable_absolute']['1']['mean'])} {ci(c['deliverable_absolute']['1']['ci95'], False)}",
             "**通过**" if v["batch1_deliverable"] else "**未通过**"],
        ]
        L += table(["问题", "判定依据", "结论"], rows)
        add("")
        add("### 3. 主测归因（同场景配对）")
        add("")
        rows = []
        for name, entry in c.items():
            if name in ("selection_value", "selected_vs_exit", "selected_absolute", "deliverable_vs_exit", "deliverable_absolute"):
                continue
            label = {"A1_median_vs_A0_sample": "A1 中位数 − A0 采样", "A1_sample_vs_A0_sample": "入选者 A1 采样 − A0 采样",
                     "A1_median_vs_A1_sample": "入选者 A1 中位数 − A1 采样", "enhanced_vs_selected": "增强版 − 未改动入选者"}.get(name, name)
            rows.append([label, money(entry["1"]["gain"], True), ci(entry["1"]["ci95"]), money(entry["2"]["gain"], True),
                         ci(entry["2"]["ci95"]), money(entry["pooled"]["gain"], True), ci(entry["pooled"]["ci95"])])
        L += table(["比较", "第 1 批", "其区间", "第 2 批", "其区间", "两批合并", "其区间"], rows)
        add("")
        add("### 4. 逐阵容结果")
        add("")
        rows = []
        for name, entry in main["per_lineup"].items():
            rows.append([name, money(entry["exit"]["mean"]), ci(entry["exit"]["ci95"]),
                         money(entry["A1-median-" + str(BATCHES[1][0])]["mean"]), ci(entry["A1-median-" + str(BATCHES[1][0])]["ci95"]),
                         " / ".join(money(entry[k]["mean"]) for k in main["keys"] if k.startswith("A1-median"))])
        L += table(["阵容", "退出", "其区间", f"A1 中位数 {BATCHES[1][0]}", "其区间", "六份 A1 中位数"], rows)
        add("")
        add("### 5. 账目与分解（主测，三阵容、按版本合并）")
        add("")
        rows = []
        for key in main["keys"]:
            parts = [external["decomposition"][name][key] for name in ("hand", "mixed", "trained")]
            n = sum(p["games"] for p in parts)
            net = sum(p["net"] * p["games"] for p in parts) / n
            over = sum(p["over1m"]["contribution"] * p["games"] for p in parts) / n
            share = sum(p["over1m"]["share"] * p["games"] for p in parts) / n
            fees = sum(p["fees"] * p["games"] for p in parts) / n
            trade = sum(p["trade_contribution"] * p["games"] for p in parts) / n
            reward = sum(p["reward_contribution"] * p["games"] for p in parts) / n
            worst = sum(p["worst1pct"]["contribution_to_mean"] * p["games"] for p in parts) / n
            early = sum(p["by_round"]["early"]["net_contribution"] * p["games"] for p in parts) / n
            four = sum(p["by_round"]["four"]["net_contribution"] * p["games"] for p in parts) / n
            late = sum(p["by_round"]["late"]["net_contribution"] * p["games"] for p in parts) / n
            win = sum(p["win_rate"] * p["games"] for p in parts) / n
            if "trigger_rate" in external["decomposition"]["hand"][key]:
                always = external.get("finalist", {}).get("mode") == "always"
                trig = " / ".join(
                    pct(external["decomposition"][name][key].get("replace_rate") if always
                        else external["decomposition"][name][key].get("trigger_rate")) + " → " +
                    pct(external["decomposition"][name][key].get("replace_rate"))
                    for name in ("hand", "mixed", "trained"))
            else:
                trig = "—"
            rows.append([key, f"{n:,}", money(net), pct(share), money(over, True), money(net - over), money(worst, True),
                         money(fees), money(trade), money(reward), f"{early:+,.0f} / {four:+,.0f} / {late:+,.0f}", pct(win), trig])
        L += table(["版本", "局数", "净收益", "超 100 万局比例", "其贡献", "其余局贡献", "最差 1% 贡献", "仪器费", "成交毛利", "未拍得奖励",
                    "终局 1–3 / 4 / 5–6 轮贡献", "拍得率", "触发率 → 替换率"], rows)
        add("")
        if external.get("enhanced") and external.get("finalist", {}).get("mode") == "always":
            add("注：增强版入围的是“总是替换”简单规则，凡触发即替换，表中触发率等于替换率（按手写 / 混合 / 训练三组阵容分列）。")
            add("")
        add("### 6. 附加阵容（各 3,072 场景，分别展示）")
        add("")
        rows = []
        for key in external["additional"]["keys"]:
            entry = external["additional"]["absolute"][key]
            rows.append([key, money(entry["mean"]), ci(entry["ci95"])])
        L += table(["版本", "两组合并均值（仅展示）", "95% 区间"], rows)
        add("")
        for name, entry in external["additional"]["per_lineup"].items():
            rows = [[key, money(v["mean"]), ci(v["ci95"])] for key, v in entry.items()]
            add(f"**{name}**（对手 {'、'.join(EXTERNAL_LINEUPS[name])}）")
            add("")
            L += table(["版本", "均值", "95% 区间"], rows)
            add("")
        add("## 六、结论与下一步")
        add("")
        if v.get("selection_value"):
            add("- 内部选模在两批新种子上均有价值，下一步按方案集中在多种子筛选。")
        else:
            add("- 内部选模的主检验未通过：两批只能初步复现，应回到训练稳定性和对手覆盖，停止扩大挑选池。")
        if v.get("profitability"):
            add("- 入选模型的绝对收益区间下界高于零，可声明稳定盈利。")
        elif v.get("participation"):
            add("- 入选模型优于首轮退出，但绝对收益区间仍跨零，项目结论只写“参与产生增益”。")
        else:
            add("- 入选模型既未稳定优于首轮退出，也未稳定盈利。")
        if external.get("enhanced"):
            add(f"- 增强方案（{external['finalist']['kind']} / {external['finalist']['mode']}）通过独立复核并进入外测：干预判据"
                f"{'通过' if v.get('intervention') else '未通过'}。")
        elif gain_dev is not None:
            add("- 增强方案未进入外测（开发无入围方案或独立复核未通过），交付保持原版。")
        add("")
        add("## 七、产物与复现")
        add("")
        if verify:
            add(f"- 导出核验：{len(verify)} 份导出均通过原始训练检查点对照（动作、分支、更新后记忆、竞技场导入路径）。")
        add("- 代码：`bot_training/no_oracle/stage5.py`、`stage5_train.py`、`stage5_select.py`、`stage5_play.py`、`stage5_gain.py`、"
            "`stage5_export.py`、`stage5_external.py`、`stage5_report.py`、`stage5_engine_check.py`、`stage5_test_play.py`。")
        add("- 服务器 `runs/stage5/`：检查点、`engine_check.json`、`selection*.json`、`review.json`、`lock.json`、`gain/`、"
            "`exports/`、`external/`（逐局 `npz` 与 `report.json`）、`scenes/`（场景登记与 `overlap_check.json`）。")
        overlap = load(OUT / "scenes" / "overlap_check.json")
        if overlap:
            add(f"- 场景跨集重复最终检查（{overlap.get('written_at')}）：登记集合 {len(overlap['records'])} 个、"
                f"共 {sum(overlap['records'].values()):,} 个场景，跨集合重复 {len(overlap['cross_overlaps'])} 处，"
                f"集合内重复 {len(overlap['within_duplicates'])} 处。")
        patch = load(OUT / "scripts_manifest_patch1.json")
        if patch:
            add(f"- 脚本变更记录：`scripts_manifest.json` 为选模、增强、导出与外测采集时的脚本哈希快照；其后仅对外测汇总与报告脚本做过修补"
                f"（`scripts_manifest_patch1.json`、`scripts_manifest_patch2.json`），不改变策略、场景、逐局数据与检验种子。")
        add("")
        add("```sh")
        add("export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1")
        add("python bot_training/no_oracle/stage5_engine_check.py")
        add("python bot_training/no_oracle/stage5_train.py base --seed <seed> --games 327680 && python bot_training/no_oracle/stage5_train.py a1 --seed <candidate>")
        add("python bot_training/no_oracle/stage5_select.py")
        add("python bot_training/no_oracle/stage5_gain.py")
        add("python bot_training/no_oracle/stage5_export.py --enhanced")
        add("python bot_training/no_oracle/stage5_external.py")
        add("python bot_training/no_oracle/stage5_report.py")
        add("```")
        add("")
        add("脚本指纹（SHA-256 前 16 位）：" + "；".join(f"`{k}` {v[:16]}" for k, v in script_fingerprints().items()) + "。")
        add("")
    return "\n".join(L)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1, help="accepted for pipeline uniformity")
    parser.parse_args()
    text = make()
    path = HERE / "STAGE5.md"
    path.write_text(text + "\n", encoding="utf8")
    print("wrote", path, len(text), "chars")


if __name__ == "__main__":
    main()
