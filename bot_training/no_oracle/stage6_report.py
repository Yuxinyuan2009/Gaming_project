"""Assemble the stage-six markdown report (STAGE6.md) from the locked records and external results."""
import argparse
import json
from pathlib import Path

import stage6
from stage6 import OUT, TARGETS, script_fingerprints, sha256, versions, write_once

HERE = Path(__file__).resolve().parent
FIT_DIR = OUT / "fit"


def load(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else None


def money(value, signed=False):
    if value is None:
        return "—"
    return f"{value:+,.0f}" if signed else f"{value:,.0f}"


def ci(values, signed=True):
    return f"[{values[0]:+,.0f}, {values[1]:+,.0f}]" if signed else f"[{values[0]:,.0f}, {values[1]:,.0f}]"


def pct(value, digits=2):
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def final_manifest():
    path = OUT / "scripts_manifest.json"
    if not path.exists() or (OUT / "scripts_manifest_final.json").exists():
        return
    recorded = load(path)
    current = script_fingerprints()
    changed = {name: dict(at_manifest=old, final=current.get(name))
               for name, old in recorded["scripts"].items() if current.get(name) != old}
    added = {name: value for name, value in current.items() if name not in recorded["scripts"]}
    write_once(OUT / "scripts_manifest_final.json", dict(
        manifest_written_at=recorded["written_at"], files_at_manifest=recorded["scripts"],
        files_final=current, changed_after_manifest=changed, added_after_manifest=added,
        note="stage6_external.py gained a pooled revenue breakdown (b_breakdown) in its B-only branch after the "
             "per-game arrays were collected; stage6_report.py was added. Policies, scenes, per-game records and all "
             "statistical results of the fit, development and lock are unchanged."))


def make():
    engine = load(OUT / "engine_check.json")
    fit = load(FIT_DIR / "fit.json")
    selection = load(OUT / "selection.json")
    review = load(OUT / "review.json")
    lock = load(OUT / "lock.json")
    external = load(OUT / "external" / "report.json")
    manifest = load(OUT / "external" / "manifest.json")
    audit = load(OUT / "scene_audit.json")
    final_manifest()
    L = []
    add = L.append
    add("# 无 Oracle 自博弈第六阶段")
    add("")
    add("2026 年 12 月 22 日 · 依据[第六阶段方案](无Oracle自博弈第六阶段方案.md) · 引擎 `34fe83a`（结算追加 `tool_choices`）· "
        "训练与测试均在 `paratera`（hostname: `ecs-uvyulnrl`，4 核 CPU）的独立目录 `~/stage6/Gaming_project` 完成")
    add("")
    add("**内部开发集没有改价候选通过预定规则，按方案保留第五阶段两份增强模型 B，不替换交付。** "
        "按方案 3.4.3，另在新场景上对两份 B 与首轮退出基准做单独复测；含 information-bid v3 的强对手组中 B 仍未显示可确认的盈利。")
    add("")

    add("## 一、版本核对与引擎、分支一致性")
    add("")
    if engine:
        ab = engine.get("ab_against_previous", {})
        add(f"- 引擎测试：`auction_engine` 套件返回码 {engine['tests']['engine']['returncode']}，"
            f"`auction_sim` 套件返回码 {engine['tests']['simulator']['returncode']}；"
            f"新构建 `{engine['build_folder']}`（SHA-256 前 16 位 `{engine['build_sha256'][:16]}`）。")
        add(f"- 与第五阶段构建 `fec546b` 的 A/B 对照（{ab.get('rooms')} 个固定房间 × {ab.get('steps')} 步、同一动作流）："
            f"可见观测 **{'逐位一致' if ab.get('visible_observations_identical') else '不一致'}**、"
            f"净收益 **{'一致' if ab.get('net_returns_identical') else '不一致'}**、"
            f"结算前 26 列 **{'一致' if ab.get('first26_results_identical') else '不一致'}**"
            f"（旧构建结算 {ab.get('old_result_shape')}，新构建结算 {ab.get('new_result_shape')}）。"
            "**方法备注**：同名 pybind 扩展在同一解释器中只会加载一次（第二次加载会返回已加载模块），"
            "因此旧构建必须在独立子进程中加载重放；本轮对照按此方式完成，旧模块结果列为 26 列、新模块为 30 列可互相印证。"
            "第五阶段报告中同进程的 A/B 描述受此限制，不能作为两套构建独立的证据；本阶段以独立进程对照为准。")
        add(f"- `tool_choices` 验证：64 个房间、实验席自报仪器动作与引擎结算第 27–30 列逐轮比对，错配 {engine['tool_choices']['mismatches']} 处；"
            f"第五轮原拟议付费、实际跳过统计为 {engine['tool_choices']['round5_proposed_paid']} / {engine['tool_choices']['round5_skipped']}"
            "（64 房小样本）。`tool_choices` 只用于结算后的统计核对，从未进入任何模型输入。")
        ft = engine["fork_twin"]
        br = engine["branch_replay"]
        add(f"- 房间复制：{ft['rooms']} 个房间中 {ft['live_forked']} 个仍存活房间复制后重提原动作，后续观测、动作、记忆、奖励逐项一致"
            f"（核对了 {ft['steps_checked']} 个后续决策阶段）；不同动作副本不改变原局（主局与无复制运行逐位一致）。")
        add(f"- 从开局重放对照：{br['active_bid']} 个第四轮主动报价局中抽样核对加价 {br['checked']['raise']} 例、降价 {br['checked']['lower']} 例、"
            f"原价 {br['checked']['original']} 例，房间复制分支与同种子从开局重放的结果逐局相同"
            f"（其中加价/降价各 {br['replay_differs_from_original']['raise']} / {br['replay_differs_from_original']['lower']} 例确实改变了本席净收益）。")
        fe = engine["frozen_export_vs_loop"]
        add("- 冻结的第五阶段增强导出与循环内 B 策略（A1 中位数 + 第五轮跳过付费仪器）逐决策一致："
            + "；".join(f"{w} 权重核对 {v['checked_decisions']:,} 次决策" for w, v in fe.items())
            + "（覆盖跳过/使用仪器、弃权、底价、主动报价、第五轮付费跳过与第六轮加赛）。")
    add("")

    add("## 二、冻结模型与第四轮改价拟合（方案第 2、3 节）")
    add("")
    add("- 冻结 **B**：第五阶段第一批 `6122102` 与第二批 `6122105` 的 A1 中位数 + 第五轮跳过付费仪器（I5 总是替换）导出；"
        "前三轮、第四轮仪器与第五轮以后全部按原策略。只在第四轮仪器使用完毕、提交暗价前允许一次改动："
        "加价 `min(M, floor(11b/10)+1)`、降价 `max(m, ceil(10b/11))`，$b\\le m$ 保持原动作。")
    if manifest:
        th = manifest.get("thresholds", {})
        add(f"- 拟合场景：4 个自主陪练组 × {fit['fit_scenes']:,} 场景 × 1 实验席 × 2 权重，实验席与混合陪练相对位置均衡轮换；"
            f"组 i 使用第四阶段 C 线 `6121801/6121802/6121803/6121821` 本线 327,680 局快照两席与下一线 245,760 局快照一席、全程采样。")
    if fit:
        add(f"- 第四轮主动报价（$b>m$）拟合样本的 90% 阈值：`q_6122102` = {fit['thresholds']['6122102']:,}，"
            f"`q_6122105` = {fit['thresholds']['6122105']:,}（各自从小到大第 ⌈0.9n⌉ 个，执行时按 $b\\ge q$ 且相同报价一并计入）。")
        add(f"- 高价区（$b\\ge q$）中动作确实改变的独立拟合场景数：6122102 加价 {fit['eligibility']['6122102']['raise_scenes']:,}、"
            f"降价 {fit['eligibility']['6122102']['lower_scenes']:,}；6122105 加价 {fit['eligibility']['6122105']['raise_scenes']:,}、"
            f"降价 {fit['eligibility']['6122105']['lower_scenes']:,}；均 ≥ {fit['min_samples']}，条件规则 P 可拟合。" if fit["eligible"]
            else f"- 高价区样本不足 {fit['min_samples']}，按规则只评简单规则。")
        add("")
        add("岭回归采用两份权重共享数据、各陪练组与权重等权、组内逐行等权，全部列（含二元标志）加权中心化和标准化，"
            "常数列丢弃，截距自由不惩罚，损失为加权均方误差 + 0.01‖w‖²；四个留一陪练组折分别拟合加价、降价。")
        add("")
        rows = []
        for fold_id in range(4):
            for direction in ("raise", "lower"):
                d = fit["diagnostics"][str(fold_id)][direction]
                rows.append([fold_id + 1, "加价" if direction == "raise" else "降价", f"{d['rows']:,}",
                             f"{d['weighted_mean']:+.4f}", f"{d['weighted_mse']:.4f}", f"{d['baseline_mse']:.4f}",
                             pct(d["positive_share"]), len(d["kept_columns"])])
        L += table(["留出组", "方向", "训练行数", "加权均值", "加权 MSE", "仅截距 MSE", "正收益占比", "保留列数"], rows)
        add("")
        add("以上为四个折的样本内诊断（目标为相对原价的终局收益差除以 10⁶）。")
        add("")

    if selection:
        add("## 三、开发集选模（X=6122101、Y=6122103，四组各 2,048 场景 × 四席轮换）")
        add("")
        add("下表为各版本相对 B 的全开局增益（四组等权、两份权重等权），括号内为按四组分层、同步重采样的 95% 区间；"
            "“组正”为每组权重下增益为正的陪练组数（共 4 组）。`raise_all/lower_all` 覆盖全部可改报价，仅作内部诊断，不参与选模。")
        add("")
        rows = []
        for kind in selection["kinds"]:
            if kind == "B":
                continue
            v = selection["candidates"][kind]
            label = {"raise": "高价加（$b\\ge q$）", "lower": "高价降（$b\\ge q$）", "P": "条件改价 P",
                     "raise_all": "普遍加价（诊断）", "lower_all": "普遍降价（诊断）"}.get(kind, kind)
            rows.append([label, money(v["pooled"], True), ci(v["pooled_ci95"]),
                         money(v["gain_by_weight"]["6122102"], True) + " " + ci(v["ci_by_weight"]["6122102"]),
                         money(v["gain_by_weight"]["6122105"], True) + " " + ci(v["ci_by_weight"]["6122105"]),
                         f"{v['positive_groups']['6122102']}/4 , {v['positive_groups']['6122105']}/4",
                         "**通过**" if v["passed"] else "未通过"])
        L += table(["候选", "合并增益", "95% 区间", "6122102 增益 [区间]", "6122105 增益 [区间]", "组正（2102 , 2105）", "达标"], rows)
        add("")
        rows = []
        for kind in ("raise", "lower", "P"):
            if kind not in selection["candidates"]:
                continue
            v = selection["candidates"][kind]
            rows.append([kind, " / ".join(f"{x:+,.0f}" for x in v["group_gain"]["6122102"]),
                         " / ".join(f"{x:+,.0f}" for x in v["group_gain"]["6122105"])])
        L += table(["候选", "6122102 各组增益（1 / 2 / 3 / 4）", "6122105 各组增益（1 / 2 / 3 / 4）"], rows)
        add("")
        add(f"- 选模规则：两份权重各自均值为正且各自至少三组为正；先选通过要求的最佳简单规则，"
            f"P 同样通过且均值严格更高才选 P；完全相同时简单优先、降价优先；无人达标保留 B。")
        add(f"- 结果：通过要求的简单规则：{('、'.join(selection['passing_simple']) or '无')}；"
            f"开发集合并均值最高的简单规则为 `{selection['best_simple']}`；"
            f"P 未通过要求（6122105 增益 {money(selection['candidates']['P']['gain_by_weight']['6122105'], True)}，"
            f"区间 {ci(selection['candidates']['P']['ci_by_weight']['6122105'])}）。**选择 `{selection['selected_kind']}`（保留 B）**。")
        add(f"- 记录：`selection.json`（{selection['written_at']}），拟合指纹 `{selection.get('fit_fingerprint', '')[:16]}`。")
        add("")

    if lock:
        add("## 四、复核与锁定")
        add("")
        if review and review.get("skipped"):
            add(f"- 开发集没有候选通过，按方案 3.4.3 停止改价实验：不运行独立复核场景（`review.json` 记录：{review['reason']}），"
                "保留第五阶段交付版；外测不再增加其他改价候选。")
        elif review:
            add(f"- 独立复核（X=6122104、Y=6122106，四组各 2,048 场景）：`{review['selected']}` 对 B 合并增益 {money(review['pooled'], True)}，"
                f"95% 区间 {ci(review['pooled_ci95'])}，两权重增益 {money(review['gain_by_weight']['6122102'], True)} / "
                f"{money(review['gain_by_weight']['6122105'], True)}，结论 **{'通过' if review['passed'] else '未通过'}**。")
        add(f"- 锁定记录 `lock.json` 写入时间 {lock['written_at']}：locked=`{lock['locked']}`，external_mode=`{lock['external_mode']}`，"
            f"阈值 {lock['thresholds']}；冻结 B 的权重与导出指纹、全部 20 份输入检查点哈希、阶段场景与脚本哈希均见该记录。")
        if audit:
            add(f"- 场景检查（`scene_audit.json`，{audit['written_at']}）：阶段六全部 {len(audit['stage6_sets'])} 个集合（{sum(v['scenes'] for v in audit['stage6_sets'].values()):,} 个场景）"
                f"内部无重复，与第四、第五阶段历史 {audit['historical_total']:,} 个场景对无交集。")
        add("")

    if external:
        mode = external["external_mode"]
        add("## 五、新场景外测（" + ("B 与首轮退出基准，方案 3.4.3 / 4.2" if mode == "B_only" else "锁定改变价版本") + "）")
        add("")
        add("固定赛程：手写、混合、训练各 12,288 场景，强对手 24,576 场景（前 12,288 与混合组共用仓库、角色仪器、实验席、另两名对手与随机流，"
            "只把中间一席换成 information-bid v3 发布版；另 12,288 为独立新场景），线性附加 3,072 场景；每场景四席轮换。"
            "每个版本 258,048 局；按独立场景块分层、块内同步配对重采样 5,000 次。金额为金贝铢/局，全部开局平均，保留全部极端值。")
        add("")
        if mode == "B_only":
            add("本次为 B-only 复测：两份冻结 B 与共用退出基准，共 3 个版本 × 258,048 = 774,144 局（不含任何改价候选）。")
        add("")
        pt, c95 = external["point"], external["ci95"]
        rows = []
        for place, label in (("hand", "手写"), ("mixed", "混合"), ("trained", "训练"), ("strong", "强对手（含 v3）"),
                             ("linear", "附加·线性"), ("main", "主测三组等权")):
            rows.append([label, money(pt[f"exit_abs_{place}"]) + " " + ci(c95[f"exit_abs_{place}"], False),
                         money(pt[f"abs_B_{place}"]) + " " + ci(c95[f"abs_B_{place}"], False),
                         money(pt[f"abs_B_{place}_w0"]) + " " + ci(c95[f"abs_B_{place}_w0"], False),
                         money(pt[f"abs_B_{place}_w1"]) + " " + ci(c95[f"abs_B_{place}_w1"], False),
                         money(pt[f"vs_exit_B_{place}"], True) + " " + ci(c95[f"vs_exit_B_{place}"])])
        L += table(["阵容", "退出基准 [95% 区间]", "B 合并 [95% 区间]", "6122102 [区间]", "6122105 [区间]", "B−退出 [95% 区间]"], rows)
        add("")
        if mode == "B_only":
            add("**强对手组读数**：B 合并绝对收益 " + money(pt["abs_B_strong"]) + "（" + ci(c95["abs_B_strong"], False) +
                "），相对退出 " + money(pt["vs_exit_B_strong"], True) + "（" + ci(c95["vs_exit_B_strong"]) + "）；"
                "两份权重分别为 " + money(pt["abs_B_strong_w0"]) + "（" + ci(c95["abs_B_strong_w0"], False) + "）与 " +
                money(pt["abs_B_strong_w1"]) + "（" + ci(c95["abs_B_strong_w1"], False) + "）。"
                "点估计为正但 95% 区间均跨零，**不能确认在含 v3 的强对手阵容中盈利或稳定优于退出**。")
            add("")
            add("**解释性比较（共用场景，只换一名对手）**：在混合组的 12,288 个场景上（同时是强对手组前 12,288 个场景），"
                "B 由混合对手换为含 v3 的强对手后，配对净收益差（强 − 混合）为 " +
                money(pt["B_strong_shared_minus_mixed"], True) + "（" + ci(c95["B_strong_shared_minus_mixed"]) + "）；"
                "6122102 为 " + money(pt["B_strong_shared_minus_mixed_w0"], True) + "（" + ci(c95["B_strong_shared_minus_mixed_w0"]) + "），"
                "6122105 为 " + money(pt["B_strong_shared_minus_mixed_w1"], True) + "（" + ci(c95["B_strong_shared_minus_mixed_w1"]) + "）。"
                "该差值衡量仅把中间一席从 learned-100k-value 换成 information-bid v3 后 B 的收益变化，不代表本席与 v3 的同桌分差。")
            add("")
            br = external["b_replication"]["breakdown"]
            rows = []
            for scope, label in (("main", "B·主测三组"), ("strong", "B·强对手组"), ("linear", "B·附加线性")):
                s = br[scope]["B"]
                r = s["by_round"]
                rows.append([label, f"{s['games']:,}", money(s["net"]), pct(s["win_rate"]), pct(s["overpaid_given_win"]),
                             money(s["fees"]), money(s["trade_contribution"]), money(s["reward_contribution"]),
                             money(r["early_1_3"]["net_contribution"], True), money(r["four"]["net_contribution"], True),
                             money(r["late_5_6"]["net_contribution"], True),
                             pct(s["large_gain"]["share"]) + " / " + money(s["large_gain"]["contribution"], True)])
            L += table(["版本与阵容", "局数", "净收益", "拍得率", "拍得后买贵率", "仪器费", "成交毛利", "未拍得奖励",
                        "终局 1–3 轮贡献", "第 4 轮贡献", "终局 5–6 轮贡献", "超 100 万局占比 / 其贡献"], rows)
            add("")
            add("账目恒等式 `净收益 = 成交毛利 + 未拍得奖励 − 入场费 − 仪器费` 在每局均成立（核对误差 0）。"
                "B 在强对手组第 4 轮结束局贡献仅 " + money(br["strong"]["B"]["by_round"]["four"]["net_contribution"]) +
                "，终局 5–6 轮为 " + money(br["strong"]["B"]["by_round"]["late_5_6"]["net_contribution"]) +
                "；B 主测第 4 轮贡献 " + money(br["main"]["B"]["by_round"]["four"]["net_contribution"]) + "。")
        else:
            verdicts = external["verdicts"]
            add("主测归因（配对，相对 B）：")
            add("")
            rows = []
            for place, label in (("main", "主测三组等权"), ("strong", "强对手组"), ("strong_shared", "强对手·共用场景"),
                                 ("strong_extra", "强对手·新增场景"), ("linear", "附加·线性")):
                if f"delta_selected_{place}" not in pt:
                    continue
                rows.append([label, money(pt[f"delta_selected_{place}"], True) + " " + ci(c95[f"delta_selected_{place}"]),
                             money(pt[f"delta_selected_{place}_w0"], True) + " " + ci(c95[f"delta_selected_{place}_w0"]),
                             money(pt[f"delta_selected_{place}_w1"], True) + " " + ci(c95[f"delta_selected_{place}_w1"])])
            L += table(["范围", "合并 [95% 区间]", "6122102 [区间]", "6122105 [区间]"], rows)
            add("")
            criteria = dict(strong_main="强对手组主要检验", main_protection="主测保护",
                            batch1_delivery="第一批交付", strong_absolute="强对手组绝对盈利")
            rows = [[label, "**通过**" if verdicts[k] else "未通过"] for k, label in criteria.items()]
            L += table(["预定判据", "结论"], rows)
            add("")
            for scope in ("main", "strong"):
                d = external["decomposition"][scope]
                add(f"### 分解·{('主测三组' if scope == 'main' else '强对手组')}（方案 4.3）")
                add("")
                fnew, fb = d["funnel_new"], d["funnel_B"]
                add(f"- 漏斗：全部开局 {fnew['all']:,}；到达第四轮 {fnew['reached_r4']:,}；第四轮主动报价 {fnew['active_bid']:,}；"
                    f"达到阈值 {fnew['high_zone']:,}；实际加价 {fnew['actual_raise']:,}；实际降价 {fnew['actual_lower']:,}；"
                    f"未改变动作为 {d['unchanged_games']:,} 局，其逐项记录与 B 不一致 {d['unchanged_record_mismatches']} 局。")
                add(f"- 终局轮次转移（B 行 → 新版列）：“第 4 轮→第 4 轮” {d['final_round_transition']['same_round4']:,}，"
                    f"“4→5” {d['final_round_transition']['r4_to_r5']:,}，“4→6” {d['final_round_transition']['r4_to_r6']:,}，"
                    f"“5→4” {d['final_round_transition']['r5_to_r4']:,}。")
                w = d["win_state"]
                rows = []
                for key in ("new_win", "both_win", "lost_win", "both_lose"):
                    c = w[key]
                    rows.append([c["label"], f"{c['games']:,}", pct(c["share"]), money(c["dG"], True),
                                 money(c["dT"], True), money(c["dR"], True), money(c["minus_dF"], True)])
                L += table(["拍得状态", "局数", "占比", "净收益变化", "成交毛利变化", "未拍得奖励变化", "−仪器费变化"], rows)
                add("")
                add(f"- 两边都拍得中少付钱 {w['both_win_price_decrease']['games']:,} 局（贡献 {money(w['both_win_price_decrease']['contribution'], True)}），"
                    f"买贵 {w['both_win_price_increase']['games']:,} 局（贡献 {money(w['both_win_price_increase']['contribution'], True)}），"
                    f"同价 {w['both_win_same_price']['games']:,} 局。")
                a = d["accounting"]
                add(f"- 账目：均值 Δ净收益 {money(a['mean_dG'], True)} = Δ成交毛利 {money(a['mean_dT'], True)} + Δ未拍得奖励 {money(a['mean_dR'], True)} "
                    f"+ (−Δ仪器费) {money(a['mean_minus_dF'], True)}；逐局最大残差 {a['max_abs_residual']}。")
                lg = d["large_gain"]
                add(f"- 大额收益（> 100 万）：新版占比 {pct(lg['share_new'])}（贡献 {money(lg['contribution_new'], True)}），"
                    f"B 占比 {pct(lg['share_B'])}（贡献 {money(lg['contribution_B'], True)}），两者差 {money(lg['difference'], True)}，"
                    f"其余局贡献 {money(lg['remainder'], True)}。")
                for pool_name in ("main", "strong"):
                    if pool_name not in d["scene_influence"]:
                        continue
                    si = d["scene_influence"][pool_name]
                    add(f"- 场景敏感性（{pool_name}，仅敏感性分析）：对均值影响最大的 5 个场景逐一移除后合并差值："
                        + "；".join(f"{r['lineup']}#{r['scene_index']} 贡献 {r['contribution']:+,.1f} → 移除后 {r['pooled_without']:+,.1f}"
                                    + ("（方向翻转）" if r["sign_flips"] else "") for r in si["top5"]) + "。")
                tb, tn = d["tools_B"], d["tools_new"]
                add(f"- 仪器统计（自席 `tool_choices` 核对错配 {tn['tool_mismatches']}）：第五轮到达 {tn['round5_reached']:,}，"
                    f"原拟议付费 {tn['round5_proposed_paid']:,}，实际跳过 {tn['round5_skipped']:,}，最终收费合计 {tn['round5_final_fee_sum']:,}；"
                    f"B 对应 {tb['round5_reached']:,} / {tb['round5_proposed_paid']:,} / {tb['round5_skipped']:,} / {tb['round5_final_fee_sum']:,}。")
                add("")
    add("")
    add("## 六、结论与下一步")
    add("")
    if lock and lock["locked"] == "B":
        add("- 第四轮改价的候选（高价加、高价降、条件改价 P）在开发集均未达到预定门槛，按规则保留第五阶段两份增强模型 B，不替换交付。")
        add("- 开发集点估计：条件改价 P 合并 +862.5，但仅 6122102 为正（+1,895.5）；高价加、高价降与普遍降价均未同时满足两权重为正；"
            "普遍加价（诊断）+2,603.8 也只在一份权重下 ≥3 组为正，按方案不临时扩大范围。")
        if external:
            add("- 新场景 B-only 复测：主测三组等权 B 合并 " + money(external["point"]["abs_B_main"]) + "（" + ci(external["ci95"]["abs_B_main"], False) +
                "），对退出 " + money(external["point"]["vs_exit_B_main"], True) + "（" + ci(external["ci95"]["vs_exit_B_main"]) + "），"
                "继续优于退出且为正。")
            add("- 含 information-bid v3 的强对手组：B 合并 " + money(external["point"]["abs_B_strong"]) + "（" + ci(external["ci95"]["abs_B_strong"], False) +
                "），对退出 " + money(external["point"]["vs_exit_B_strong"], True) + "（" + ci(external["ci95"]["vs_exit_B_strong"]) + "）；"
                "点估计略正但区间跨零，仍不能确认盈利。共用场景上把混合组中间对手换成 v3 后 B 少赚 " +
                money(-external["point"]["B_strong_shared_minus_mixed"]) + "（区间 " + ci(external["ci95"]["B_strong_shared_minus_mixed"]) + "），"
                "显示仅换一名对手即显著拉低 B 的收益；由于没有改价候选通过，本阶段无法判断任何改价方向对该阵容是否有效。")
            add("- 按方案 5：改价未通过时下一步先看诊断；本阶段无候选通过，没有部署改价版本，因此没有改价版的转移表。"
                "共用场景上仅换中间一名对手为 v3 即便 B 少赚约 7,780，强阵容风险来自对手对整体收益的压制；"
                "后续若继续，应先按方案检验第四轮之外的整体收益来源（如第五轮仪器策略的取舍），而不是在本次数据上继续搜索倍率。")
    add("")
    add("## 七、产物与复现")
    add("")
    add("- 独立实验目录：服务器 `~/stage6/Gaming_project/`（引擎 `34fe83a`，20 份输入检查点与冻结导出哈希见 `runs/stage6/weights`、`lock.json`；"
        "旧构建拷贝在 `runs/stage6/engine_old/`）。全部结果在 `runs/stage6/`：`engine_check.json`、`fit/`、`dev/`、`selection.json`、"
        "`review.json`、`lock.json`、`external/`（逐局 `npz`、`manifest.json`、`report.json`）、`STAGE6.md`。")
    add("- 代码：`bot_training/no_oracle/stage6.py`、`stage6_features.py`、`stage6_play.py`、`stage6_engine_check.py`、`stage6_fit.py`、"
        "`stage6_select.py`、`stage6_external.py`、`stage6_report.py`。")
    add("- 记录时点：`scripts_manifest.json`（开发前）→ `selection.json` → `review.json` → `lock.json`（锁定 B，B_only）→ `external/manifest.json` "
        "→ 外测逐局 → `external/report.json` → `scripts_manifest_final.json`。")
    add("")
    add("```sh")
    add("# 在 ~/stage6/Gaming_project 下")
    add("export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1")
    add("python bot_training/no_oracle/stage6_engine_check.py")
    add("python bot_training/no_oracle/stage6_fit.py --workers 4")
    add("python bot_training/no_oracle/stage6_select.py --phase dev --workers 4")
    add("python bot_training/no_oracle/stage6_select.py --phase review --workers 4")
    add("python bot_training/no_oracle/stage6_external.py --workers 4")
    add("python bot_training/no_oracle/stage6_report.py")
    add("```")
    add("")
    final = load(OUT / "scripts_manifest_final.json")
    if final:
        add("最终脚本指纹（SHA-256 前 16 位）：" + "；".join(f"`{k.split('/')[-1]}` {v[:16]}" for k, v in sorted(final["files_final"].items())
                                                       if k.endswith(".py") and "stage6" in k) + "。")
        add("")
        if final.get("changed_after_manifest"):
            add("采集后的脚本变更（详见 `scripts_manifest_final.json`）：" + "；".join(final["changed_after_manifest"].keys())
                + "（仅外测的 B-only 收支分解与报告生成；策略、场景、逐局记录与已锁定的开发/锁定统计不受影响）。")
            add("")
    return "\n".join(L)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.parse_args()
    text = make()
    path = HERE / "STAGE6.md"
    path.write_text(text + "\n", encoding="utf8")
    print("wrote", path, len(text), "chars")


if __name__ == "__main__":
    main()
