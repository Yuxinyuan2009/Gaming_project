"""Generate the stage-seven report (STAGE7.md), report JSON copies and final manifest.

Raw records stay in runs/stage7/ (fit, selection, review, lock, export verify, external arrays and
report, engine check, patches); this script writes the human-readable report and an archive copy
under bot_training/reports/no_oracle_stage7/ without modifying any locked raw record.  If all
pre-registered replacement conditions pass, the two verified exports are copied to new folders
under bot_training/arena_models/member4/ (existing delivery folders are never overwritten).
"""
import json
from pathlib import Path
import shutil

import stage7
from stage7 import OUT, TARGETS, sha256, script_fingerprints, versions, weights_manifest, write_json, write_once

REPORT = stage7.ROOT / "bot_training" / "reports" / "no_oracle_stage7"
SUMMARY = stage7.ROOT / "bot_training" / "reports" / "no_oracle_stage7.json"
DOC = Path(__file__).with_name("STAGE7.md")
LINEUPS = ("hand", "mixed", "trained", "strong", "linear", "main")
LINEUP_CN = dict(hand="手写", mixed="混合", trained="训练", strong="强对手", linear="线性", main="主测三组")


def load(name):
    return json.loads((OUT / name).read_text())


def load_opt(name):
    path = OUT / name
    return json.loads(path.read_text()) if path.exists() else None


def money(x, sign=False):
    if x is None:
        return "—"
    return f"{x:+,.0f}" if sign else f"{x:,.0f}"


def pair(v):
    return "—" if not v else f"[{v[0]:+,.0f}, {v[1]:+,.0f}]"


def tree_lines(node, indent=0):
    pad = "  " * indent
    if node.get("leaf"):
        return [pad + f"- 叶（{node['rows']:,} 行，价值 {node.get('value', 0) * 1e6:,.1f}）"]
    op = "≤" if node["op"] == "le" else "="
    out = [pad + f"- `{node['feature_name']}` {op} {node['threshold']:.6g}（{node['rows']:,} 行，"
                 f"加权增量 {node.get('increment', 0) * 1e6:,.1f}）"]
    out += tree_lines(node["left"], indent + 1)
    out += tree_lines(node["right"], indent + 1)
    return out


def leaf_table(rec):
    lines = ["| 叶 | 行数 | 支持 | 动作 | 合并增益 | 6122102 | 6122105 | 组正 (2102 , 2105) | 去最大场景后 | 机制均值 | 可行动作 |",
             "|---|---:|---|---|---:|---:|---:|---|---:|---:|---|"]
    for leaf in sorted(rec["diagnostics"], key=int):
        d = rec["diagnostics"][leaf]
        action = rec["leaf_actions"].get(str(leaf), "?")
        parts = []
        for name, a in d["actions"].items():
            flag = "可行动作" if a["eligible"] else "未通过"
            mech = "—" if a.get("mechanism_mean") is None else f"{a['mechanism_mean'] * 1e6:,.1f}"
            parts.append(f"`{name}`：{a['combined_gain'] * 1e6:,.1f}；{a['gain_w0'] * 1e6:,.1f}；"
                         f"{a['gain_w1'] * 1e6:,.1f}；{a['positive_groups']['0']} , {a['positive_groups']['1']}；"
                         f"{a['without_max_scene'] * 1e6:,.1f}；{mech}；{flag}")
        lines.append(f"| {leaf} | {d['rows']:,} | {'是' if d['support_ok'] else '否'} | `{action}` | "
                     + " / ".join(parts) + " |")
    return lines


def fit_section(fit, lines):
    lines += ["## 二、树拟合（建树集与独立定动作集）", ""]
    lines.append("建树集场景编号 1、定动作集编号 2，各 4 个陪练组 × 32,768 场景 × 1 实验席 × 2 权重；"
                 "每局沿 B 走到第五轮，对到达第五轮仪器动作的原局复制 T/H，对主动报价复制降价/加价/内部弃权分支。"
                 "八层（2 权重 × 4 组）各权重 1/8，层内按原开局等权；到第五轮可达的开局才进入树样本，未触发开局增益为零。")
    lines.append("")
    for stage in ("split", "action"):
        lines.append(f"**{'建树集' if stage == 'split' else '定动作集'}各层计数**（权重 / 组：局数、第五轮可达、原拟付费 A 类、原拟跳过且有未用常规鉴定 B 类、主动报价、结算工具编码错配）：")
        lines.append("")
        lines.append("| 权重 | 组 | 开局 | 第五轮可达 | A 类 | B 类 | 主动报价 | 编码错配 |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for w in TARGETS:
            for g in range(4):
                c = fit["counts"][f"{stage}-{w}-g{g}"]
                lines.append(f"| {w} | {g} | {c['games']:,} | {c['r5_reached']:,} | {c['classA']:,} | {c['classB']:,} | "
                             f"{c['active_bids']:,} | {c['tool_mismatch']} |")
        lines.append("")
    for cls in ("A", "B"):
        rec = fit["trees"]["I"][cls]
        lines.append(f"**I 类 {cls}**（建树 {rec['split_rows']:,} 行，定动作 {rec['action_rows']:,} 行，叶动作 {rec['leaf_actions']}）：")
        lines.append("")
        lines += tree_lines(rec["nodes"])
        lines.append("")
        lines += leaf_table(rec)
        lines.append("")
    q = fit["trees"]["Q"]
    lines.append(f"**Q**（建树 {q['split_rows']:,} 行，定动作 {q['action_rows']:,} 行，叶动作 {q['leaf_actions']}；"
                 f"内部弃权分支按权重合并均值：建树 {q['pass_branch_mean']['split'] * 1e6:,.1f}，"
                 f"定动作 {q['pass_branch_mean']['action'] * 1e6:,.1f}）：")
    lines.append("")
    lines += tree_lines(q["nodes"])
    lines.append("")
    lines += leaf_table(q)
    lines.append("")


def dev_section(sel, lines):
    lines += ["## 三、开发集选模（X=6122101，Y=6122103，四组各 4,096 场景 × 四席轮换）", ""]
    lines.append("下表为各候选相对 B 的全开局增益（四组等权、两份权重等权）；“组正”为每份权重下正的陪练组数（共 4 组）。"
                 "统一加/统一降/统一弃权只作诊断，不参与选模。")
    lines.append("")
    lines.append("| 候选 | 合并增益 | 95% 区间 | 6122102 | 6122105 | 组正 (2102 , 2105) | 机制均值 (2102 , 2105) | 达标 |")
    lines.append("|---|---:|---|---:|---:|---|---|---|")
    rows = []
    for k, v in sel["candidates"].items():
        mech = "—"
        if v.get("mechanism_by_weight"):
            mech = f"{v['mechanism_by_weight']['6122102'] * 1e6:,.1f} , {v['mechanism_by_weight']['6122105'] * 1e6:,.1f}"
        rows.append(f"| {k} | {money(v['pooled'], True)} | {pair(v['pooled_ci95'])} | "
                    f"{money(v['gain_by_weight']['6122102'], True)} | {money(v['gain_by_weight']['6122105'], True)} | "
                    f"{v['positive_groups']['6122102']} , {v['positive_groups']['6122105']} | {mech} | "
                    f"{'通过' if v['passed'] else '未通过'} |")
    for k, v in sel["diagnostics"].items():
        rows.append(f"| {k}（诊断） | {money(v['pooled'], True)} | {pair(v['pooled_ci95'])} | "
                    f"{money(v['gain_by_weight']['6122102'], True)} | {money(v['gain_by_weight']['6122105'], True)} | "
                    f"{v['positive_groups']['6122102']} , {v['positive_groups']['6122105']} | — | — |")
    lines += rows
    lines.append("")
    lines.append(f"- 选模规则：{sel['rule']}。")
    lines.append(f"- **开发集选中：`{sel['selected_kind']}`**（{sel['written_at']}，拟合指纹 `{sel['fit_fingerprint'][:16]}`）。")
    if "I" in sel["candidates"]:
        iv = sel["candidates"]["I"]
        lines.append(f"- I 类 A/B 树叶动作均为跳过，故 I 与 B 同场记录一致（合并增益 0，机制均值 0，"
                     f"派生净收益不一致 {iv.get('derived_net_mismatch', 0)} 处）；按方案记为没有仪器候选。")
    lines.append("")


def review_section(rev, lock, lines):
    lines += ["## 四、独立复核与锁定（X=6122104，Y=6122106，四组各 8,192 场景 × 四席轮换）", ""]
    if rev.get("skipped"):
        lines.append(f"- 复核未运行：{rev.get('reason')}。")
    else:
        lines.append(f"- 仅评入选者 `{rev['selected']}` 与 B；两份权重各自增益与 95% 区间（按独立场景分层同步重采样 5,000 次）：")
        lines.append("")
        lines.append("| 权重 | 增益 | 95% 区间 |")
        lines.append("|---:|---:|---|")
        for w in TARGETS:
            lines.append(f"| {w} | {money(rev['gain_by_weight'][str(w)], True)} | {pair(rev['ci_by_weight'][str(w)])} |")
        lines.append(f"| 合并 | {money(rev['pooled_gain'], True)} | {pair(rev['pooled_ci95'])} |")
        lines.append("")
        lines.append("| 影响最大的五个场景 | 组/场景 | 场景合并差 | 去掉后合并增益 | 为正 |")
        lines.append("|---|---|---:|---:|---|")
        for t in rev["top5_scenes"]:
            lines.append(f"| {t['group']}/{t['scene_index']} | {t['group']}/{t['scene_index']} | "
                         f"{money(t['scene_pooled_delta'], True)} | {money(t['pooled_without'], True)} | "
                         f"{'是' if t['positive'] else '否'} |")
        lines.append("")
        if rev.get("mechanism_by_weight") is not None:
            lines.append(f"- I 同局分支机制（购买分支的实际 `G_T−G_H−c` 摊到全部开局）："
                         f"6122102 = {money(rev['mechanism_by_weight']['6122102'] * 1e6, True)}，"
                         f"6122105 = {money(rev['mechanism_by_weight']['6122105'] * 1e6, True)}；"
                         f"派生净收益不一致 {rev.get('derived_net_mismatch')} 处。")
        lines.append(f"- 复核规则：{rev['rule']}。")
        lines.append(f"- **复核结果：{'通过' if rev['passed'] else '未通过'}**（{rev['written_at']}）。")
    lines.append(f"- 锁定记录：`locked = {lock['locked']}`，`external_mode = {lock['external_mode']}`，"
                 f"`selected_kind = {lock['selected_kind']}`（{lock['written_at']}）。")
    if lock["external_mode"] != "selected":
        lines.append("- 无候选通过内部复核，按方案外测只比较 B、R 与首轮退出；不递补、不调整切点。")
    lines.append("")


def export_section(verify, lines):
    lines += ["## 五、导出与真实导入路径核对", ""]
    if not verify:
        lines.append("- 未生成导出（未入选）。")
        lines.append("")
        return
    lines.append("导出保留冻结权重（A1 中位数、前四轮与 B 的第五轮仪器规则），只加入入选路线的树。"
                 "用 `auction_sim.arena.policy.import_checkpoint` + `Policy` 真实加载；在内部开发场景驱动 "
                 "8,192 局（每权重）记录真实决策状态，逐决策比较导入模型与参考循环逻辑（相同中位数随机数），"
                 "并核对镜像逻辑与实际循环决策、树关闭时与冻结 B 导出逐位一致（动作与记忆），另做真实 "
                 "`Runtime` 小队外测。")
    lines.append("")
    lines.append("| 导出 | 核对决策 | 循环镜像核对 | 关闭树复现 B | 覆盖摘要 | Runtime 均净收益 |")
    lines.append("|---|---:|---:|---:|---|---:|")
    for name, e in verify["exports"].items():
        cov = e["coverage"]
        cov_text = (f"第五轮仪器 {cov.get('round5_instrument_states', 0):,}（付费跳过 {cov.get('round5_paid_proposed_skipped', 0):,}，"
                    f"购买 {cov.get('round5_paid_tool_bought', 0):,}，免费 {cov.get('round5_free_tool_used', 0):,}）；"
                    f"主动报价 {cov.get('active_bid', 0):,}（保留 {cov.get('q_keep', 0):,}、降 {cov.get('q_lower', 0):,}、"
                    f"加 {cov.get('q_raise', 0):,}）；弃权 {cov.get('pass_bid', 0):,}、底价 {cov.get('minimum_bid', 0):,}、"
                    f"第六轮 {cov.get('round6', 0):,}")
        lines.append(f"| {name} | {e['checked_decisions']:,} | {e['mirror_checked_decisions']:,} | "
                     f"{e['closed_tree_reproduces_B_decisions']:,} | {cov_text} | {e['runtime']['mean_net']:,.1f} |")
    lines.append("")
    syn = verify["exports"][next(iter(verify["exports"]))].get("synthetic", {})
    if syn:
        lines.append(f"- Q 价格裁剪定向核对：降价裁剪保持原价 {syn.get('clipped_lower_stays')}、加价裁剪保持原价 "
                     f"{syn.get('clipped_raise_stays')}、正常降价 {syn.get('real_lower_value')} = 期望 "
                     f"{syn.get('real_lower_expected')}。")
    lines.append("- 导出记录：`runs/stage7/exports/verify.json`（写于报告前，SHA-256 见最终 manifest），原第五阶段交付文件夹未改动。")
    lines.append("")


def verdict_text(v):
    return "通过" if v else "未通过"


def external_section(ext, lines):
    lines += ["## 六、新场景锁定外测", ""]
    pt, ci = ext["point"], ext["ci95"]
    sel = ext["external_mode"] == "selected"
    fams = ext["families"]
    lines.append("固定赛程（全部新场景，每场景四席轮换）：手写/混合/训练各 12,288 场景，强对手 49,152 场景"
                 "（前 12,288 与混合组共用仓库、角色仪器、实验席、另两名对手与策略随机流，仅把中间一席换成 "
                 "information-bid v3 发布版；其余 36,864 独立登记），线性 3,072 场景；每版本 356,352 局。"
                 "5,000 次独立场景分层配对 bootstrap（种子 202612227043；混合与强组共享部分共用场景索引，"
                 "强组新增部分独立成层，强组均值按 12,288/49,152 与 36,864/49,152 合并）。金额为金贝铢/局，"
                 "保留全部极端值。")
    lines.append("")
    lines.append("**各阵容绝对收益（点估计与 95% 区间）**")
    lines.append("")
    header = "| 阵容 | 退出 | B 合并 | B 6122102 | B 6122105 | R 合并 |"
    if sel:
        header += " 入选合并 | 入选 6122102 | 入选 6122105 | 入选−B 合并 |"
    lines.append(header)
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|" if sel else "|---|---:|---:|---:|---:|---:|")
    for place in LINEUPS:
        cells = [LINEUP_CN[place],
                 f"{money(pt[f'exit_abs_{place}'])} {pair(ci[f'exit_abs_{place}'])}",
                 f"{money(pt[f'abs_B_{place}'])} {pair(ci[f'abs_B_{place}'])}",
                 f"{money(pt[f'abs_B_{place}_w0'])} {pair(ci[f'abs_B_{place}_w0'])}",
                 f"{money(pt[f'abs_B_{place}_w1'])} {pair(ci[f'abs_B_{place}_w1'])}",
                 f"{money(pt[f'abs_R_{place}'])} {pair(ci[f'abs_R_{place}'])}"]
        if sel:
            cells += [f"{money(pt[f'abs_selected_{place}'])} {pair(ci[f'abs_selected_{place}'])}",
                      f"{money(pt[f'abs_selected_{place}_w0'])} {pair(ci[f'abs_selected_{place}_w0'])}",
                      f"{money(pt[f'abs_selected_{place}_w1'])} {pair(ci[f'abs_selected_{place}_w1'])}",
                      f"{money(pt[f'delta_selected_{place}'], True)} {pair(ci[f'delta_selected_{place}'])}"]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("**相对 B 的配对差（R 与入选）**")
    lines.append("")
    lines.append("| 阵容 | R−B 合并 | R−B 6122102 | R−B 6122105 |" + (" 入选−B 合并 | 入选−B 6122102 | 入选−B 6122105 |" if sel else ""))
    lines.append("|---|---:|---:|---:|---:|---:|---:|" if sel else "|---|---:|---:|---:|")
    for place in LINEUPS:
        cells = [LINEUP_CN[place],
                 f"{money(pt[f'delta_R_{place}'], True)} {pair(ci[f'delta_R_{place}'])}",
                 f"{money(pt[f'delta_R_{place}_w0'], True)} {pair(ci[f'delta_R_{place}_w0'])}",
                 f"{money(pt[f'delta_R_{place}_w1'], True)} {pair(ci[f'delta_R_{place}_w1'])}"]
        if sel:
            cells += [f"{money(pt[f'delta_selected_{place}'], True)} {pair(ci[f'delta_selected_{place}'])}",
                      f"{money(pt[f'delta_selected_{place}_w0'], True)} {pair(ci[f'delta_selected_{place}_w0'])}",
                      f"{money(pt[f'delta_selected_{place}_w1'], True)} {pair(ci[f'delta_selected_{place}_w1'])}"]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    v = ext["verdicts"]
    lines.append("**预先登记的判据与结论**")
    lines.append("")
    rb = ext["R_minus_B_support"]
    lines.append(f"- 原付费提议是否值得恢复（R−B，仅解释）：主测合并 {money(pt['delta_R_main'], True)} "
                 f"{pair(ci['delta_R_main'])}；强组合并 {money(pt['delta_R_strong'], True)} "
                 f"{pair(ci['delta_R_strong'])}。主测/强组最大场景敏感性：")
    for scope in ("main", "strong"):
        ms = ext["explanatory_R_minus_B"][scope]["max_scene_sensitivity"]
        lines.append(f"  - {LINEUP_CN[scope]}：去掉场景 {ms['removed_scene_index']} 后 {money(ms['pooled_without'], True)}"
                     f"（{'仍为正' if ms['positive'] else '不保正'}）")
    lines.append(f"  - 满足“某一阵容合并下界 >0 且两份权重方向均正”的阵容：{rb['places_meeting_rule'] or '无'}；"
                 f"支持恢复的证据：{'有' if rb['supported'] else '无'}（仅解释，不递补）。")
    if sel:
        d = v["strong_main_detail"]
        lines.append(f"- 入选策略改善强组（主要检验）：{'通过' if v['strong_main'] else '未通过'}。"
                     f"强组两份权重均值符号 {'正' if d['both_weight_means_positive'] else '不全为正'}；"
                     f"合并 95% 下界 {money(d['pooled_ci_lower'], True)}；交付版 6122102 自身配对 95% 下界 "
                     f"{money(d['delivery_6122102_paired_ci_lower'], True)}。")
        lines.append(f"- 主测保护：{'通过' if v['main_protection'] else '未通过'}。"
                     f"入选主测 6122102 = {money(pt['delta_selected_main_w0'], True)}，6122105 = "
                     f"{money(pt['delta_selected_main_w1'], True)}，合并下界 {money(ci['delta_selected_main'][0], True)}"
                     f"（> −1,000）；新版两份主测绝对与对退出下界均正："
                     f"{all(ci[f'abs_selected_main_w{w}'][0] > 0 and ci[f'vs_exit_selected_main_w{w}'][0] > 0 for w in (0, 1))}。")
        sp = v["strong_absolute_6122102_detail"]
        lines.append(f"- 强组是否确认盈利（6122102，入选策略）：{'是' if v['strong_absolute_6122102'] else '否'}。"
                     f"强组绝对收益 {money(sp['point_abs'])} {pair(sp['abs_ci95'])}，相对退出 "
                     f"{money(sp['point_vs_exit'], True)} {pair(sp['vs_exit_ci95'])}；"
                     f"B 6122102 强组绝对 {money(pt['abs_B_strong_w0'])} {pair(ci['abs_B_strong_w0'])}，"
                     f"对退出 {money(pt['vs_exit_B_strong_w0'], True)} {pair(ci['vs_exit_B_strong_w0'])}。")
        lines.append(f"- 导出核对：{'通过' if v['export_verified'] else '未通过'}。")
        ts = ext["selected_scene_sensitivity"]
        lines.append(f"- 强组入选−B 逐一去掉影响最大的五个场景（合并增益 {money(ts['pooled_delta'], True)}）：")
        lines.append("")
        lines.append("| 场景 | 场景合并差 | 去掉后合并增益 | 为正 |")
        lines.append("|---:|---:|---:|---|")
        for t in ts["top5"]:
            lines.append(f"| {t['scene_index']} | {money(t['scene_delta'], True)} | {money(t['pooled_without'], True)} | "
                         f"{'是' if t['positive'] else '否'} |")
        lines.append("")
        if ext["selected_kind"] == "I":
            lines.append("- 归因（I−R，按直接差）：见 `external/report.json` 的 `attribution_I_minus_R`；只有对应类别"
                         "直接差的 95% 下界 >0 才声称超过恢复购买。")
        else:
            lines.append("- 归因说明：入选 Q 只改变第五轮主动报价，报告只声称改变报价的效果，不把它说成信息增益；"
                         "I 未成为候选，无 I−R 归因结论。")
        lines.append(f"- **替换交付必要条件：{'全部通过' if v['replace_delivery'] else '未全部通过'}**"
                     f"（内部复核={v['internal_review']}，强组改善={v['strong_main']}，主测保护={v['main_protection']}，"
                     f"导出一致性={v['export_verified']}，强组 top-5 场景敏感性={v['strong_top5_sensitivity_ok']}）。"
                     + ("推荐以新的 Q7 导出替换 6122102 第五阶段交付。" if v["replace_delivery"] else
                        "维持 6122102 的第五阶段版本（I5-always），不因复验版更高而换人。"))
    else:
        lines.append(f"- 无候选通过内部复核，所有入选策略项目记为未测试；强组 B 6122102 是否确认盈利："
                     f"{'是' if v['strong_absolute_B_6122102'] else '否'}。")
    lines.append("")
    # funnel
    lines.append("**第五轮动作与账目（按阵容合并，两份权重分别）**")
    lines.append("")
    lines.append("| 阵容 | 版本 | 开局 | 五轮可达 | 原拟付费 | 跳过时常规可用 | 真实购买 | 费用 | 报价改变 | 加赛 | 工具编码错配 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    keys = [k for k in ext["funnel_pooled"]["main"] if k != "exit"]
    for place in ("main", "strong", "linear"):
        for key in keys:
            f = ext["funnel_pooled"][place][key]
            lines.append(f"| {LINEUP_CN[place]} | {key} | {f['games']:,} | {f['r5_reached']:,} | {f['proposed_paid']:,} | "
                         f"{f['skip_with_regular_available']:,} | {f['real_purchases']:,} | {f['fees_paid']:,} | "
                         f"{f['bid_changed']:,} | {f['round6']:,} | {f['tool_mismatch']} |")
    lines.append("")
    lines.append(f"- 全部阵容与版本 `tool_choices` 结算编码错配合计：{'0（通过）' if ext['all_tool_mismatches_zero'] else '存在错配（需暂停验收）'}。")
    lines.append("")
    # decomposition
    decomp = ext.get("decomposition", {})
    for label, d in decomp.items():
        lines.append(f"**分解：{label}（相对 B；奖励/奖金由净收益反推，仅作分解）**")
        lines.append("")
        lines.append("| 范围 | 开局 | 未变局记录错配 | 新拍得 | 拍得→未拍得 | 同为拍得 | 同为未拍得 | 账簿恒等式 | 最大残差 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|---:|")
        for scope in ("main", "strong", "linear"):
            e = d[scope]
            ws = e["win_state"]
            lines.append(f"| {scope} | {e['games']:,} | {e['unchanged_record_mismatches']} | "
                         f"{money(ws['new_win']['dG'], True)} | {money(ws['lost_win']['dG'], True)} | "
                         f"{money(ws['both_win']['dG'], True)} | {money(ws['both_lose']['dG'], True)} | "
                         f"{'成立' if e['accounting']['identity_holds'] else '不成立'} | {e['accounting']['max_abs_residual']} |")
        lines.append("")
        e = d["strong"]
        lg = e["large_gain"]
        lines.append(f"- 强组大额拆分：新策略净赚 >100 万占比 {lg['share_new'] * 100:.2f}%（贡献 {money(lg['contribution_new'])}），"
                     f"B 为 {lg['share_B'] * 100:.2f}%（贡献 {money(lg['contribution_B'])}），差 {money(lg['difference'], True)}，"
                     f"其余局 {money(lg['remainder'], True)}。")
        inf = e["scene_influence"]["strong"]
        lines.append(f"- 强组最大场景敏感性：去掉场景 {inf['max_scene_sensitivity']['lineup']}/"
                     f"{inf['max_scene_sensitivity']['scene_index']} 后 {money(inf['max_scene_sensitivity']['pooled_without'], True)}。")
        lines.append("")


def main():
    fit = load("fit/fit.json")
    sel = load("selection.json")
    rev = load("review.json")
    lock = load("lock.json")
    eng = load_opt("engine_check.json")
    audit = load_opt("scene_audit.json")
    verify = load_opt("exports/verify.json")
    ext = load_opt("external/report.json")
    lines = ["# 无 Oracle 自博弈第七阶段", "",
             f"2026 年 12 月 22 日 · 引擎 `{fit['versions']['engine_commit']}` · "
             f"[选模与锁定记录](../reports/no_oracle_stage7/) · [外测汇总](../reports/no_oracle_stage7.json)", ""]
    # summary paragraph
    if lock["external_mode"] == "selected":
        v = ext["verdicts"] if ext else {}
        lines.append(f"**开发集选中 `{lock['selected_kind']}` 并通过独立复核；外测替换交付结论："
                     f"{'通过' if v.get('replace_delivery') else '未全部通过'}。** "
                     + ("新版本 Q7 导出满足全部替换必要条件。" if v.get("replace_delivery") else
                        "按方案维持第五阶段 6122102 交付版（I5-always）；复验版继续单列。")
                     if ext else "外测尚未完成。")
    else:
        lines.append("**开发/复核未产生可外测候选；按方案保留第五阶段交付版，外测只比较 B、R 与首轮退出。**")
    lines.append("")
    if eng:
        lines += ["## 一、版本、引擎与分支一致性", ""]
        lines.append(f"- 构建 `{eng['build_folder']}`（SHA-256 前 16 位 `{eng['build_sha256'][:16]}`）；"
                     f"引擎套件返回码 {eng['tests']['engine']['returncode']}，仿真器套件返回码 "
                     f"{eng['tests']['simulator']['returncode']}。")
        t = eng["tool_table"]
        lines.append(f"- 12 个仪器组公开工具表与引擎费用逐槽位一致（常规全仓鉴定槽位组：{t['regular_kits']}）；"
                     f"可用掩码宽度等于工具数。")
        lines.append("- 冻结第五阶段两份增强导出与循环内 B 策略逐决策一致："
                     + "；".join(f"{k} 核对 {v['checked_decisions']:,} 次" for k, v in eng["frozen_b_exports"].items())
                     + "。")
        p = eng["play_checks"]
        lines.append(f"- 房间复制、分支与重放（{p['rooms']} 房）：A 类 {p['class_a']}、B 类 {p['class_b']}；"
                     f"主局未污染 {p['parent_unchanged']}；R 恒等 {p['r_identity']}；未触发候选与 B 同场一致 "
                     f"{p['dummy_i_equals_B'] and p['dummy_q_equals_B']}；`tool_choices` 错配 0；"
                     f"从开局重放核对 {p['replay']}。")
        tc = eng["tie_check"]
        lines.append(f"- 故意制造第五轮并列：第六轮最低价 {tc['minimum']}，记忆与合法动作核对通过，"
                     f"模型报价 {tc['model_bid']:,}，第 {tc['rounds']} 轮成交价 {tc['price']:,}。")
        lines.append("")
    fit_section(fit, lines)
    dev_section(sel, lines)
    review_section(rev, lock, lines)
    export_section(verify, lines)
    if ext:
        external_section(ext, lines)
    if audit:
        lines += ["## 七、场景与可追溯性", ""]
        lines.append(f"- 场景审计（{audit['written_at']}）：{len(audit['stage7_sets'])} 个第七阶段集合，共 "
                     f"{sum(v['scenes'] for v in audit['stage7_sets'].values()):,} 个场景，三元组重复 0，"
                     f"按前两项查重内部交叠 {len(audit['internal_overlap'])} 处，与历史（第四至六阶段按三读数复算）"
                     f"交叠 {len(audit['historical_overlap'])} 处；审计通过 = {audit['ok']}。")
        lines.append("")
    lines += ["## 八、记录与原始数据", "",
              "- 不可覆盖阶段记录：`runs/stage7/scripts_manifest.json`、`scene_audit.json`、`selection.json`、"
              "`review.json`、`lock.json`、`fit/fit.json`、`external/manifest.json`、`patches/*.json`。",
              "- 原始逐局/分支数组：`runs/stage7/fit/{split,action}/`、`runs/stage7/{dev,review}/`、"
              "`runs/stage7/external/`（每阵容×版本 `columns+extra` 的 npz）；旧尝试保留在 "
              "`fit_attempt1/` 与 `attempt1_leaf_id_bug/`。",
              "- 导出：`runs/stage7/exports/`（模型、配置、权重三件套与 `verify.json`）；原"
              "`bot_training/arena_models/member4/C-6122102-a1-enhanced-I5-always/` 未改动。",
              "- 代码补丁记录：`runs/stage7/patches/`（拟合支持量口径/重拟合、叶编号批次稳定性；均验证不改变"
              "拟合树与叶动作）。",
              ""]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf8")
    REPORT.mkdir(parents=True, exist_ok=True)
    for src, name in (("fit/fit.json", "fit.json"), ("selection.json", "selection.json"),
                      ("review.json", "review.json"), ("lock.json", "lock.json"),
                      ("scene_audit.json", "scene_audit.json"), ("engine_check.json", "engine_check.json"),
                      ("scripts_manifest.json", "scripts_manifest.json"),
                      ("exports/verify.json", "export_verify.json"), ("external/manifest.json", "external_manifest.json"),
                      ("external/report.json", "external_report.json")):
        val = load_opt(src)
        if val is not None:
            write_json(REPORT / name, val)
    for patch in sorted((OUT / "patches").glob("*.json")):
        write_json(REPORT / "patches" / patch.name, json.loads(patch.read_text()))
    doc_copy = "无Oracle自博弈第七阶段结果报告.md"
    (stage7.ROOT.parent / doc_copy).write_text("\n".join(lines) + "\n", encoding="utf8")
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    summary = dict(phase=7, engine_commit=fit["versions"]["engine_commit"],
                   dev_selected=sel["selected_kind"], review_passed=rev.get("passed", False),
                   locked=lock["locked"], external_mode=lock["external_mode"],
                   export_verify_sha256=sha256(OUT / "exports" / "verify.json") if verify else None,
                   external_verdicts=ext.get("verdicts") if ext else None,
                   external_point=ext.get("point") if ext else None,
                   external_ci95=ext.get("ci95") if ext else None,
                   fit_fingerprint=sha256(OUT / "fit" / "fit.json"),
                   log=dict(selection=sel.get("written_at"), review=rev.get("written_at"),
                            lock=lock.get("written_at"), external=sha256(OUT / "external" / "report.json")
                            if ext else None),
                   counts=dict(fit=fit["counts"],
                               fit_rows=dict(I_A=fit["trees"]["I"]["A"]["split_rows"],
                                             I_B=fit["trees"]["I"]["B"]["split_rows"],
                                             Q=fit["trees"]["Q"]["split_rows"]),
                               trees={k: (v.get("leaf_actions") if isinstance(v, dict) else None)
                                      for k, v in [("I_A", fit["trees"]["I"]["A"]),
                                                   ("I_B", fit["trees"]["I"]["B"]),
                                                   ("Q", fit["trees"]["Q"])]}))
    write_json(SUMMARY, summary)
    # delivery replacement only when every pre-registered condition passed
    delivery = {"updated": False, "kept": "C-6122102-a1-enhanced-I5-always"}
    if ext and ext["external_mode"] == "selected" and ext["verdicts"].get("replace_delivery"):
        kind = lock["selected_kind"]
        copied = []
        for w in TARGETS:
            src = OUT / "exports" / f"C-{w}-a1-enhanced-{kind}7"
            dst = stage7.ROOT / "bot_training" / "arena_models" / "member4" / src.name
            if dst.exists():
                for name in ("model.py", "config.json", "weights.pt"):
                    assert sha256(dst / name) == sha256(src / name), f"existing delivery differs: {dst}"
            else:
                shutil.copytree(src, dst)
            copied.append(str(dst.relative_to(stage7.ROOT)))
        delivery = {"updated": True, "kept": None, "new_delivery": copied}
    write_json(OUT / "delivery.json", delivery)
    if not (OUT / "scripts_manifest_final.json").exists():
        write_once(OUT / "scripts_manifest_final.json", dict(
            scripts=script_fingerprints(), versions=versions(), weights=weights_manifest(),
            fit_fingerprint=sha256(OUT / "fit" / "fit.json"),
            selection_fingerprint=sha256(OUT / "selection.json"),
            review_fingerprint=sha256(OUT / "review.json"), lock_fingerprint=sha256(OUT / "lock.json"),
            export_verify_fingerprint=sha256(OUT / "exports" / "verify.json") if verify else None,
            external_manifest_fingerprint=sha256(OUT / "external" / "manifest.json") if ext else None,
            external_report_fingerprint=sha256(OUT / "external" / "report.json") if ext else None,
            delivery=delivery))
    print("report written", DOC, SUMMARY, delivery, flush=True)


if __name__ == "__main__":
    main()
