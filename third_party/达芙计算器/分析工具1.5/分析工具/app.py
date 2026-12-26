# app.py
"""
游戏物品生成概率可视化工具
- 单组分析
- 两组叠加对比
- 单局布局还原（正方形格子）

运行：
    pip install streamlit pandas plotly openpyxl
    streamlit run app.py

数据文件需与 app.py 同目录：
    items.xlsx（或文件名含 items / 物品 的 xlsx）
    任意 .txt 文件，文件名包含“海贝场”/“珊瑚场”/“真珠场”即自动归类
    同一场次可放多个 txt，程序会自动合并
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

FIELD_KEYWORDS = {
    "海贝场（低级）": "海贝场",
    "珊瑚场（中级）": "珊瑚场",
    "真珠场（高级）": "真珠场",
}
FIELD_ORDER = list(FIELD_KEYWORDS.keys())
COMBINED_LABEL = "全部场次（合并）"

ITEMS_FILE = "items.xlsx"

COLOR_ORDER = ["白色", "绿色", "蓝色", "紫色", "金色", "红色", "特殊红色"]
COLOR_COLORS = {
    "白色": "#e0e0e0",
    "绿色": "#4caf50",
    "蓝色": "#2196f3",
    "紫色": "#9c27b0",
    "金色": "#ffb300",
    "红色": "#f44336",
    "特殊红色": "#ff69b4",
    "未知": "#888888",
}

SMALL_ITEM_COLORS = {"白色", "绿色", "蓝色"}
SMALL_ITEM_SHAPES = {(1, 1), (2, 1), (3, 1)}
SMALL_ITEM_TAG = "◆"


def is_small_item(color, w, h):
    try:
        if color not in SMALL_ITEM_COLORS:
            return False
        return (int(w), int(h)) in SMALL_ITEM_SHAPES
    except (TypeError, ValueError):
        return False


SIZE_RE = re.compile(r"(\d+)\s*[x×]\s*(\d+)")
ROUND_RE = re.compile(r"^----- 第 (\d+) 局 -----")
BOX_RE = re.compile(r"^箱子类型：(.+)$")
LAYOUT_RE = re.compile(r"^物品布局：(.+)$")
STOCK_RE = re.compile(r"^仓库物品：(.+)$")
CELLS_RE = re.compile(r"^总格数：(\d+)")
VALUE_RE = re.compile(r"^实际价值：([\d,]+)")
SHINE_RE = re.compile(r"^闪耀之心：(.+)$")
SPECIAL_RE = re.compile(r"^特殊规则：(.+)$")

UNKNOWN_BOXES = {"", "（未选择）", "未选择", "（未记录）", "未记录"}

SAVED_STATE_FILE = BASE_DIR / ".layout_state.json"


def _load_saved_pos(field_label):
    try:
        if not SAVED_STATE_FILE.exists():
            return None
        data = json.loads(SAVED_STATE_FILE.read_text(encoding="utf-8"))
        val = data.get(field_label)
        if isinstance(val, dict):
            return (str(val.get("文件", "")), int(val.get("局号", 0)))
        return None
    except Exception:
        return None


def _save_pos(field_label, file_name, round_no):
    try:
        data = {}
        if SAVED_STATE_FILE.exists():
            try:
                data = json.loads(SAVED_STATE_FILE.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        data[field_label] = {"文件": str(file_name), "局号": int(round_no)}
        SAVED_STATE_FILE.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass


def _load_saved_idx(field_label, default=0):
    try:
        if not SAVED_STATE_FILE.exists():
            return default
        data = json.loads(SAVED_STATE_FILE.read_text(encoding="utf-8"))
        return int(data.get(field_label, default))
    except Exception:
        return default


def _save_idx(field_label, idx):
    try:
        data = {}
        if SAVED_STATE_FILE.exists():
            try:
                data = json.loads(SAVED_STATE_FILE.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        data[field_label] = int(idx)
        SAVED_STATE_FILE.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass


def _set_round_idx(field_label, n_rounds, new_idx):
    idx_key = f"layout_round_idx::{field_label}"
    new_idx = max(0, min(int(new_idx), n_rounds - 1))
    st.session_state[idx_key] = new_idx
    st.session_state["_layout_idx_dirty"] = True
    _save_idx(field_label, new_idx)
    st.rerun()


# ---------- 解析 ----------
def parse_size(s):
    m = SIZE_RE.search(str(s))
    if m:
        return int(m.group(1)), int(m.group(2))
    return 1, 1


def parse_layout_entries(s):
    out = []
    if not s:
        return out
    for chunk in s.split("；"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(",")
        if len(parts) < 4:
            continue
        cn = ",".join(parts[3:]).strip()
        if "/" not in cn:
            continue
        color, name = cn.split("/", 1)
        color = color.strip()
        name = name.strip().rstrip("!").strip()
        if color:
            out.append((color, name))
    return out


def parse_layout_full(s):
    """返回 [(x, y, w, h, color, name)]"""
    out = []
    if not s:
        return out
    for chunk in s.split("；"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(",")
        if len(parts) < 4:
            continue
        try:
            x = int(parts[0].strip())
            y = int(parts[1].strip())
        except ValueError:
            continue
        m = SIZE_RE.search(parts[2])
        if not m:
            continue
        w, h = int(m.group(1)), int(m.group(2))
        cn = ",".join(parts[3:]).strip()
        if "/" not in cn:
            continue
        color, name = cn.split("/", 1)
        color = color.strip()
        name = name.strip().rstrip("!").strip()
        if color and name:
            out.append((x, y, w, h, color, name))
    return out


def parse_stock_entries(s):
    out = []
    if not s:
        return out
    for chunk in s.split("、"):
        chunk = chunk.strip()
        if not chunk:
            continue
        m = re.match(r"^(.+?)/(.+?)×(\d+)$", chunk)
        if not m:
            continue
        color = m.group(1).strip()
        name = m.group(2).strip().rstrip("!")
        cnt = int(m.group(3))
        if color and name and cnt > 0:
            out.append((color, name, cnt))
    return out


# ---------- 文件发现与加载 ----------
def find_items_file():
    direct = BASE_DIR / ITEMS_FILE
    if direct.exists():
        return direct
    for p in sorted(BASE_DIR.glob("*.xlsx")):
        n = p.name.lower()
        if "items" in n or "物品" in p.name:
            return p
    return None


def discover_record_files():
    result = {f: [] for f in FIELD_ORDER}
    if not BASE_DIR.exists():
        return result
    for p in sorted(BASE_DIR.glob("*.txt")):
        name = p.name
        matched = None
        for field, kw in FIELD_KEYWORDS.items():
            if kw in name:
                matched = field
                break
        if matched:
            result[matched].append(p)
    return result


@st.cache_data(show_spinner=False)
def load_items(file_path_str):
    path = Path(file_path_str)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    need = ["颜色", "类型", "物品名称", "价格", "尺寸"]
    if not all(c in df.columns for c in need):
        return pd.DataFrame()
    df = df[need].copy()
    df["物品名称"] = df["物品名称"].astype(str).str.strip()
    df["颜色"] = df["颜色"].astype(str).str.strip()
    df["类型"] = df["类型"].astype(str).str.strip()
    df["价格"] = pd.to_numeric(df["价格"], errors="coerce").fillna(0).astype(int)
    sizes = df["尺寸"].apply(parse_size)
    df["宽"] = [s[0] for s in sizes]
    df["高"] = [s[1] for s in sizes]
    df["面积"] = df["宽"] * df["高"]
    df = df.drop_duplicates(subset=["颜色", "物品名称"], keep="first")
    return df


def _parse_one_file(path, field_name):
    rows = []
    total_rounds = 0
    with_layout = 0
    with_stock = 0
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    cur = None

    def finalize(d):
        nonlocal with_layout, with_stock
        if d is None:
            return
        box = d.get("box") or "未知"
        if box in UNKNOWN_BOXES:
            box = "未知"
        layout = d.get("layout")
        if layout:
            entries = parse_layout_entries(layout)
            if entries:
                with_layout += 1
            for color, name in entries:
                rows.append({
                    "场次": field_name, "箱型": box, "局号": d["round"],
                    "文件": path.name, "颜色": color,
                    "物品名称": name, "来源": "布局",
                })
            return
        stock = d.get("stock")
        if stock:
            entries = parse_stock_entries(stock)
            if entries:
                with_stock += 1
            for color, name, cnt in entries:
                for _ in range(cnt):
                    rows.append({
                        "场次": field_name, "箱型": box, "局号": d["round"],
                        "文件": path.name, "颜色": color,
                        "物品名称": name, "来源": "仓库",
                    })

    for raw in lines:
        line = raw.strip()
        m = ROUND_RE.match(line)
        if m:
            finalize(cur)
            total_rounds += 1
            cur = {"round": int(m.group(1)), "box": None, "layout": None, "stock": None}
            continue
        if cur is None:
            continue
        mb = BOX_RE.match(line)
        if mb:
            cur["box"] = mb.group(1).strip()
            continue
        ml = LAYOUT_RE.match(line)
        if ml:
            cur["layout"] = ml.group(1)
            continue
        ms = STOCK_RE.match(line)
        if ms:
            cur["stock"] = ms.group(1)
            continue

    finalize(cur)
    return rows, total_rounds, with_layout, with_stock


@st.cache_data(show_spinner=False)
def load_records(field_name, file_paths_tuple):
    all_rows = []
    total_rounds = 0
    with_layout = 0
    with_stock = 0
    used_files = []
    missing_files = []
    for fp in file_paths_tuple:
        path = Path(fp)
        if not path.exists():
            missing_files.append(path.name)
            continue
        used_files.append(path.name)
        rows, t, l, s = _parse_one_file(path, field_name)
        all_rows.extend(rows)
        total_rounds += t
        with_layout += l
        with_stock += s
    df = pd.DataFrame(all_rows)
    meta = {
        "total_rounds": total_rounds,
        "with_layout": with_layout,
        "with_stock": with_stock,
        "files": used_files,
        "missing": missing_files,
    }
    return df, meta


@st.cache_data(show_spinner=False)
def load_layouts(field_name, file_paths_tuple):
    """只解析有完整物品布局的局。返回 (布局长表, 局信息表)。"""
    layout_rows = []
    rounds_rows = []
    for fp in file_paths_tuple:
        path = Path(fp)
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        cur = None

        def finalize(d):
            if d is None:
                return
            layout = d.get("layout")
            if not layout:
                return
            entries = parse_layout_full(layout)
            if not entries:
                return
            box = d.get("box") or "未知"
            if box in UNKNOWN_BOXES:
                box = "未知"
            for x, y, w, h, color, name in entries:
                layout_rows.append({
                    "文件": path.name, "场次": field_name, "局号": d["round"],
                    "箱型": box, "x": x, "y": y, "宽": w, "高": h,
                    "颜色": color, "物品名称": name,
                })
            rounds_rows.append({
                "文件": path.name, "场次": field_name, "局号": d["round"],
                "箱型": box,
                "总格数": d.get("cells"),
                "实际价值": d.get("value"),
                "特殊规则": d.get("special") or "",
                "闪耀之心": d.get("shine") or "",
            })

        for raw in lines:
            line = raw.strip()
            m = ROUND_RE.match(line)
            if m:
                finalize(cur)
                cur = {"round": int(m.group(1)), "box": None, "layout": None,
                       "cells": None, "value": None, "special": None, "shine": None}
                continue
            if cur is None:
                continue
            mb = BOX_RE.match(line)
            if mb:
                cur["box"] = mb.group(1).strip()
                continue
            ml = LAYOUT_RE.match(line)
            if ml:
                cur["layout"] = ml.group(1)
                continue
            mc = CELLS_RE.match(line)
            if mc:
                cur["cells"] = int(mc.group(1))
                continue
            mv = VALUE_RE.match(line)
            if mv:
                cur["value"] = int(mv.group(1).replace(",", ""))
                continue
            msp = SPECIAL_RE.match(line)
            if msp:
                cur["special"] = msp.group(1).strip()
                continue
            ms = SHINE_RE.match(line)
            if ms:
                cur["shine"] = ms.group(1).strip()
                continue
        finalize(cur)

    return pd.DataFrame(layout_rows), pd.DataFrame(rounds_rows)


def load_field(discovered, field_choice):
    if field_choice == COMBINED_LABEL:
        all_files = []
        for f in FIELD_ORDER:
            all_files.extend([str(p) for p in discovered[f]])
        return load_records(COMBINED_LABEL, tuple(all_files))
    files = [str(p) for p in discovered[field_choice]]
    return load_records(field_choice, tuple(files))


def build_agg(records, items_df, box_choice, color_choice, include_stock):
    if not include_stock:
        records = records[records["来源"] == "布局"]
    if color_choice == "全部":
        candidate_colors = set(records["颜色"].dropna().unique())
    else:
        candidate_colors = {color_choice}
    candidate = items_df[items_df["颜色"].isin(candidate_colors)][
        ["颜色", "物品名称", "类型", "价格", "宽", "高", "面积"]
    ].copy()

    filtered = records.copy()
    if box_choice != "全部":
        filtered = filtered[filtered["箱型"] == box_choice]
    if color_choice != "全部":
        filtered = filtered[filtered["颜色"] == color_choice]

    cur_total = int(len(filtered))
    if filtered.empty:
        cur_rounds = 0
        cur_agg = pd.DataFrame(columns=["颜色", "物品名称", "出现次数"])
    else:
        cur_rounds = int(filtered[["文件", "局号"]].drop_duplicates().shape[0])
        cur_agg = (
            filtered.groupby(["颜色", "物品名称"], as_index=False)
            .size().rename(columns={"size": "出现次数"})
        )

    agg = cur_agg.merge(candidate, on=["颜色", "物品名称"], how="outer")
    agg["类型"] = agg["类型"].fillna("（清单未收录）")
    agg["价格"] = agg["价格"].fillna(0).astype(int)
    agg["宽"] = agg["宽"].fillna(1).astype(int)
    agg["高"] = agg["高"].fillna(1).astype(int)
    agg["面积"] = agg["面积"].fillna(1).astype(int)
    agg["出现次数"] = agg["出现次数"].fillna(0).astype(int)
    agg["概率"] = (agg["出现次数"] / cur_total) if cur_total else 0.0
    agg["每局均件"] = agg["出现次数"] / max(cur_rounds, 1)
    return agg, {"rounds": cur_rounds, "total": cur_total, "colors": candidate_colors}


def _box_options(records):
    boxes = sorted([b for b in records["箱型"].dropna().unique() if b])
    if "未知" in boxes:
        boxes.remove("未知")
        boxes.append("未知")
    return ["全部"] + boxes


def _color_options(records):
    colors_in_data = list(records["颜色"].dropna().unique())
    ordered = [c for c in COLOR_ORDER if c in colors_in_data]
    extra = sorted([c for c in colors_in_data if c not in COLOR_ORDER])
    return ["全部"] + ordered + extra


# ---------- 单组模式 ----------
def render_single(records, meta, items_df):
    with st.sidebar:
        box_choice = st.selectbox("② 箱型", _box_options(records), index=0)
        color_choice = st.selectbox("③ 颜色", _color_options(records), index=0)
        sort_key = st.selectbox(
            "④ 排序",
            ["权重（出现次数）", "价格", "尺寸（面积）", "类型"],
            index=0,
        )
        descending = st.checkbox("降序", value=True)
        top_n = st.slider("最多展示 Top N", 10, 400, 100, step=10)
        y_metric = st.selectbox("⑤ Y 轴指标", ["出现次数", "概率", "每局均件"], index=0)
        include_zero = st.checkbox(
            "图中包含 0 出现物品", value=True,
            help="清单中属于该范围、但当前箱型下出现 0 次的物品，追加到图末尾。",
        )
        include_stock = st.checkbox(
            "包含仅统计仓库件数的旧记录", value=True,
            help="旧局没有物品布局、仅有仓库件数；取消勾选则只统计有完整布局的局。",
        )
        enable_small_tag = st.checkbox(
            "标记小件（白/绿/蓝，仅 1x1/2x1/3x1）", value=False,
            key="single_small_tag",
            help="在物品名前加 ◆ 标记。仅当颜色为白/绿/蓝 且尺寸恰为 1x1 / 2x1 / 3x1 时才标记；1x2 / 1x3 不标记。",
        )

    agg, info = build_agg(records, items_df, box_choice, color_choice, include_stock)
    cur_rounds = info["rounds"]
    cur_total = info["total"]
    if agg.empty:
        st.warning("当前筛选条件下无数据。")
        return

    overall_src = records if color_choice == "全部" else records[records["颜色"] == color_choice]
    overall_rounds = int(overall_src[["文件", "局号"]].drop_duplicates().shape[0]) if not overall_src.empty else 0
    overall_total = int(len(overall_src))
    if overall_src.empty:
        overall_agg = pd.DataFrame(columns=["颜色", "物品名称", "总体出现次数", "总体概率", "总体每局均件"])
    else:
        overall_agg = (
            overall_src.groupby(["颜色", "物品名称"], as_index=False)
            .size().rename(columns={"size": "总体出现次数"})
        )
        overall_agg["总体概率"] = overall_agg["总体出现次数"] / overall_total if overall_total else 0.0
        overall_agg["总体每局均件"] = overall_agg["总体出现次数"] / max(overall_rounds, 1)

    agg = agg.merge(overall_agg, on=["颜色", "物品名称"], how="left")
    for c in ["总体出现次数", "总体概率", "总体每局均件"]:
        agg[c] = agg[c].fillna(0)

    if y_metric == "概率":
        agg["参考值"] = agg["总体概率"]
    elif y_metric == "每局均件":
        agg["参考值"] = agg["总体每局均件"]
    else:
        agg["参考值"] = agg["总体每局均件"] * cur_rounds

    name_counts = agg["物品名称"].value_counts()
    agg["显示名"] = agg.apply(
        lambda r: r["物品名称"] if name_counts.get(r["物品名称"], 0) == 1
        else f'{r["物品名称"]}（{r["颜色"]}）',
        axis=1,
    )
    if enable_small_tag:
        agg["显示名"] = agg.apply(
            lambda r: (SMALL_ITEM_TAG + r["显示名"])
            if (r["类型"] != "（清单未收录）"
                and is_small_item(r["颜色"], r["宽"], r["高"]))
            else r["显示名"],
            axis=1,
        )

    if sort_key == "权重（出现次数）":
        agg = agg.sort_values(["出现次数", "物品名称"], ascending=[not descending, True])
    elif sort_key == "价格":
        agg = agg.sort_values(["价格", "出现次数"], ascending=[not descending, False])
    elif sort_key == "尺寸（面积）":
        agg = agg.sort_values(["面积", "出现次数"], ascending=[not descending, False])
    elif sort_key == "类型":
        agg = agg.sort_values(["类型", "出现次数"], ascending=[not descending, False])
    agg = agg.reset_index(drop=True)

    unique_items = int((agg["出现次数"] > 0).sum())
    zero_items = int((agg["出现次数"] == 0).sum())
    unique_colors = int(agg.loc[agg["出现次数"] > 0, "颜色"].nunique())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("物品总件数", f"{cur_total:,}")
    c2.metric("已出现物品种类", f"{unique_items:,}")
    c3.metric("0 出现物品种类", f"{zero_items:,}")
    c4.metric("涉及颜色数", f"{unique_colors:,}")
    c5.metric("涉及局数", f"{cur_rounds:,}")

    st.caption(
        f"文件共 {meta.get('total_rounds', 0)} 局 ｜ "
        f"有物品布局 {meta.get('with_layout', 0)} 局 ｜ "
        f"仅仓库件数 {meta.get('with_stock', 0)} 局 ｜ "
        f"使用文件 {len(meta.get('files', []))} 个 ｜ "
        f"参考基准：同场次{'、同颜色' if color_choice != '全部' else ''}总体（{overall_rounds} 局）"
    )
    with st.expander("查看实际使用的文件"):
        for n in meta.get("files", []):
            st.write(f"• {n}")
        if meta.get("missing"):
            st.warning("缺失文件：" + "、".join(meta["missing"]))

    plot_df = agg.head(top_n).copy()
    if include_zero:
        zero_df = agg[agg["出现次数"] == 0]
        plot_df = pd.concat([plot_df, zero_df], ignore_index=True)
        plot_df = plot_df.drop_duplicates(subset=["颜色", "物品名称"], keep="first")

    st.subheader(f"📊 物品直方图 ｜ Y轴：{y_metric}")
    if box_choice != "全部":
        st.caption("黑色竖短线 = 同场次总体参考值（不按箱型拆分）。")
    else:
        st.caption("当前为全部箱型，参考值与实际值重合，故不单独显示参考线。")

    fig = px.bar(
        plot_df, x=y_metric, y="显示名", orientation="h",
        color="颜色", color_discrete_map=COLOR_COLORS,
        hover_data={
            "颜色": True, "物品名称": True, "概率": ":.4f", "每局均件": ":.3f",
            "总体概率": ":.4f", "总体每局均件": ":.3f", "参考值": ":.4f",
            "价格": True, "类型": True, "宽": True, "高": True, "面积": True, "出现次数": True,
        },
        title=f"展示 {len(plot_df)} / 共 {len(agg)} 种物品（其中 0 出现 {zero_items} 种）",
    )
    fig.update_layout(
        yaxis=dict(autorange="reversed", tickfont=dict(size=10)),
        height=max(420, len(plot_df) * 20 + 160),
        margin=dict(l=10, r=20, t=50, b=20),
        legend_title_text="颜色",
    )
    if y_metric == "概率":
        fig.update_layout(xaxis_tickformat=".2%")

    if box_choice != "全部" and not plot_df.empty:
        ref = plot_df[["显示名", "参考值", "颜色", "物品名称"]].copy()
        fig.add_trace(
            go.Scatter(
                x=ref["参考值"], y=ref["显示名"], mode="markers",
                marker=dict(symbol="line-ns", size=16, color="#111111",
                            line=dict(width=2, color="#111111")),
                name="同场次总体参考",
                customdata=ref[["颜色", "物品名称"]].values,
                hovertemplate=(
                    "总体参考: %{x}<br>颜色: %{customdata[0]}<br>"
                    "物品: %{customdata[1]}<extra></extra>"
                ),
            )
        )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("查看完整聚合表（全部物品，含 0 出现）"):
        show = agg.copy()
        show["是否出现"] = show["出现次数"].map(lambda x: "是" if x > 0 else "否")
        show["概率"] = show["概率"].map(lambda x: f"{x:.4%}")
        show["每局均件"] = show["每局均件"].map(lambda x: f"{x:.3f}")
        show["总体概率"] = show["总体概率"].map(lambda x: f"{x:.4%}")
        show["总体每局均件"] = show["总体每局均件"].map(lambda x: f"{x:.3f}")
        show["参考值"] = show["参考值"].map(lambda x: f"{x:.4f}" if isinstance(x, float) else x)
        show["尺寸"] = show.apply(lambda r: f"{r['宽']}x{r['高']}", axis=1)
        st.dataframe(
            show[[
                "颜色", "物品名称", "类型", "价格", "尺寸", "面积",
                "出现次数", "是否出现", "概率", "每局均件",
                "总体出现次数", "总体概率", "总体每局均件", "参考值",
            ]],
            use_container_width=True, hide_index=True,
        )

    st.subheader("🎨 颜色分布")
    color_agg = agg.groupby("颜色", as_index=False)["出现次数"].sum().rename(columns={"出现次数": "件数"})
    color_agg = color_agg[color_agg["件数"] > 0]
    if not color_agg.empty:
        order_present = [c for c in COLOR_ORDER if c in color_agg["颜色"].values]
        color_agg["颜色"] = pd.Categorical(color_agg["颜色"], categories=order_present, ordered=True)
        color_agg = color_agg.sort_values("颜色")
        col_a, col_b = st.columns(2)
        with col_a:
            fig2 = px.pie(color_agg, names="颜色", values="件数",
                          color="颜色", color_discrete_map=COLOR_COLORS, hole=0.35,
                          title="颜色件数占比")
            fig2.update_layout(height=420)
            st.plotly_chart(fig2, use_container_width=True)
        with col_b:
            fig2b = px.bar(color_agg, x="颜色", y="件数",
                           color="颜色", color_discrete_map=COLOR_COLORS,
                           title="颜色件数")
            fig2b.update_layout(height=420, showlegend=False)
            st.plotly_chart(fig2b, use_container_width=True)

    st.subheader("💰 价格 × 出现次数（气泡=尺寸面积，对数X轴）")
    scatter_df = agg[(agg["价格"] > 0) & (agg["出现次数"] > 0)]
    if not scatter_df.empty:
        fig3 = px.scatter(
            scatter_df, x="价格", y="出现次数",
            color="颜色", color_discrete_map=COLOR_COLORS,
            size="面积", size_max=25, hover_name="物品名称",
            hover_data={"类型": True, "面积": True, "概率": ".4f"},
        )
        fig3.update_layout(height=520, xaxis_type="log")
        st.plotly_chart(fig3, use_container_width=True)

    missing = agg[agg["类型"] == "（清单未收录）"]
    if not missing.empty:
        st.warning(
            f"有 {len(missing)} 种物品未在物品清单中找到（价格按 0 计）："
            + "、".join(missing["物品名称"].head(20).tolist())
            + (" …" if len(missing) > 20 else "")
        )


# ---------- 两组对比模式 ----------
def _label_of(field, box, color):
    parts = [field]
    if box != "全部":
        parts.append(box)
    if color != "全部":
        parts.append(color)
    return " / ".join(parts)


def render_compare(discovered, items_df):
    with st.sidebar:
        st.subheader("🅰 组A（基础）")
        field_a = st.selectbox("组A 场次", FIELD_ORDER + [COMBINED_LABEL], index=0, key="a_field")
        records_a, meta_a = load_field(discovered, field_a)
        if records_a.empty:
            st.error("组A 无数据。")
            return
        box_a = st.selectbox("组A 箱型", _box_options(records_a), index=0, key="a_box")
        color_a = st.selectbox("组A 颜色", _color_options(records_a), index=0, key="a_color")

        st.subheader("🅱 组B（叠加）")
        field_b = st.selectbox("组B 场次", FIELD_ORDER + [COMBINED_LABEL], index=1, key="b_field")
        records_b, meta_b = load_field(discovered, field_b)
        if records_b.empty:
            st.error("组B 无数据。")
            return
        box_b = st.selectbox("组B 箱型", _box_options(records_b), index=0, key="b_box")
        color_b = st.selectbox("组B 颜色", _color_options(records_b), index=0, key="b_color")

        st.divider()
        y_metric = st.selectbox("Y 轴指标", ["概率", "每局均件", "出现次数"], index=0, key="cmp_y")
        sort_by = st.selectbox(
            "排序依据",
            ["按组A值", "按组B值", "按变化量 Δ", "按变化率 Δ%", "按 |Δ|"],
            index=0, key="cmp_sort",
        )
        descending = st.checkbox("降序", value=True, key="cmp_desc")
        top_n = st.slider("最多展示 Top N", 10, 400, 100, step=10, key="cmp_topn")
        include_stock = st.checkbox(
            "包含仅统计仓库件数的旧记录", value=True, key="cmp_stock",
        )
        enable_small_tag = st.checkbox(
            "标记小件（白/绿/蓝，仅 1x1/2x1/3x1）", value=False,
            key="cmp_small_tag",
            help="在物品名前加 ◆ 标记。仅当颜色为白/绿/蓝 且尺寸恰为 1x1 / 2x1 / 3x1 时才标记；1x2 / 1x3 不标记。",
        )

    agg_a, info_a = build_agg(records_a, items_df, box_a, color_a, include_stock)
    agg_b, info_b = build_agg(records_b, items_df, box_b, color_b, include_stock)

    merged = pd.merge(
        agg_a[["颜色", "物品名称", "类型", "价格", "宽", "高", "面积",
               "出现次数", "概率", "每局均件"]],
        agg_b[["颜色", "物品名称", "出现次数", "概率", "每局均件"]],
        on=["颜色", "物品名称"], how="outer", suffixes=("_A", "_B"),
    )
    merged["类型"] = merged["类型"].fillna("（清单未收录）")
    merged["价格"] = merged["价格"].fillna(0).astype(int)
    merged["宽"] = merged["宽"].fillna(1).astype(int)
    merged["高"] = merged["高"].fillna(1).astype(int)
    merged["面积"] = merged["面积"].fillna(1).astype(int)
    for c in ["出现次数_A", "出现次数_B", "概率_A", "概率_B", "每局均件_A", "每局均件_B"]:
        merged[c] = merged[c].fillna(0)

    if y_metric == "概率":
        va, vb = "概率_A", "概率_B"
    elif y_metric == "每局均件":
        va, vb = "每局均件_A", "每局均件_B"
    else:
        va, vb = "出现次数_A", "出现次数_B"

    merged["val_A"] = merged[va].astype(float)
    merged["val_B"] = merged[vb].astype(float)
    merged["delta"] = merged["val_B"] - merged["val_A"]
    merged["delta_pct"] = merged.apply(
        lambda r: (r["delta"] / r["val_A"]) if r["val_A"] > 0 else None, axis=1
    )

    name_counts = merged["物品名称"].value_counts()
    merged["显示名"] = merged.apply(
        lambda r: r["物品名称"] if name_counts.get(r["物品名称"], 0) == 1
        else f'{r["物品名称"]}（{r["颜色"]}）',
        axis=1,
    )
    if enable_small_tag:
        merged["显示名"] = merged.apply(
            lambda r: (SMALL_ITEM_TAG + r["显示名"])
            if (r["类型"] != "（清单未收录）"
                and is_small_item(r["颜色"], r["宽"], r["高"]))
            else r["显示名"],
            axis=1,
        )

    if sort_by == "按组A值":
        merged = merged.sort_values("val_A", ascending=not descending)
    elif sort_by == "按组B值":
        merged = merged.sort_values("val_B", ascending=not descending)
    elif sort_by == "按变化量 Δ":
        merged = merged.sort_values("delta", ascending=not descending)
    elif sort_by == "按变化率 Δ%":
        merged = merged.sort_values("delta_pct", ascending=not descending, na_position="last")
    elif sort_by == "按 |Δ|":
        merged["abs_delta"] = merged["delta"].abs()
        merged = merged.sort_values("abs_delta", ascending=not descending)
    merged = merged.reset_index(drop=True)

    label_a = _label_of(field_a, box_a, color_a)
    label_b = _label_of(field_b, box_b, color_b)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("组A 物品总件数", f"{info_a['total']:,}")
    c2.metric("组B 物品总件数", f"{info_b['total']:,}")
    c3.metric("组A 涉及局数", f"{info_a['rounds']:,}")
    c4.metric("组B 涉及局数", f"{info_b['rounds']:,}")
    st.caption(f"组A：**{label_a}** ｜ 组B：**{label_b}** ｜ Y轴：{y_metric}")

    plot_df = merged.head(top_n).copy()
    if plot_df.empty:
        st.warning("当前筛选下无物品可对比。")
        return

    st.subheader(f"📊 组A vs 组B 叠加直方图 ｜ Y轴：{y_metric}")
    st.caption(
        "深色条 = 组A，半透明条 = 组B；"
        "B 超出 A 的浅色段 = 增长；A 超出 B 的黑色斜纹段 = 缩短（深色高亮）。"
        "悬停查看 Δ 与 Δ%。"
    )

    colors_list = [COLOR_COLORS.get(c, "#888888") for c in plot_df["颜色"]]
    custom = plot_df[[
        "颜色", "物品名称", "val_A", "val_B", "delta", "delta_pct", "价格", "类型"
    ]].values

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=plot_df["显示名"], x=plot_df["val_A"], orientation="h",
        name=f"A: {label_a}",
        marker=dict(color=colors_list, line=dict(width=0)),
        customdata=custom,
        hovertemplate=(
            "物品: %{customdata[1]}（%{customdata[0]}）<br>"
            "A值: %{x}<br>"
            "B值: %{customdata[3]}<br>"
            "Δ(B-A): %{customdata[4]}<br>"
            "Δ%: %{customdata[5]}<br>"
            "价格: %{customdata[6]} ｜ 类型: %{customdata[7]}"
            "<extra></extra>"
        ),
    ))
    fig.add_trace(go.Bar(
        y=plot_df["显示名"], x=plot_df["val_B"], orientation="h",
        name=f"B: {label_b}",
        marker=dict(color=colors_list, opacity=0.45, line=dict(width=0)),
        customdata=custom,
        hovertemplate=(
            "物品: %{customdata[1]}（%{customdata[0]}）<br>"
            "A值: %{customdata[2]}<br>"
            "B值: %{x}<br>"
            "Δ(B-A): %{customdata[4]}<br>"
            "Δ%: %{customdata[5]}<br>"
            "价格: %{customdata[6]} ｜ 类型: %{customdata[7]}"
            "<extra></extra>"
        ),
    ))

    shrink = plot_df[plot_df["delta"] < 0]
    if not shrink.empty:
        shrink_custom = shrink[[
            "颜色", "物品名称", "val_A", "val_B", "delta", "delta_pct", "价格", "类型"
        ]].values
        fig.add_trace(go.Bar(
            y=shrink["显示名"], x=(shrink["val_A"] - shrink["val_B"]).tolist(),
            base=shrink["val_B"].tolist(),
            orientation="h",
            name="缩短量（A−B）",
            marker=dict(
                color="#1a1a1a",
                pattern=dict(shape="/", fgcolor="#ffffff", size=4),
                line=dict(width=0),
            ),
            customdata=shrink_custom,
            hovertemplate=(
                "物品: %{customdata[1]}（%{customdata[0]}）<br>"
                "A值: %{customdata[2]}<br>"
                "B值: %{customdata[3]}<br>"
                "Δ(B-A): %{customdata[4]}<br>"
                "Δ%: %{customdata[5]}<br>"
                "缩短量(A-B): %{x}<br>"
                "价格: %{customdata[6]} ｜ 类型: %{customdata[7]}"
                "<extra></extra>"
            ),
        ))
    fig.update_layout(
        barmode="overlay",
        yaxis=dict(autorange="reversed", tickfont=dict(size=10)),
        height=max(420, len(plot_df) * 22 + 160),
        margin=dict(l=10, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    if y_metric == "概率":
        fig.update_layout(xaxis_tickformat=".2%")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📈 变化量 Δ（组B − 组A）")
    delta_df = plot_df.copy()
    delta_df["方向"] = delta_df["delta"].map(lambda x: "增长" if x > 0 else ("缩短" if x < 0 else "不变"))
    delta_df["颜色标识"] = delta_df["方向"].map({"增长": "#4caf50", "缩短": "#f44336", "不变": "#9e9e9e"})
    fig_delta = go.Figure(go.Bar(
        y=delta_df["显示名"], x=delta_df["delta"], orientation="h",
        marker=dict(color=delta_df["颜色标识"].tolist()),
        customdata=delta_df[["val_A", "val_B", "delta_pct", "颜色", "物品名称"]].values,
        hovertemplate=(
            "物品: %{customdata[4]}（%{customdata[3]}）<br>"
            "A: %{customdata[0]}<br>B: %{customdata[1]}<br>"
            "Δ: %{x}<br>Δ%: %{customdata[2]}<extra></extra>"
        ),
    ))
    fig_delta.update_layout(
        yaxis=dict(autorange="reversed", tickfont=dict(size=10)),
        height=max(420, len(delta_df) * 20 + 160),
        margin=dict(l=10, r=20, t=50, b=20),
        showlegend=False,
    )
    if y_metric == "概率":
        fig_delta.update_layout(xaxis_tickformat=".2%")
    st.plotly_chart(fig_delta, use_container_width=True)

    with st.expander("查看完整对比表（含未进入 Top N 的物品）"):
        show = merged.copy()
        if y_metric == "概率":
            fmt_a = show["val_A"].map(lambda x: f"{x:.4%}")
            fmt_b = show["val_B"].map(lambda x: f"{x:.4%}")
            fmt_d = show["delta"].map(lambda x: f"{x:+.4%}")
        else:
            fmt_a = show["val_A"].map(lambda x: f"{x:.3f}" if y_metric == "每局均件" else f"{int(x)}")
            fmt_b = show["val_B"].map(lambda x: f"{x:.3f}" if y_metric == "每局均件" else f"{int(x)}")
            fmt_d = show["delta"].map(lambda x: f"{x:+.3f}" if y_metric == "每局均件" else f"{int(x):+d}")
        show["A值"] = fmt_a
        show["B值"] = fmt_b
        show["Δ"] = fmt_d
        show["Δ%"] = show["delta_pct"].map(lambda x: "—" if pd.isna(x) else f"{x:+.2%}")
        show["方向"] = show["delta"].map(lambda x: "增长" if x > 0 else ("缩短" if x < 0 else "不变"))
        show["尺寸"] = show.apply(lambda r: f"{r['宽']}x{r['高']}", axis=1)
        st.dataframe(
            show[[
                "颜色", "物品名称", "类型", "价格", "尺寸", "面积",
                "出现次数_A", "出现次数_B",
                "概率_A", "概率_B", "每局均件_A", "每局均件_B",
                "A值", "B值", "Δ", "Δ%", "方向",
            ]],
            use_container_width=True, hide_index=True,
        )

    with st.expander("⚠️ 对比口径说明"):
        st.markdown(
            "- **组A 为基础，组B 叠加**：深色条为 A，半透明条为 B。B 超出 A 的部分为增长，A 超出 B 的部分为缩短。\n"
            "- **Δ = B − A**：正值表示增长，负值表示缩短；Δ% = Δ / A，A=0 时显示“—”。\n"
            "- **概率、每局均件的分母不同**：A 和 B 各自用自己筛选范围的总件数、局数作分母。\n"
            "- **颜色**：取并集；只在 A 出现的物品 B=0，只在 B 出现的物品 A=0。\n"
            "- **排序依据**：可切到“按变化量 Δ”或“按 |Δ|”优先看变化最大的物品。"
        )


# ---------- 单局布局还原 ----------
def render_layout(field_label, files, items_df):
    layouts_df, rounds_df = load_layouts(field_label, files)
    if layouts_df.empty or rounds_df.empty:
        st.warning(
            "没有找到带完整 `物品布局` 的记录。\n"
            "只有含 `物品布局` 的局才能还原；仅有 `仓库物品` 的旧记录无法还原坐标。"
        )
        return

    # ---- 计算每局统计（件数 / 价格合计 / 各颜色数量） ----
    layouts_df = layouts_df.copy()
    _price_map = items_df.set_index(["颜色", "物品名称"])["价格"].to_dict()
    layouts_df["__价格"] = layouts_df.apply(
        lambda r: int(_price_map.get((r["颜色"], r["物品名称"]), 0)), axis=1
    )

    round_stats = (
        layouts_df.groupby(["文件", "局号"])
        .agg(件数=("物品名称", "size"), 统计价格合计=("__价格", "sum"))
        .reset_index()
    )

    _color_pivot = (
        layouts_df.groupby(["文件", "局号", "颜色"]).size().unstack(fill_value=0)
    )
    for _c in COLOR_ORDER:
        if _c not in _color_pivot.columns:
            _color_pivot[_c] = 0
    _color_pivot = _color_pivot[COLOR_ORDER]
    _color_pivot.columns = [f"颜色_{_c}" for _c in COLOR_ORDER]
    round_stats = round_stats.merge(
        _color_pivot.reset_index(), on=["文件", "局号"], how="left"
    )

    rounds_df = rounds_df.merge(round_stats, on=["文件", "局号"], how="left")
    for _col in ["件数", "统计价格合计"] + [f"颜色_{_c}" for _c in COLOR_ORDER]:
        if _col not in rounds_df.columns:
            rounds_df[_col] = 0
        rounds_df[_col] = rounds_df[_col].fillna(0).astype(int)

    # ---- 高级筛选（必须有 / 不能有物品） ----
    layouts_df["__物品键"] = layouts_df["颜色"] + " / " + layouts_df["物品名称"]
    _all_item_keys = sorted(layouts_df["__物品键"].unique().tolist())
    _round_item_sets = (
        layouts_df.groupby(["文件", "局号"])["__物品键"].apply(set).to_dict()
    )

    with st.sidebar:
        st.header("⚙️ 高级筛选（可选）")
        with st.expander("按物品筛选局", expanded=False):
            include_items = st.multiselect(
                "必须有这些物品（可多选）",
                _all_item_keys, default=[],
                key=f"layout_include::{field_label}",
                help="不选则不限；多件时按下方 AND/OR 规则匹配",
            )
            if len(include_items) > 1:
                include_mode = st.radio(
                    "必须有 · 多件匹配规则",
                    ["AND", "OR"], index=0,
                    key=f"layout_include_mode::{field_label}",
                    help="AND：局内必须同时包含所有选中物品；OR：至少包含其中一件",
                    horizontal=True,
                )
            else:
                include_mode = "AND"

            exclude_items = st.multiselect(
                "不能有这些物品（可多选）",
                _all_item_keys, default=[],
                key=f"layout_exclude::{field_label}",
                help="不选则不限；多件时按下方 AND/OR 规则匹配",
            )
            if len(exclude_items) > 1:
                exclude_mode = st.radio(
                    "不能有 · 多件匹配规则",
                    ["OR", "AND"], index=0,
                    key=f"layout_exclude_mode::{field_label}",
                    help="OR：局内出现任意一件就排除（最常用）；AND：只有同时出现全部选中物品才排除",
                    horizontal=True,
                )
            else:
                exclude_mode = "OR"

            _overlap = set(include_items) & set(exclude_items)
            if _overlap:
                st.warning(
                    "「必须有」和「不能有」中存在相同物品："
                    + "、".join(sorted(_overlap))
                )

    if include_items or exclude_items:
        _n_before = len(rounds_df)

        def _match(_k):
            _s = _round_item_sets.get(_k, set())
            if include_items:
                if include_mode == "AND":
                    if not all(x in _s for x in include_items):
                        return False
                else:
                    if not any(x in _s for x in include_items):
                        return False
            if exclude_items:
                if exclude_mode == "OR":
                    if any(x in _s for x in exclude_items):
                        return False
                else:
                    if all(x in _s for x in exclude_items):
                        return False
            return True

        _keys = list(zip(rounds_df["文件"], rounds_df["局号"].astype(int)))
        _keep = [_match(k) for k in _keys]
        rounds_df = rounds_df[_keep].reset_index(drop=True)
        if rounds_df.empty:
            st.warning("筛选后无匹配局，请放宽筛选条件。")
            return
        st.sidebar.caption(f"⚙️ 筛选：{_n_before} → {len(rounds_df)} 局")

    with st.sidebar:
        st.header("② 选择局")
        sort_options = [
            "按局号",
            "按占格（总格数）",
            "按价格（实际价值）",
            "按件数",
        ] + [f"按颜色·{c} 数量" for c in COLOR_ORDER]
        sort_key = st.selectbox(
            "排序方式", sort_options, index=0,
            key=f"layout_sort::{field_label}",
        )
        descending = st.checkbox(
            "降序", value=True,
            key=f"layout_desc::{field_label}",
            help="「按局号」降序即局号倒序；其它项按对应统计列降序/升序。",
        )

        if sort_key == "按局号":
            rounds_sorted = rounds_df.sort_values(
                ["文件", "局号"], ascending=[True, not descending]
            ).reset_index(drop=True)
        else:
            if sort_key == "按占格（总格数）":
                sort_col = "总格数"
            elif sort_key == "按价格（实际价值）":
                sort_col = "实际价值"
            elif sort_key == "按件数":
                sort_col = "件数"
            else:
                _color_name = (
                    sort_key.replace("按颜色·", "").replace(" 数量", "").strip()
                )
                sort_col = f"颜色_{_color_name}"
            rounds_sorted = rounds_df.sort_values(
                [sort_col, "文件", "局号"],
                ascending=[not descending, True, True],
                na_position="last",
            ).reset_index(drop=True)

        labels = []
        for _, r in rounds_sorted.iterrows():
            _v = r["实际价值"]
            _vs = f"{int(_v):,}" if pd.notna(_v) else "—"
            _c = r["总格数"]
            _cs = f"{int(_c)}" if pd.notna(_c) else "—"
            _j = int(r["件数"]) if pd.notna(r["件数"]) else 0
            labels.append(
                f"第 {int(r['局号'])} 局 ｜ {r['箱型']} ｜ {_cs}格 ｜ {_vs} ｜ {_j}件"
            )

        n_rounds = len(labels)
        pos_key = f"layout_pos::{field_label}"
        sel_key = f"layout_round_sel::{field_label}"
        sig_key = f"layout_sort_sig::{field_label}"
        nav_key = f"layout_nav::{field_label}"

        if n_rounds > 0:
            # (A) 防止 sel_key 越界
            if sel_key in st.session_state:
                try:
                    _v = int(st.session_state[sel_key])
                    if _v >= n_rounds:
                        st.session_state[sel_key] = n_rounds - 1
                    elif _v < 0:
                        st.session_state[sel_key] = 0
                except Exception:
                    st.session_state[sel_key] = 0

            _filter_sig = (
                "|inc=" + "+".join(sorted(include_items))
                + "|inm=" + include_mode
                + "|exc=" + "+".join(sorted(exclude_items))
                + "|exm=" + exclude_mode
            )
            sort_sig = f"{sort_key}|{bool(descending)}|{field_label}{_filter_sig}"
            need_resync = (
                pos_key not in st.session_state
                or sel_key not in st.session_state
                or st.session_state.get(sig_key) != sort_sig
            )

            # (B) 首次进入 / 排序变化：从文件恢复位置
            if need_resync:
                _saved = _load_saved_pos(field_label)
                _valid = False
                if _saved is not None:
                    _m = (
                        (rounds_sorted["文件"] == _saved[0])
                        & (rounds_sorted["局号"] == _saved[1])
                    )
                    _valid = bool(_m.any())
                if not _valid:
                    _saved = (
                        rounds_sorted.iloc[0]["文件"],
                        int(rounds_sorted.iloc[0]["局号"]),
                    )
                st.session_state[pos_key] = _saved
                _m = (
                    (rounds_sorted["文件"] == _saved[0])
                    & (rounds_sorted["局号"] == _saved[1])
                )
                st.session_state[sel_key] = int(_m.values.argmax())
                st.session_state[sig_key] = sort_sig

            # (C) 处理来自上一轮「上一局/下一局」按钮的导航
            #     必须在 selectbox 实例化之前完成，否则会触发
            #     StreamlitAPIException: cannot be modified after instantiated
            _nav = st.session_state.pop(nav_key, None)
            if _nav is not None and pos_key in st.session_state:
                _cf, _cr = st.session_state[pos_key]
                _m = (
                    (rounds_sorted["文件"] == _cf)
                    & (rounds_sorted["局号"] == _cr)
                )
                _ci = int(_m.values.argmax()) if _m.any() else 0
                _tgt = _ci + (-1 if _nav == "prev" else 1)
                _tgt = max(0, min(_tgt, n_rounds - 1))
                _new = rounds_sorted.iloc[_tgt]
                st.session_state[pos_key] = (_new["文件"], int(_new["局号"]))
                st.session_state[sel_key] = _tgt
                _save_pos(field_label, _new["文件"], _new["局号"])

            # (D) 当前索引
            _cf, _cr = st.session_state[pos_key]
            _m = (
                (rounds_sorted["文件"] == _cf)
                & (rounds_sorted["局号"] == _cr)
            )
            cur_idx = int(_m.values.argmax()) if _m.any() else 0

            # (E) 上一局
            if st.button(
                "⬆️ 上一局",
                use_container_width=True,
                disabled=(cur_idx <= 0),
                key=f"layout_prev::{field_label}",
            ):
                st.session_state[nav_key] = "prev"
                st.rerun()

            # (F) 下拉框
            sel_idx = int(st.selectbox(
                "局列表（仅含有布局的局）",
                options=list(range(n_rounds)),
                format_func=lambda i: labels[i],
                key=sel_key,
            ))

            # (G) 用户主动在下拉框选了新的局
            if sel_idx != cur_idx:
                _new = rounds_sorted.iloc[sel_idx]
                st.session_state[pos_key] = (_new["文件"], int(_new["局号"]))
                _save_pos(field_label, _new["文件"], _new["局号"])
                st.rerun()

            # (H) 下一局：只写 nav_key，绝不触碰 sel_key
            if st.button(
                "⬇️ 下一局",
                use_container_width=True,
                disabled=(cur_idx >= n_rounds - 1),
                key=f"layout_next::{field_label}",
            ):
                st.session_state[nav_key] = "next"
                st.rerun()
        else:
            sel_idx = 0

        st.header("③ 显示选项")
        show_text = st.checkbox("显示物品名称", value=True, key="layout_show_text")
        only_big = st.checkbox("仅面积≥2 显示文字", value=False, key="layout_only_big")
        text_max = st.slider("文字最大长度", 2, 12, 5, key="layout_text_max")
        highlight = st.text_input("高亮物品名（包含匹配）", key="layout_highlight")
        color_filter = st.selectbox(
            "仅高亮某颜色", ["全部"] + COLOR_ORDER, index=0, key="layout_color_filter"
        )
        cell_px = st.slider("每格像素", 24, 80, 48, step=4, key="layout_cell_px")
        enable_small_tag = st.checkbox(
            "标记小件（白/绿/蓝，仅 1x1/2x1/3x1）", value=False,
            key="layout_small_tag",
            help="小件物品显示青色虚线粗边框。仅当颜色为白/绿/蓝 且尺寸恰为 1x1 / 2x1 / 3x1 时才标记；1x2 / 1x3 不标记。",
        )

    sel = rounds_sorted.iloc[sel_idx]
    one_full = layouts_df[
        (layouts_df["文件"] == sel["文件"]) & (layouts_df["局号"] == sel["局号"])
    ].copy()
    if one_full.empty:
        st.warning("该局布局解析为空。")
        return

    price_map = items_df.set_index(["颜色", "物品名称"])["价格"].to_dict()
    type_map = items_df.set_index(["颜色", "物品名称"])["类型"].to_dict()
    one_full["价格"] = one_full.apply(
        lambda r: int(price_map.get((r["颜色"], r["物品名称"]), 0)), axis=1
    )
    one_full["类型"] = one_full.apply(
        lambda r: type_map.get((r["颜色"], r["物品名称"]), "未收录"), axis=1
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("箱型", str(sel["箱型"]))
    c2.metric("总格数", f"{int(sel['总格数'])}" if pd.notna(sel["总格数"]) else "—")
    c3.metric("实际价值", f"{int(sel['实际价值']):,}" if pd.notna(sel["实际价值"]) else "—")
    c4.metric("物品件数", f"{len(one_full)}")
    c5.metric("物品种类", f"{one_full['物品名称'].nunique()}")
    c6.metric("布局价格合计", f"{int(one_full['价格'].sum()):,}")

    extra = []
    if str(sel.get("特殊规则") or "").strip():
        extra.append(f"特殊规则：{sel['特殊规则']}")
    if str(sel.get("闪耀之心") or "").strip() not in ("", "无"):
        extra.append(f"闪耀之心：{sel['闪耀之心']}")
    if extra:
        st.info(" ｜ ".join(extra))

    if pd.notna(sel["实际价值"]) and int(one_full["价格"].sum()) != int(sel["实际价值"]):
        st.caption(
            f"⚠️ 布局价格合计 {int(one_full['价格'].sum()):,} "
            f"与记录实际价值 {int(sel['实际价值']):,} 不一致（可能有翻倍、特殊红、清单价格差异或未收录物品）。"
        )

    max_x = int((one_full["x"] + one_full["宽"]).max())
    max_y = int((one_full["y"] + one_full["高"]).max())

    x_pad = 0.2
    y_pad = 0.2
    x_range = max_x + 2 * x_pad
    y_range = max_y + 2 * y_pad

    margin_l, margin_r, margin_t, margin_b = 40, 20, 60, 40
    plot_width = int(x_range * cell_px) + margin_l + margin_r
    plot_height = int(y_range * cell_px) + margin_t + margin_b

    fig = go.Figure()
    for _, r in one_full.iterrows():
        is_target = (color_filter == "全部") or (r["颜色"] == color_filter)
        if is_target:
            fillcolor = COLOR_COLORS.get(r["颜色"], "#888888")
            opacity = 0.6
            line = dict(color="#222222", width=1)
            if enable_small_tag and is_small_item(r["颜色"], r["宽"], r["高"]):
                line = dict(color="#00bcd4", width=3, dash="dash")
                opacity = 0.8
            if highlight and highlight in r["物品名称"]:
                line = dict(color="#ff0000", width=3)
                opacity = 0.85
            if show_text and (not only_big or r["宽"] * r["高"] >= 2):
                name = r["物品名称"]
                text_show = name if len(name) <= text_max else name[:text_max] + "…"
            else:
                text_show = ""
        else:
            fillcolor = "#eeeeee"
            opacity = 0.25
            line = dict(color="#bbbbbb", width=1)
            text_show = ""

        fig.add_shape(
            type="rect",
            x0=r["x"], y0=r["y"], x1=r["x"] + r["宽"], y1=r["y"] + r["高"],
            fillcolor=fillcolor, opacity=opacity, line=line,
        )
        if text_show:
            fig.add_annotation(
                x=r["x"] + r["宽"] / 2, y=r["y"] + r["高"] / 2,
                text=text_show, showarrow=False,
                font=dict(size=max(8, int(cell_px * 0.2)), color="#111111"),
            )

    hover_custom = one_full[["颜色", "物品名称", "x", "y", "宽", "高", "价格", "类型"]].values
    fig.add_trace(go.Scatter(
        x=(one_full["x"] + one_full["宽"] / 2).tolist(),
        y=(one_full["y"] + one_full["高"] / 2).tolist(),
        mode="markers",
        marker=dict(size=1, opacity=0),
        customdata=hover_custom,
        hovertemplate=(
            "物品: %{customdata[1]}（%{customdata[0]}）<br>"
            "坐标: (%{customdata[2]}, %{customdata[3]})<br>"
            "尺寸: %{customdata[4]}x%{customdata[5]}<br>"
            "价格: %{customdata[6]}<br>"
            "类型: %{customdata[7]}<extra></extra>"
        ),
        showlegend=False,
    ))

    fig.update_xaxes(
        range=[-x_pad, max_x + x_pad],
        dtick=1,
        showgrid=True,
        gridcolor="#cccccc",
        zeroline=False,
        side="top",
        tickfont=dict(size=max(8, int(cell_px * 0.18))),
    )
    fig.update_yaxes(
        range=[max_y + y_pad, -y_pad],
        dtick=1,
        showgrid=True,
        gridcolor="#cccccc",
        zeroline=False,
        tickfont=dict(size=max(8, int(cell_px * 0.18))),
    )
    fig.update_layout(
        width=plot_width,
        height=plot_height,
        plot_bgcolor="white",
        margin=dict(l=margin_l, r=margin_r, t=margin_t, b=margin_b),
        title=f"第 {int(sel['局号'])} 局布局 ｜ {sel['箱型']}",
    )

    st.plotly_chart(fig, use_container_width=False)
    if enable_small_tag:
        st.caption("🔷 青色虚线粗边框 = 小件（白/绿/蓝 且 尺寸为 1x1 / 2x1 / 3x1）")

    st.subheader("📋 物品清单（按坐标排序）")
    table = one_full.copy()
    table["坐标"] = table.apply(lambda r: f"({r['x']},{r['y']})", axis=1)
    table["尺寸"] = table.apply(lambda r: f"{r['宽']}x{r['高']}", axis=1)
    table = table[["颜色", "物品名称", "类型", "坐标", "尺寸", "价格"]]
    table = table.sort_values(["坐标"]).reset_index(drop=True)
    st.dataframe(table, use_container_width=True, hide_index=True)

    st.subheader("🎨 按颜色汇总")
    color_sum = (
        one_full.groupby("颜色", as_index=False)
        .agg(件数=("物品名称", "size"), 价格合计=("价格", "sum"))
        .sort_values("件数", ascending=False)
    )
    st.dataframe(color_sum, use_container_width=True, hide_index=True)

    csv = table.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ 下载当前布局 CSV", csv,
        file_name=f"layout_round_{int(sel['局号'])}.csv",
        mime="text/csv",
    )

    st.caption(
        "坐标原点在左上角；x 向右，y 向下。采用固定像素尺寸且绘图区宽高比与数据范围一致，"
        "格子始终为正方形；价格取自物品清单，未收录物品价格按 0 计。"
    )



# ---------- 分布热力图 ----------
def render_heatmap(discovered, items_df):
    with st.sidebar:
        st.header("① 场次")
        field = st.radio(
            "选择场次", FIELD_ORDER + [COMBINED_LABEL], index=0, key="hm_field"
        )

    if field == COMBINED_LABEL:
        files = tuple(str(p) for f in FIELD_ORDER for p in discovered[f])
    else:
        files = tuple(str(p) for p in discovered[field])

    layouts_df, _ = load_layouts(field, files)
    if layouts_df.empty:
        st.warning(
            "该场次没有带完整 `物品布局` 的记录，无法生成热力图。\n"
            "只有含 `物品布局` 的局才能还原坐标。"
        )
        return

    type_map = items_df.set_index(["颜色", "物品名称"])["类型"].to_dict()
    layouts_df = layouts_df.copy()
    layouts_df["类型"] = layouts_df.apply(
        lambda r: type_map.get((r["颜色"], r["物品名称"]), "（清单未收录）"), axis=1
    )
    layouts_df["尺寸"] = layouts_df["宽"].astype(str) + "x" + layouts_df["高"].astype(str)
    layouts_df["物品"] = layouts_df["颜色"] + " / " + layouts_df["物品名称"]

    with st.sidebar:
        st.header("② 筛选条件")
        all_colors = sorted(layouts_df["颜色"].unique().tolist())
        colors_sel = st.multiselect(
            "颜色", all_colors, default=all_colors, key="hm_colors"
        )
        all_sizes = sorted(layouts_df["尺寸"].unique().tolist())
        sizes_sel = st.multiselect(
            "尺寸", all_sizes, default=all_sizes, key="hm_sizes"
        )
        all_types = sorted(layouts_df["类型"].unique().tolist())
        types_sel = st.multiselect(
            "类型", all_types, default=all_types, key="hm_types"
        )

        items_pool = layouts_df[
            layouts_df["颜色"].isin(colors_sel)
            & layouts_df["尺寸"].isin(sizes_sel)
            & layouts_df["类型"].isin(types_sel)
        ]["物品"].unique().tolist()
        items_sel = st.multiselect(
            "物品（不选 = 全部）",
            sorted(items_pool),
            default=[],
            key="hm_items",
        )

        st.header("③ 显示设置")
        mode = st.radio(
            "热力图模式",
            ["格子覆盖频率", "左上角出现频率"],
            index=0,
            key="hm_mode",
            help="格子覆盖：物品占据的每个格子都 +1；左上角：只在物品左上角 +1",
        )
        normalize = st.checkbox(
            "归一化为出现概率", value=False, key="hm_norm",
            help="按每个格子的「可见局数」归一化，跨不同尺寸的局更公平",
        )
        log_scale = st.checkbox("对数颜色刻度", value=False, key="hm_log")
        only_nonzero = st.checkbox("仅显示出现过的格子", value=False, key="hm_nonzero")
        show_grid = st.checkbox("显示格子边界", value=True, key="hm_grid")

    sel = layouts_df[
        layouts_df["颜色"].isin(colors_sel)
        & layouts_df["尺寸"].isin(sizes_sel)
        & layouts_df["类型"].isin(types_sel)
    ]
    if items_sel:
        sel = sel[sel["物品"].isin(items_sel)]

    if sel.empty:
        st.warning("当前筛选条件下无匹配记录。")
        return

    # 网格范围用「场次 + 箱型」的全量布局，避免切换颜色/尺寸/物品筛选时坐标系跳变
    max_x = int((layouts_df["x"] + layouts_df["宽"]).max())
    max_y = int((layouts_df["y"] + layouts_df["高"]).max())
    if max_x <= 0 or max_y <= 0:
        st.warning("网格尺寸异常。")
        return

    # 归一化分母：每个格子在多少局的实际布局中"存在"
    # 必须基于全量 layouts_df（场次 + 箱型筛选），不能基于 sel，否则分母退化成
    # 每局选中物品自身的包围盒，导致归一化后只有物品附近有颜色。
    round_visible = {}
    for (fw, rn), g in layouts_df.groupby(["文件", "局号"]):
        round_visible[(fw, rn)] = (
            int((g["x"] + g["宽"]).max()),
            int((g["y"] + g["高"]).max()),
        )
    n_rounds_total = len(round_visible)

    # 记录本次筛选真正命中的局数（用于指标卡）
    sel_rounds_total = int(sel[["文件", "局号"]].drop_duplicates().shape[0])

    counts = np.zeros((max_y, max_x), dtype=np.int64)
    visible = np.zeros((max_y, max_x), dtype=np.int64)
    for (fw, rn), (rx, ry) in round_visible.items():
        visible[:ry, :rx] += 1

    if mode == "格子覆盖频率":
        for _, r in sel.iterrows():
            x0, y0 = int(r["x"]), int(r["y"])
            w, h = int(r["宽"]), int(r["高"])
            for i in range(w):
                xi = x0 + i
                if not (0 <= xi < max_x):
                    continue
                for j in range(h):
                    yj = y0 + j
                    if 0 <= yj < max_y:
                        counts[yj, xi] += 1
    else:
        for _, r in sel.iterrows():
            x0, y0 = int(r["x"]), int(r["y"])
            if 0 <= x0 < max_x and 0 <= y0 < max_y:
                counts[y0, x0] += 1

    if normalize:
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(visible > 0, counts / np.maximum(visible, 1), 0.0)
        colorbar_title = "出现概率"
        hover_val = "显示概率: %{customdata[2]:.4%}"
    else:
        z = counts.astype(float)
        colorbar_title = "出现次数"
        hover_val = "显示值: %{customdata[2]:.0f}"

    z_plot = z.copy()
    if log_scale:
        z_plot = np.log1p(z_plot)
    if only_nonzero:
        z_plot = np.where(counts > 0, z_plot, np.nan)

    custom = np.stack([counts, visible, z], axis=-1)

    fig = go.Figure(data=go.Heatmap(
        z=z_plot,
        x=list(range(max_x)),
        y=list(range(max_y)),
        colorscale="YlOrRd",
        xgap=1 if show_grid else 0,
        ygap=1 if show_grid else 0,
        colorbar=dict(title=colorbar_title),
        customdata=custom,
        hovertemplate=(
            "坐标: (%{x}, %{y})<br>"
            "出现次数: %{customdata[0]:.0f}<br>"
            "可见局数: %{customdata[1]:.0f}<br>"
            + hover_val +
            "<extra></extra>"
        ),
    ))
    fig.update_yaxes(autorange="reversed", dtick=1, scaleanchor="x", scaleratio=1)
    fig.update_xaxes(dtick=1)
    fig.update_layout(
        height=max(420, int(max_y * 28) + 100),
        margin=dict(l=50, r=20, t=30, b=50),
        plot_bgcolor="white",
    )

    st.subheader(f"🔥 物品分布热力图 ｜ {mode}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("记录条数", f"{len(sel):,}")
    c2.metric("命中局数 / 全部局数", f"{sel_rounds_total:,} / {n_rounds_total:,}")
    c3.metric("涉及物品种类", f"{sel['物品'].nunique():,}")
    c4.metric("网格尺寸", f"{max_x} × {max_y}")

    caption_parts = [f"场次：{field}", f"模式：{mode}"]
    if len(colors_sel) < len(all_colors):
        caption_parts.append(f"颜色：{'、'.join(colors_sel)}")
    if len(sizes_sel) < len(all_sizes):
        caption_parts.append(f"尺寸：{'、'.join(sizes_sel)}")
    if len(types_sel) < len(all_types):
        caption_parts.append(f"类型：{'、'.join(types_sel)}")
    if items_sel:
        shown = "、".join(items_sel[:3])
        if len(items_sel) > 3:
            shown += f" 等 {len(items_sel)} 项"
        caption_parts.append(f"物品：{shown}")
    st.caption(" ｜ ".join(caption_parts))

    st.plotly_chart(fig, use_container_width=True)

    if log_scale:
        st.caption("颜色刻度为 log1p 变换，hover 中「显示值」为变换前的数值。")
    if normalize:
        st.caption(
            "归一化说明：每个格子的颜色 = 该格子上「选中物品」的出现次数 ÷ 该格子"
            "在多少局的实际布局中「存在」。分母按全量布局数据统计（与当前颜色/尺寸/"
            "类型/物品筛选无关），分母为 0 的格子（任何局都够不到的格子）显示为 0。"
        )
    if normalize and len(set(round_visible.values())) > 1:
        st.caption(
            "⚠️ 当前所选局之间网格尺寸不一致，归一化会把「物品数量少、箱子小」的局"
            "与「物品数量多、箱子大」的局拉平，这是设计目的。"
        )

    df_out = pd.DataFrame(
        counts,
        index=[f"y={y}" for y in range(max_y)],
        columns=[f"x={x}" for x in range(max_x)],
    )
    st.download_button(
        "⬇️ 下载次数矩阵 CSV",
        df_out.to_csv().encode("utf-8-sig"),
        file_name=f"heatmap_{field}_{mode}.csv",
        mime="text/csv",
    )



# ---------- 每局件数分布 ----------
def render_round_count(discovered, items_df):
    from plotly.subplots import make_subplots
    import math

    with st.sidebar:
        st.header("① 场次")
        field = st.radio(
            "选择场次", FIELD_ORDER + [COMBINED_LABEL], index=0, key="rc_field"
        )

    if field == COMBINED_LABEL:
        files = tuple(str(p) for f in FIELD_ORDER for p in discovered[f])
    else:
        files = tuple(str(p) for p in discovered[field])

    layouts_df, rounds_df = load_layouts(field, files)
    if layouts_df.empty or rounds_df.empty:
        st.warning(
            "该场次没有带完整 `物品布局` 的记录，无法统计每局件数。"
        )
        return

    layouts_df = layouts_df.copy()

    with st.sidebar:
        st.header("② 筛选条件")
        box_options = sorted(layouts_df["箱型"].dropna().astype(str).unique().tolist())
        box_sel = st.multiselect("箱型", box_options, default=box_options, key="rc_box")

        colors_in_data = [c for c in COLOR_ORDER if c in layouts_df["颜色"].unique()]
        extra = sorted([c for c in layouts_df["颜色"].unique() if c not in COLOR_ORDER])
        all_colors = colors_in_data + extra
        color_sel = st.multiselect("颜色", all_colors, default=all_colors, key="rc_color")

        st.header("③ 显示设置")
        chart_mode = st.radio(
            "图表模式",
            ["多色分组对比", "分面（每色一小图）"],
            index=0, key="rc_chart_mode",
        )
        if chart_mode == "多色分组对比":
            barmode = st.radio(
                "柱状模式", ["group", "stack", "overlay"], index=0, key="rc_barmode"
            )
        else:
            barmode = "group"
        include_zero = st.checkbox(
            "包含0件（该颜色该局未出现）", value=True, key="rc_zero",
            help="关掉后 X 轴只显示件数>=1 的点；0 件局仍计入总局数",
        )
        max_items = st.slider(
            "X轴最大件数", 5, 100, 30, step=5, key="rc_maxx",
            help="超过此件数的记录不显示在图中（但保留在表里）",
        )

    if not color_sel:
        st.warning("请至少选择一种颜色。")
        return
    if not box_sel:
        st.warning("请至少选择一种箱型。")
        return

    rounds_filtered = rounds_df[rounds_df["箱型"].isin(box_sel)].copy()
    layouts_filtered = layouts_df[
        layouts_df["箱型"].isin(box_sel) & layouts_df["颜色"].isin(color_sel)
    ].copy()

    if rounds_filtered.empty:
        st.warning("当前筛选条件下无局数据。")
        return

    all_rounds = rounds_filtered[["文件", "局号", "箱型"]].drop_duplicates()
    n_rounds = len(all_rounds)

    pivot = (
        layouts_filtered.groupby(["文件", "局号", "颜色"]).size().unstack(fill_value=0)
    )
    for c in color_sel:
        if c not in pivot.columns:
            pivot[c] = 0
    ordered_cols = (
        [c for c in COLOR_ORDER if c in color_sel]
        + [c for c in color_sel if c not in COLOR_ORDER]
    )
    full_index = pd.MultiIndex.from_frame(all_rounds[["文件", "局号"]])
    pivot = pivot.reindex(full_index, fill_value=0)
    pivot = pivot[ordered_cols]

    active_colors = [c for c in ordered_cols if int(pivot[c].sum()) > 0]
    inactive_colors = [c for c in ordered_cols if int(pivot[c].sum()) == 0]

    hist_rows = []
    for color in active_colors:
        vc = pivot[color].value_counts().sort_index()
        for cnt, times in vc.items():
            if not include_zero and int(cnt) == 0:
                continue
            hist_rows.append({
                "颜色": color,
                "每局件数": int(cnt),
                "次数（局数）": int(times),
            })
    hist_df = pd.DataFrame(hist_rows)

    if active_colors:
        total_items = int(pivot[active_colors].sum().sum())
        total_rounds_has = int((pivot[active_colors].sum(axis=1) > 0).sum())
    else:
        total_items = 0
        total_rounds_has = 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("涉及局数", f"{n_rounds:,}")
    c2.metric("至少出1件的局数", f"{total_rounds_has:,}")
    c3.metric("选中物品总件数", f"{total_items:,}")
    c4.metric("平均每局件数", f"{(total_items / n_rounds if n_rounds else 0):.2f}")

    if inactive_colors:
        st.caption(f"ℹ️ 以下颜色在所选数据中从未出现，已跳过：{'、'.join(inactive_colors)}")

    if active_colors:
        per_color_avg = " ｜ ".join(
            f"{c}: {pivot[c].sum() / n_rounds:.2f}" for c in active_colors
        )
        st.caption("各颜色每局平均件数：" + per_color_avg)

    if hist_df.empty:
        st.warning("当前筛选下没有任何件数记录。")
        return

    if chart_mode == "多色分组对比":
        plot_df = hist_df[hist_df["每局件数"] <= max_items]
        fig = px.bar(
            plot_df, x="每局件数", y="次数（局数）", color="颜色",
            color_discrete_map=COLOR_COLORS, barmode=barmode,
            title=f"每局件数分布 ｜ {n_rounds} 局",
        )
        fig.update_layout(
            height=540,
            xaxis=dict(dtick=1),
            legend_title_text="颜色",
            margin=dict(l=40, r=20, t=60, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        n_cols = min(4, len(active_colors))
        n_rows = math.ceil(len(active_colors) / n_cols)
        fig = make_subplots(
            rows=n_rows, cols=n_cols,
            subplot_titles=active_colors,
            shared_xaxes=False, shared_yaxes=False,
        )
        for idx, color in enumerate(active_colors):
            r = idx // n_cols + 1
            cc = idx % n_cols + 1
            sub = hist_df[(hist_df["颜色"] == color) & (hist_df["每局件数"] <= max_items)]
            fig.add_trace(
                go.Bar(
                    x=sub["每局件数"], y=sub["次数（局数）"],
                    marker_color=COLOR_COLORS.get(color, "#888888"),
                    name=color, showlegend=False,
                    hovertemplate=(
                        f"{color}<br>件数: %{{x}}<br>次数: %{{y}}<extra></extra>"
                    ),
                ),
                row=r, col=cc,
            )
        fig.update_layout(
            height=280 * n_rows + 80,
            title_text="每局件数分布（分面）",
            margin=dict(l=40, r=20, t=60, b=40),
        )
        fig.update_xaxes(dtick=1)
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("查看完整 件数×次数 矩阵（不受X轴最大值限制）"):
        mat = hist_df.pivot_table(
            index="每局件数", columns="颜色", values="次数（局数）", fill_value=0
        )
        mat = mat[[c for c in ordered_cols if c in mat.columns]]
        st.dataframe(mat, use_container_width=True)
        st.download_button(
            "⬇️ 下载矩阵 CSV",
            mat.to_csv().encode("utf-8-sig"),
            file_name=f"round_count_{field}.csv",
            mime="text/csv",
        )

    # ========== 闪耀之心统计 ==========
    st.divider()
    st.subheader("✨ 闪耀之心统计")

    shine_raw = rounds_filtered["闪耀之心"].fillna("").astype(str).str.strip()
    has_shine_mask = ~shine_raw.isin(["", "无", "无。"])
    n_shine = int(has_shine_mask.sum())
    n_all = len(rounds_filtered)
    rate = (n_shine / n_all) if n_all else 0.0

    s1, s2, s3 = st.columns(3)
    s1.metric("有闪耀之心局数", f"{n_shine:,} / {n_all:,}")
    s2.metric("闪耀之心出现率", f"{rate:.2%}")
    s3.metric("平均间隔", f"约每 {n_all / n_shine:.1f} 局 1 次" if n_shine else "—")

    box_rows = []
    for box, g in rounds_filtered.groupby("箱型"):
        raw = g["闪耀之心"].fillna("").astype(str).str.strip()
        has = ~raw.isin(["", "无", "无。"])
        n = int(has.sum())
        total = len(g)
        box_rows.append({
            "箱型": box,
            "局数": total,
            "有闪耀之心局数": n,
            "出现率": (n / total) if total else 0.0,
        })
    box_stat = pd.DataFrame(box_rows)
    if not box_stat.empty:
        st.markdown("**按箱子类型**")
        box_disp = box_stat.copy()
        box_disp["出现率"] = box_disp["出现率"].map(lambda x: f"{x:.2%}")
        st.dataframe(box_disp, use_container_width=True, hide_index=True)

        fig_box = px.bar(
            box_stat, x="箱型", y="出现率",
            text=box_stat["出现率"].map(lambda x: f"{x:.1%}"),
            title="各箱型闪耀之心出现率",
            color="箱型",
        )
        fig_box.update_layout(height=360, showlegend=False)
        fig_box.update_yaxes(tickformat=".1%")
        st.plotly_chart(fig_box, use_container_width=True)

    shine_vals = shine_raw[has_shine_mask]
    if not shine_vals.empty:
        st.markdown("**闪耀之心内容分布**")
        vc = shine_vals.value_counts().reset_index()
        vc.columns = ["闪耀之心", "出现局数"]
        vc["占比"] = (vc["出现局数"] / n_shine).map(lambda x: f"{x:.2%}")
        st.dataframe(vc, use_container_width=True, hide_index=True)

    if n_shine > 0 and active_colors:
        st.markdown("**有 / 无闪耀之心 的局里，各颜色平均每局件数**")
        shine_keys = list(zip(
            rounds_filtered[has_shine_mask]["文件"],
            rounds_filtered[has_shine_mask]["局号"],
        ))
        no_shine_keys = list(zip(
            rounds_filtered[~has_shine_mask]["文件"],
            rounds_filtered[~has_shine_mask]["局号"],
        ))

        def _avg(keys):
            if not keys:
                return {c: 0.0 for c in active_colors}
            sub = pivot[pivot.index.isin(keys)]
            if sub.empty:
                return {c: 0.0 for c in active_colors}
            return sub[active_colors].mean().to_dict()

        avg_with = _avg(shine_keys)
        avg_without = _avg(no_shine_keys)

        cmp_rows = []
        for c in active_colors:
            cmp_rows.append({
                "颜色": c,
                "有闪耀之心 平均件数": round(avg_with.get(c, 0), 3),
                "无闪耀之心 平均件数": round(avg_without.get(c, 0), 3),
                "差值": round(avg_with.get(c, 0) - avg_without.get(c, 0), 3),
            })
        st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)

        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(
            x=active_colors,
            y=[avg_with.get(c, 0) for c in active_colors],
            name="有闪耀之心", marker_color="#ffb300",
            marker_line=dict(color="#222", width=1),
        ))
        fig_cmp.add_trace(go.Bar(
            x=active_colors,
            y=[avg_without.get(c, 0) for c in active_colors],
            name="无闪耀之心", marker_color="#9e9e9e",
            marker_line=dict(color="#222", width=1),
        ))
        fig_cmp.update_layout(
            barmode="group", height=400,
            title="有 / 无闪耀之心 ｜ 各颜色平均每局件数",
            yaxis_title="平均每局件数",
            margin=dict(l=40, r=20, t=60, b=40),
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

    st.caption(
        "闪耀之心从 `闪耀之心：...` 行提取；值为空或为「无」视为无闪耀之心。一局最多一条闪耀之心记录。"
    )



# ---------- 每局格数分布 ----------
def render_round_cells(discovered, items_df):
    from plotly.subplots import make_subplots
    import math

    with st.sidebar:
        st.header("① 场次")
        field = st.radio(
            "选择场次", FIELD_ORDER + [COMBINED_LABEL], index=0, key="rg_field"
        )

    if field == COMBINED_LABEL:
        files = tuple(str(p) for f in FIELD_ORDER for p in discovered[f])
    else:
        files = tuple(str(p) for p in discovered[field])

    layouts_df, rounds_df = load_layouts(field, files)
    if layouts_df.empty or rounds_df.empty:
        st.warning("该场次没有带完整 `物品布局` 的记录，无法统计每局格数。")
        return

    layouts_df = layouts_df.copy()
    layouts_df["面积"] = layouts_df["宽"].astype(int) * layouts_df["高"].astype(int)

    with st.sidebar:
        st.header("② 筛选条件")
        box_options = sorted(layouts_df["箱型"].dropna().astype(str).unique().tolist())
        box_sel = st.multiselect("箱型", box_options, default=box_options, key="rg_box")

        colors_in_data = [c for c in COLOR_ORDER if c in layouts_df["颜色"].unique()]
        extra = sorted([c for c in layouts_df["颜色"].unique() if c not in COLOR_ORDER])
        all_colors = colors_in_data + extra
        color_sel = st.multiselect("颜色", all_colors, default=all_colors, key="rg_color")

        st.header("③ 显示设置")
        stat_mode = st.radio(
            "统计方式",
            ["按颜色分开", "全部颜色合计", "按尺寸分类"],
            index=0, key="rg_stat_mode",
            help="按颜色分开：每色单独统计占格数；全部颜色合计：每局所有颜色加总；"
                 "按尺寸分类：按 1x1 / 1x2 / 2x2… 分别统计",
        )
        chart_mode = st.radio(
            "图表模式",
            ["分组柱状", "分面（每类一小图）"],
            index=0, key="rg_chart_mode",
        )
        if chart_mode == "分组柱状":
            barmode = st.radio(
                "柱状模式", ["group", "stack", "overlay"], index=0, key="rg_barmode"
            )
        else:
            barmode = "group"
        max_cells = st.slider(
            "X轴最大格数", 5, 200, 60, step=5, key="rg_maxx",
            help="超过此格数的记录不显示在图中（但保留在矩阵表里）",
        )

    if not box_sel:
        st.warning("请至少选择一种箱型。")
        return

    rounds_filtered = rounds_df[rounds_df["箱型"].isin(box_sel)].copy()
    layouts_filtered = layouts_df[layouts_df["箱型"].isin(box_sel)].copy()

    if rounds_filtered.empty:
        st.warning("当前筛选条件下无局数据。")
        return

    all_rounds = rounds_filtered[["文件", "局号", "箱型"]].drop_duplicates()
    n_rounds = len(all_rounds)
    full_index = pd.MultiIndex.from_frame(all_rounds[["文件", "局号"]])

    if stat_mode == "按颜色分开":
        if not color_sel:
            st.warning("请至少选择一种颜色。")
            return
        sub = layouts_filtered[layouts_filtered["颜色"].isin(color_sel)]
        pivot = (
            sub.groupby(["文件", "局号", "颜色"])["面积"].sum().unstack(fill_value=0)
        )
        for c in color_sel:
            if c not in pivot.columns:
                pivot[c] = 0
        ordered_cols = (
            [c for c in COLOR_ORDER if c in color_sel]
            + [c for c in color_sel if c not in COLOR_ORDER]
        )
        pivot = pivot.reindex(full_index, fill_value=0)
        pivot = pivot[ordered_cols]
        color_map = COLOR_COLORS
        unit_label = "每色每局占格数"
    elif stat_mode == "全部颜色合计":
        if not color_sel:
            st.warning("请至少选择一种颜色。")
            return
        sub = layouts_filtered[layouts_filtered["颜色"].isin(color_sel)]
        pivot = sub.groupby(["文件", "局号"])["面积"].sum().to_frame("总占格")
        pivot = pivot.reindex(full_index, fill_value=0)
        ordered_cols = ["总占格"]
        color_map = {"总占格": "#2196f3"}
        unit_label = "每局总占格数"
    else:
        sub = layouts_filtered.copy()
        if color_sel:
            sub = sub[sub["颜色"].isin(color_sel)]
        sub["尺寸"] = sub["宽"].astype(str) + "x" + sub["高"].astype(str)
        pivot = sub.groupby(["文件", "局号", "尺寸"])["面积"].sum().unstack(fill_value=0)
        if len(pivot.columns) == 0:
            st.warning("按尺寸分类时无数据。")
            return
        size_cols = sorted(
            pivot.columns.tolist(),
            key=lambda s: (int(s.split("x")[0]), int(s.split("x")[1])),
        )
        pivot = pivot.reindex(full_index, fill_value=0)
        for c in size_cols:
            if c not in pivot.columns:
                pivot[c] = 0
        pivot = pivot[size_cols]
        ordered_cols = size_cols
        _palette = ["#e0e0e0", "#4caf50", "#2196f3", "#9c27b0",
                    "#ffb300", "#f44336", "#ff69b4", "#607d8b"]
        color_map = {c: _palette[i % len(_palette)] for i, c in enumerate(size_cols)}
        unit_label = "每局每尺寸占格数"

    active_cols = [c for c in ordered_cols if int(pivot[c].sum()) > 0]
    inactive_cols = [c for c in ordered_cols if int(pivot[c].sum()) == 0]

    total_cells = int(pivot[active_cols].sum().sum()) if active_cols else 0
    rounds_has_cells = (
        int((pivot[active_cols].sum(axis=1) > 0).sum()) if active_cols else 0
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("涉及局数", f"{n_rounds:,}")
    c2.metric("至少占 1 格的局数", f"{rounds_has_cells:,}")
    c3.metric("选中物品总占格数", f"{total_cells:,}")
    c4.metric("平均每局占格数", f"{(total_cells / n_rounds if n_rounds else 0):.2f}")

    if inactive_cols:
        st.caption(f"ℹ️ 以下分类在所选数据中从未出现，已跳过：{'、'.join(inactive_cols)}")

    if active_cols:
        per_col_avg = " ｜ ".join(
            f"{c}: {pivot[c].sum() / n_rounds:.2f}" for c in active_cols
        )
        st.caption("各类别每局平均占格数：" + per_col_avg)

    hist_rows = []
    for col in active_cols:
        vc = pivot[col].value_counts().sort_index()
        for cnt, times in vc.items():
            hist_rows.append({
                "分类": col,
                "每局格数": int(cnt),
                "次数（局数）": int(times),
            })
    hist_df = pd.DataFrame(hist_rows)

    if hist_df.empty:
        st.warning("当前筛选下没有任何格数记录。")
        return

    st.subheader(f"🔥 {unit_label} 分布 ｜ {n_rounds} 局")
    if chart_mode == "分组柱状":
        plot_df = hist_df[hist_df["每局格数"] <= max_cells]
        fig = px.bar(
            plot_df, x="每局格数", y="次数（局数）", color="分类",
            color_discrete_map=color_map, barmode=barmode,
            title=f"X 轴上限 {max_cells} 格",
        )
        fig.update_layout(
            height=540,
            xaxis=dict(dtick=1),
            legend_title_text="分类",
            margin=dict(l=40, r=20, t=60, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        n_cols_plot = min(4, len(active_cols))
        n_rows_plot = math.ceil(len(active_cols) / n_cols_plot)
        fig = make_subplots(
            rows=n_rows_plot, cols=n_cols_plot,
            subplot_titles=active_cols,
            shared_xaxes=False, shared_yaxes=False,
        )
        for idx, col in enumerate(active_cols):
            r = idx // n_cols_plot + 1
            cc = idx % n_cols_plot + 1
            sub = hist_df[(hist_df["分类"] == col) & (hist_df["每局格数"] <= max_cells)]
            fig.add_trace(
                go.Bar(
                    x=sub["每局格数"], y=sub["次数（局数）"],
                    marker_color=color_map.get(col, "#888888"),
                    name=col, showlegend=False,
                    hovertemplate=(
                        f"{col}<br>格数: %{{x}}<br>次数: %{{y}}<extra></extra>"
                    ),
                ),
                row=r, col=cc,
            )
        fig.update_layout(
            height=280 * n_rows_plot + 80,
            title_text=f"{unit_label} 分布（分面）",
            margin=dict(l=40, r=20, t=60, b=40),
        )
        fig.update_xaxes(dtick=1)
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("查看完整 格数×次数 矩阵（不受 X 轴上限限制）"):
        mat = hist_df.pivot_table(
            index="每局格数", columns="分类", values="次数（局数）", fill_value=0
        )
        mat = mat[[c for c in ordered_cols if c in mat.columns]]
        st.dataframe(mat, use_container_width=True)
        st.download_button(
            "⬇️ 下载矩阵 CSV",
            mat.to_csv().encode("utf-8-sig"),
            file_name=f"round_cells_{field}.csv",
            mime="text/csv",
        )

    if stat_mode == "全部颜色合计":
        st.divider()
        st.subheader("📦 每局占格数 ÷ 箱子总格数 = 箱子利用率")
        box_size = rounds_filtered[["文件", "局号", "总格数"]].drop_duplicates(
            ["文件", "局号"]
        )
        merged = pivot.join(box_size.set_index(["文件", "局号"]), how="left")
        merged["总格数"] = merged["总格数"].fillna(0).astype(int)
        merged["利用率"] = merged.apply(
            lambda r: (r["总占格"] / r["总格数"]) if r["总格数"] > 0 else 0.0, axis=1
        )
        util = merged["利用率"]
        u1, u2, u3 = st.columns(3)
        u1.metric("平均利用率", f"{util.mean() if len(util) else 0:.2%}")
        u2.metric("最高利用率", f"{util.max() if len(util) else 0:.2%}")
        u3.metric("最低利用率", f"{util.min() if len(util) else 0:.2%}")
        fig_util = px.histogram(
            merged, x="利用率", nbins=30,
            title="每局箱子利用率分布（占格数 ÷ 总格数）",
            color_discrete_sequence=["#2196f3"],
        )
        fig_util.update_layout(height=360, xaxis_tickformat=".0%")
        st.plotly_chart(fig_util, use_container_width=True)

        st.caption(
            "「箱子总格数」取自 `总格数：...` 行；每局占格数按该局所有选中物品的"
            "宽×高之和计算。若总格数为空则该局利用率按 0 计。"
        )




VERSION_RE = re.compile(r"[vV](\d+(?:\.\d+)*)", re.IGNORECASE)
VERSION_UNKNOWN = "（未标版本）"


def _parse_version_from_name(name):
    m = VERSION_RE.search(name)
    return m.group(1) if m else None


def _version_key(v):
    try:
        return tuple(int(x) for x in str(v).split("."))
    except Exception:
        return (0,)


@st.cache_data(show_spinner=False)
def discover_version_files():
    result = {}
    if not BASE_DIR.exists():
        return result
    for p in sorted(BASE_DIR.glob("*.txt")):
        v = _parse_version_from_name(p.name)
        v_label = f"v{v}" if v else VERSION_UNKNOWN
        result.setdefault(v_label, []).append(p)
    return result


def load_records_by_version(version_label, file_paths_tuple):
    rows_all = []
    meta = {"total_rounds": 0, "with_layout": 0, "with_stock": 0,
            "files": [], "missing": []}
    for fp in file_paths_tuple:
        path = Path(fp)
        if not path.exists():
            meta["missing"].append(path.name)
            continue
        meta["files"].append(path.name)
        field_name = "未知场次"
        for f, kw in FIELD_KEYWORDS.items():
            if kw in path.name:
                field_name = f
                break
        rows, t, l, s = _parse_one_file(path, field_name)
        meta["total_rounds"] += t
        meta["with_layout"] += l
        meta["with_stock"] += s
        rows_all.extend(rows)
    df = pd.DataFrame(rows_all)
    if not df.empty:
        df["版本"] = version_label
    return df, meta


def render_version_compare(discovered, items_df):
    version_files = discover_version_files()
    if not version_files:
        st.warning("未找到任何 .txt 记录文件。请把文件名带上 v1.5 / v1.4 版本号。")
        return

    version_labels = sorted(
        [v for v in version_files.keys() if v != VERSION_UNKNOWN],
        key=_version_key,
    )
    if VERSION_UNKNOWN in version_files:
        version_labels.append(VERSION_UNKNOWN)

    with st.sidebar:
        st.header("🅰 基础版本（A）")
        ver_a = st.selectbox("版本A", version_labels, index=0, key="vc_ver_a")
        st.caption(f"🅰 {ver_a}：{len(version_files[ver_a])} 个文件")

        st.header("🅱 对照版本（B）")
        default_b = 1 if len(version_labels) > 1 else 0
        ver_b = st.selectbox("版本B", version_labels, index=default_b, key="vc_ver_b")
        st.caption(f"🅱 {ver_b}：{len(version_files[ver_b])} 个文件")

        if ver_a == ver_b:
            st.warning("A 和 B 是同一个版本，对比结果无意义。")

        st.header("③ 范围")
        field_filter = st.selectbox(
            "场次", ["全部场次"] + FIELD_ORDER, index=0, key="vc_field",
        )

        st.header("④ 显示设置")
        y_metric = st.selectbox(
            "Y 轴指标", ["概率", "每局均件", "出现次数"], index=0, key="vc_y",
        )
        sort_by = st.selectbox(
            "排序依据", ["按A值", "按B值", "按变化量 Δ", "按 |Δ|"],
            index=0, key="vc_sort",
        )
        descending = st.checkbox("降序", value=True, key="vc_desc")
        top_n = st.slider("最多展示 Top N", 10, 400, 100, step=10, key="vc_topn")

    records_a, meta_a = load_records_by_version(
        ver_a, tuple(str(p) for p in version_files[ver_a])
    )
    records_b, meta_b = load_records_by_version(
        ver_b, tuple(str(p) for p in version_files[ver_b])
    )

    if field_filter != "全部场次":
        if not records_a.empty:
            records_a = records_a[records_a["场次"] == field_filter].copy()
        if not records_b.empty:
            records_b = records_b[records_b["场次"] == field_filter].copy()

    if records_a.empty and records_b.empty:
        st.warning("A、B 在当前场次筛选下都无记录。")
        return

    def _box_options_v(df):
        if df.empty:
            return ["全部"]
        boxes = sorted([b for b in df["箱型"].dropna().unique() if b])
        if "未知" in boxes:
            boxes.remove("未知")
            boxes.append("未知")
        return ["全部"] + boxes

    def _color_options_v(df):
        if df.empty:
            return ["全部"]
        cs = list(df["颜色"].dropna().unique())
        ordered = [c for c in COLOR_ORDER if c in cs]
        extra = sorted([c for c in cs if c not in COLOR_ORDER])
        return ["全部"] + ordered + extra

    with st.sidebar:
        st.header("⑤ 筛选")
        box_a = st.selectbox("A 箱型", _box_options_v(records_a), index=0, key="vc_box_a")
        color_a = st.selectbox("A 颜色", _color_options_v(records_a), index=0, key="vc_color_a")
        box_b = st.selectbox("B 箱型", _box_options_v(records_b), index=0, key="vc_box_b")
        color_b = st.selectbox("B 颜色", _color_options_v(records_b), index=0, key="vc_color_b")

    agg_a, info_a = build_agg(records_a, items_df, box_a, color_a, True)
    agg_b, info_b = build_agg(records_b, items_df, box_b, color_b, True)

    merged = pd.merge(
        agg_a[["颜色", "物品名称", "类型", "价格", "宽", "高", "面积",
               "出现次数", "概率", "每局均件"]],
        agg_b[["颜色", "物品名称", "出现次数", "概率", "每局均件"]],
        on=["颜色", "物品名称"], how="outer", suffixes=("_A", "_B"),
    )
    merged["类型"] = merged["类型"].fillna("（清单未收录）")
    merged["价格"] = merged["价格"].fillna(0).astype(int)
    merged["宽"] = merged["宽"].fillna(1).astype(int)
    merged["高"] = merged["高"].fillna(1).astype(int)
    merged["面积"] = merged["面积"].fillna(1).astype(int)
    for c in ["出现次数_A", "出现次数_B", "概率_A", "概率_B",
              "每局均件_A", "每局均件_B"]:
        merged[c] = merged[c].fillna(0)

    if y_metric == "概率":
        va, vb = "概率_A", "概率_B"
    elif y_metric == "每局均件":
        va, vb = "每局均件_A", "每局均件_B"
    else:
        va, vb = "出现次数_A", "出现次数_B"

    merged["val_A"] = merged[va].astype(float)
    merged["val_B"] = merged[vb].astype(float)
    merged["delta"] = merged["val_B"] - merged["val_A"]
    merged["delta_pct"] = merged.apply(
        lambda r: (r["delta"] / r["val_A"]) if r["val_A"] > 0 else None, axis=1
    )

    name_counts = merged["物品名称"].value_counts()
    merged["显示名"] = merged.apply(
        lambda r: r["物品名称"] if name_counts.get(r["物品名称"], 0) == 1
        else f'{r["物品名称"]}（{r["颜色"]}）',
        axis=1,
    )

    if sort_by == "按A值":
        merged = merged.sort_values("val_A", ascending=not descending)
    elif sort_by == "按B值":
        merged = merged.sort_values("val_B", ascending=not descending)
    elif sort_by == "按变化量 Δ":
        merged = merged.sort_values("delta", ascending=not descending)
    elif sort_by == "按 |Δ|":
        merged["abs_delta"] = merged["delta"].abs()
        merged = merged.sort_values("abs_delta", ascending=not descending)
    merged = merged.reset_index(drop=True)

    st.subheader(f"🧬 跨版本对比：{ver_a} → {ver_b}")

    n_files_a = len(version_files[ver_a])
    n_files_b = len(version_files[ver_b])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{ver_a} 文件数", f"{n_files_a}")
    c2.metric(f"{ver_b} 文件数", f"{n_files_b}")
    c3.metric(f"{ver_a} 局数", f"{meta_a['total_rounds']:,}")
    c4.metric(f"{ver_b} 局数", f"{meta_b['total_rounds']:,}")

    st.caption(
        f"🅰 **{ver_a}** ｜ 箱型 {box_a} ｜ 颜色 {color_a} ｜ "
        f"物品件数 {info_a['total']:,} ｜ 局数 {info_a['rounds']:,}"
    )
    st.caption(
        f"🅱 **{ver_b}** ｜ 箱型 {box_b} ｜ 颜色 {color_b} ｜ "
        f"物品件数 {info_b['total']:,} ｜ 局数 {info_b['rounds']:,}"
    )

    with st.expander("查看各版本使用的文件"):
        st.markdown(f"**{ver_a}**（{n_files_a} 个）：")
        for p in version_files[ver_a]:
            st.write(f"• {p.name}")
        st.markdown(f"**{ver_b}**（{n_files_b} 个）：")
        for p in version_files[ver_b]:
            st.write(f"• {p.name}")

    plot_df = merged.head(top_n).copy()
    if plot_df.empty:
        st.warning("当前筛选下无物品可对比。")
        return

    st.markdown(f"### 📊 {ver_a} vs {ver_b} 叠加直方图 ｜ Y轴：{y_metric}")
    st.caption("深色条 = A 版本，半透明条 = B 版本；浅色超出 = 增长，黑色斜纹段 = 缩短。")

    colors_list = [COLOR_COLORS.get(c, "#888888") for c in plot_df["颜色"]]
    custom = plot_df[[
        "颜色", "物品名称", "val_A", "val_B", "delta", "delta_pct", "价格", "类型"
    ]].values

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=plot_df["显示名"], x=plot_df["val_A"], orientation="h",
        name=f"{ver_a} (A)",
        marker=dict(color=colors_list, line=dict(width=0)),
        customdata=custom,
        hovertemplate=(
            "物品: %{customdata[1]}（%{customdata[0]}）<br>"
            "A值: %{x}<br>B值: %{customdata[3]}<br>"
            "Δ(B-A): %{customdata[4]}<br>Δ%: %{customdata[5]}<br>"
            "价格: %{customdata[6]} ｜ 类型: %{customdata[7]}<extra></extra>"
        ),
    ))
    fig.add_trace(go.Bar(
        y=plot_df["显示名"], x=plot_df["val_B"], orientation="h",
        name=f"{ver_b} (B)",
        marker=dict(color=colors_list, opacity=0.45, line=dict(width=0)),
        customdata=custom,
        hovertemplate=(
            "物品: %{customdata[1]}（%{customdata[0]}）<br>"
            "A值: %{customdata[2]}<br>B值: %{x}<br>"
            "Δ(B-A): %{customdata[4]}<br>Δ%: %{customdata[5]}<br>"
            "价格: %{customdata[6]} ｜ 类型: %{customdata[7]}<extra></extra>"
        ),
    ))
    shrink = plot_df[plot_df["delta"] < 0]
    if not shrink.empty:
        shrink_custom = shrink[[
            "颜色", "物品名称", "val_A", "val_B", "delta", "delta_pct", "价格", "类型"
        ]].values
        fig.add_trace(go.Bar(
            y=shrink["显示名"], x=(shrink["val_A"] - shrink["val_B"]).tolist(),
            base=shrink["val_B"].tolist(), orientation="h",
            name="缩短量（A−B）",
            marker=dict(
                color="#1a1a1a",
                pattern=dict(shape="/", fgcolor="#ffffff", size=4),
                line=dict(width=0),
            ),
            customdata=shrink_custom,
            hovertemplate=(
                "物品: %{customdata[1]}（%{customdata[0]}）<br>"
                "A值: %{customdata[2]}<br>B值: %{customdata[3]}<br>"
                "缩短量(A-B): %{x}<br>Δ%: %{customdata[5]}<extra></extra>"
            ),
        ))
    fig.update_layout(
        barmode="overlay",
        yaxis=dict(autorange="reversed", tickfont=dict(size=10)),
        height=max(420, len(plot_df) * 22 + 160),
        margin=dict(l=10, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    if y_metric == "概率":
        fig.update_layout(xaxis_tickformat=".2%")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"### 📈 变化量 Δ（{ver_b} − {ver_a}）")
    delta_df = plot_df.copy()
    delta_df["方向"] = delta_df["delta"].map(
        lambda x: "增长" if x > 0 else ("缩短" if x < 0 else "不变")
    )
    delta_df["颜色标识"] = delta_df["方向"].map(
        {"增长": "#4caf50", "缩短": "#f44336", "不变": "#9e9e9e"}
    )
    fig_delta = go.Figure(go.Bar(
        y=delta_df["显示名"], x=delta_df["delta"], orientation="h",
        marker=dict(color=delta_df["颜色标识"].tolist()),
        customdata=delta_df[["val_A", "val_B", "delta_pct", "颜色", "物品名称"]].values,
        hovertemplate=(
            "物品: %{customdata[4]}（%{customdata[3]}）<br>"
            "A: %{customdata[0]}<br>B: %{customdata[1]}<br>"
            "Δ: %{x}<br>Δ%: %{customdata[2]}<extra></extra>"
        ),
    ))
    fig_delta.update_layout(
        yaxis=dict(autorange="reversed", tickfont=dict(size=10)),
        height=max(420, len(delta_df) * 20 + 160),
        margin=dict(l=10, r=20, t=50, b=20),
        showlegend=False,
    )
    if y_metric == "概率":
        fig_delta.update_layout(xaxis_tickformat=".2%")
    st.plotly_chart(fig_delta, use_container_width=True)

    with st.expander("查看完整对比表"):
        show = merged.copy()
        if y_metric == "概率":
            show["A值"] = show["val_A"].map(lambda x: f"{x:.4%}")
            show["B值"] = show["val_B"].map(lambda x: f"{x:.4%}")
            show["Δ"] = show["delta"].map(lambda x: f"{x:+.4%}")
        else:
            fmt = (lambda x: f"{x:.3f}") if y_metric == "每局均件" else (lambda x: f"{int(x)}")
            fmt_d = (lambda x: f"{x:+.3f}") if y_metric == "每局均件" else (lambda x: f"{int(x):+d}")
            show["A值"] = show["val_A"].map(fmt)
            show["B值"] = show["val_B"].map(fmt)
            show["Δ"] = show["delta"].map(fmt_d)
        show["Δ%"] = show["delta_pct"].map(
            lambda x: "—" if pd.isna(x) else f"{x:+.2%}"
        )
        show["方向"] = show["delta"].map(
            lambda x: "增长" if x > 0 else ("缩短" if x < 0 else "不变")
        )
        st.dataframe(
            show[["颜色", "物品名称", "类型", "价格",
                  "出现次数_A", "出现次数_B", "概率_A", "概率_B",
                  "每局均件_A", "每局均件_B", "A值", "B值", "Δ", "Δ%", "方向"]],
            use_container_width=True, hide_index=True,
        )

    with st.expander("版本识别说明"):
        st.markdown(
            "**版本号识别规则**：文件名中匹配 `v1.5` / `V2.0` / `v1` 形式（不区分大小写），"
            "提取为版本标签。\n\n"
            "- `海贝场_v1.5.txt` → 版本 `v1.5`\n"
            "- `珊瑚场_V1.4.txt` → 版本 `v1.4`\n"
            "- `真珠场.txt`（无版本号）→ `（未标版本）`\n\n"
            "**版本号按数字排序**：v2.10 > v2.9 > v2.0 > v1.5 > v1.4。"
        )
    if ver_a == ver_b:
        st.info("💡 A 和 B 是同一个版本，请选择不同版本以获得有意义的对比。")


# ---------- 主入口 ----------
def render():
    st.set_page_config(page_title="游戏物品生成概率可视化", layout="wide")
    st.title("🎲 游戏物品生成概率可视化")
    st.caption("单组分析、两组叠加对比、单局布局还原。")

    items_path = find_items_file()
    if items_path is None:
        st.error("未找到物品清单（items.xlsx 或文件名含 items / 物品 的 xlsx），请与 app.py 同目录。")
        st.stop()
    items_df = load_items(str(items_path))
    if items_df.empty:
        st.error(f"物品清单读取失败：{items_path.name}")
        st.stop()

    discovered = discover_record_files()

    with st.sidebar:
        st.header("分析模式")
        mode = st.radio(
            "模式",
            ["单组分析", "两组对比", "跨版本对比", "单局布局还原", "分布热力图", "每局件数分布", "每局格数分布"],
            index=0,
        )

        if mode == "单组分析":
            st.header("① 场次")
            field_choice = st.radio("选择等级", FIELD_ORDER + [COMBINED_LABEL], index=0)
            if field_choice == COMBINED_LABEL:
                for f in FIELD_ORDER:
                    ps = discovered[f]
                    st.caption(f"{f}：{len(ps)} 个文件" if ps else f"{f}：⚠️ 未找到")
            else:
                ps = discovered[field_choice]
                if ps:
                    st.caption(f"匹配 {len(ps)} 个文件：")
                    for p in ps:
                        st.caption(f"• {p.name}")
                else:
                    st.caption("⚠️ 未找到包含该关键词的 txt 文件")
        elif mode == "单局布局还原":
            st.header("① 场次")
            field_layout = st.radio(
                "选择等级", FIELD_ORDER + [COMBINED_LABEL], index=0, key="layout_field"
            )
            if field_layout == COMBINED_LABEL:
                for f in FIELD_ORDER:
                    ps = discovered[f]
                    st.caption(f"{f}：{len(ps)} 个文件" if ps else f"{f}：⚠️ 未找到")
            else:
                ps = discovered[field_layout]
                if ps:
                    st.caption(f"匹配 {len(ps)} 个文件：")
                    for p in ps:
                        st.caption(f"• {p.name}")
                else:
                    st.caption("⚠️ 未找到包含该关键词的 txt 文件")

        if st.button("🔄 清空缓存并刷新"):
            st.cache_data.clear()
            st.rerun()

    if mode == "单组分析":
        if field_choice == COMBINED_LABEL:
            records, meta = load_records(
                COMBINED_LABEL,
                tuple([str(p) for f in FIELD_ORDER for p in discovered[f]]),
            )
        else:
            records, meta = load_records(
                field_choice, tuple([str(p) for p in discovered[field_choice]])
            )
        if records.empty:
            st.warning(
                "当前场次未找到记录文件或解析为空。请确认：\n"
                "- 至少有一个 `.txt` 文件与 `app.py` 同目录；\n"
                "- 文件名包含「海贝场 / 珊瑚场 / 真珠场」对应关键词。"
            )
            st.stop()
        render_single(records, meta, items_df)

    elif mode == "两组对比":
        render_compare(discovered, items_df)
    elif mode == "跨版本对比":
        render_version_compare(discovered, items_df)

    elif mode == "分布热力图":
        render_heatmap(discovered, items_df)

    elif mode == "每局件数分布":
        render_round_count(discovered, items_df)

    elif mode == "每局格数分布":
        render_round_cells(discovered, items_df)

    else:
        if field_layout == COMBINED_LABEL:
            files = tuple(str(p) for f in FIELD_ORDER for p in discovered[f])
            label = COMBINED_LABEL
        else:
            files = tuple(str(p) for p in discovered[field_layout])
            label = field_layout
        render_layout(label, files, items_df)


if __name__ == "__main__":
    render()