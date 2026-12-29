# -*- coding: utf-8 -*-
"""信贷逾期预测 · Streamlit 单笔实时预测 Demo。

运行方式（在仓库根目录）：
    streamlit run app.py

设计要点：
1. 模型只认识 137 个入模特征，页面只让用户填 8 个业务含义最清晰的字段；
   其余 129 个特征用训练集中位数填充（代表“普通客户”），再用 feature_list.csv
   对齐列名与顺序。
2. 模型是 LightGBM 原生分类器（非 Pipeline），本身不包含缺失值填补，
   因此进入模型前统一 fillna(0)——LightGBM 也能处理 NaN，这里只是兜底。
3. 阈值取 D7 的“均衡”口径 0.15：概率 ≥ 0.15 判为高风险（拒贷），否则通过；
   风险等级 A/B/C/D 用验证集分位数阈值划分，颜色只代表相对风险，不代表真实违约率。
4. 所有路径都基于本文件所在目录，换工作目录也能跑；加载/预测失败会在页面上报错。
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# 0. 路径与常量
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

# 用户指定的模型路径优先；同时兼容项目里真实保存的文件名（同一对象）
MODEL_CANDIDATES = [
    BASE_DIR / "models" / "lgbm_credit_model.pkl",
    BASE_DIR / "models" / "final_model_full.joblib",
    BASE_DIR / "models" / "final_model.joblib",
    BASE_DIR / "models" / "lgbm_tuned.joblib",
]
FEATURE_CSV = BASE_DIR / "reports" / "tables" / "feature_list.csv"
TRAIN_CSV = BASE_DIR / "data" / "raw" / "train.csv"

# 业务阈值：与 src/config.py 保持一致（这里直接写死，避免 Streamlit 找不到包）
DECISION_THRESHOLD = 0.15          # ≥ 该概率判为高风险 / 拒贷
GRADE_THRESHOLDS = {"A": 0.527, "B": 0.353, "C": 0.123}  # 验证集分位数

# 8 个核心特征：key、业务含义、控件类型、默认值、取值上限
# 默认值来自训练集 train.csv 的中位数（缺失字段用中位数兜底）
FEATURES = [
    {
        "key": "x_188",
        "label": "近 30 天申请贷款机构数",
        "meaning": "近 30 天向多少家机构提交过贷款申请，衡量“多头借贷”程度",
        "widget": "slider", "min": 0, "max": 15, "step": 1, "default": 0,
        "hint": "0 家 = 近期没有申贷；≥3 家通常意味着资金饥渴",
    },
    {
        "key": "x_152",
        "label": "近 30 天余额不足失败还款机构数",
        "meaning": "近 30 天因余额不足导致还款失败的机构数量",
        "widget": "slider", "min": 0, "max": 6, "step": 1, "default": 0,
        "hint": "出现 1 家以上就说明现金流已经吃紧",
    },
    {
        "key": "x_139",
        "label": "近 90 天放款总笔数",
        "meaning": "近 90 天成功放款的笔数，反映借款频率",
        "widget": "slider", "min": 0, "max": 20, "step": 1, "default": 1,
        "hint": "样本中位数 1 笔，5 笔以上属于高频借款",
    },
    {
        "key": "x_142",
        "label": "近 180 天放款机构数",
        "meaning": "近 180 天在多少家机构拿到过放款",
        "widget": "slider", "min": 0, "max": 14, "step": 1, "default": 1,
        "hint": "机构数越多，融资渠道越分散、负债越难看清",
    },
    {
        "key": "x_122",
        "label": "近 6 个月有金融类交易的月份数",
        "meaning": "近 6 个月中，有金融类交易（理财、基金、保险等）的月份数量",
        "widget": "slider", "min": 0, "max": 6, "step": 1, "default": 4,
        "hint": "模型里该字段贡献最大；活跃月份多通常伴随更高的资金周转需求",
    },
    {
        "key": "x_125",
        "label": "近 6 个月金融类消费金额（元）",
        "meaning": "近 6 个月金融类消费的总金额",
        "widget": "number", "min": 0, "max": 500_000, "step": 1_000, "default": 10_644,
        "hint": "样本中位数约 1.06 万元，金额越高资金需求越旺",
    },
    {
        "key": "x_002",
        "label": "年龄（岁）",
        "meaning": "借款人年龄",
        "widget": "slider", "min": 18, "max": 70, "step": 1, "default": 31,
        "hint": "样本以 25–40 岁为主，年龄本身区分度有限",
    },
    {
        "key": "x_003",
        "label": "名下是否有房",
        "meaning": "是否有房产（0 无 / 1 有）",
        "widget": "checkbox", "default": False,
        "hint": "样本中有房客户逾期率反而略高（26.6% 对 18.2%），需谨慎解读",
    },
]

# 与特征对应的“风险方向”文案（用于结果页对照表）
DIRECTION_TEXT = {
    "x_188": "越高越危险",
    "x_152": "越高越危险",
    "x_139": "越高越危险",
    "x_142": "越高越危险",
    "x_122": "越高越危险",
    "x_125": "越高越危险",
    "x_002": "年龄偏小略危险",
    "x_003": "有房反而略危险",
}


# ---------------------------------------------------------------------------
# 1. 数据加载（带缓存，避免每次交互都读盘）
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="正在加载模型…")
def load_model():
    """按候选顺序找模型文件，返回 (模型对象, 实际路径)。

    不在这里吞异常：让 main() 统一 try-except 并在页面上 st.error。
    """
    for path in MODEL_CANDIDATES:
        if path.exists():
            return joblib.load(path), path
    tried = "、".join(str(p) for p in MODEL_CANDIDATES)
    raise FileNotFoundError(
        f"没有找到模型文件。已尝试：{tried}\n"
        "请先运行 `python -m src.evaluate_final` 生成 models/final_model_full.joblib。"
    )


@st.cache_data(show_spinner=False)
def load_feature_list() -> list[str]:
    """读取 137 个入模特征，返回严格有序的列名列表。"""
    if not FEATURE_CSV.exists():
        raise FileNotFoundError(
            f"没有找到特征列表：{FEATURE_CSV}\n"
            "请先运行 `python -m src.features` 或从 reports/tables/ 里恢复该文件。"
        )
    df = pd.read_csv(FEATURE_CSV, encoding="utf-8-sig")
    if "特征" not in df.columns:
        raise ValueError(f"{FEATURE_CSV} 缺少“特征”列，实际列为：{list(df.columns)}")
    features = [str(x).strip() for x in df["特征"].tolist()]
    if len(features) != len(set(features)):
        raise ValueError("feature_list.csv 中存在重复特征名，请检查文件。")
    return features


@st.cache_data(show_spinner=False)
def load_reference_stats(keys: tuple[str, ...]) -> dict[str, dict[str, float]]:
    """从训练集算中位数 / 10% / 90% 分位，用于默认值和“与样本对比”。

    找不到 train.csv 时返回空字典，页面自动退回控件里的默认值。
    """
    if not TRAIN_CSV.exists():
        return {}
    df = pd.read_csv(TRAIN_CSV, usecols=list(keys))
    stats: dict[str, dict[str, float]] = {}
    for k in keys:
        s = pd.to_numeric(df[k], errors="coerce").dropna()
        if s.empty:
            continue
        stats[k] = {
            "median": float(s.median()),
            "p10": float(s.quantile(0.10)),
            "p90": float(s.quantile(0.90)),
        }
    return stats


@st.cache_data(show_spinner=False)
def load_feature_medians(feature_order: tuple[str, ...]) -> dict[str, float]:
    """137 个特征在训练集上的中位数，用作“未在页面出现的字段”的基线值。

    为什么不用 0？0 在业务上代表“完全没有该行为”，会把客户误判成
    “无任何交易/无任何借款记录”的极端样本，默认概率会虚高到 35% 左右；
    用中位数填充更接近“普通客户”，默认概率约 18%，更符合演示直觉。
    （若要严格按 0 填充，把本函数返回值改成 {} 即可。）
    """
    if not TRAIN_CSV.exists():
        return {}
    df = pd.read_csv(TRAIN_CSV, usecols=list(feature_order))
    med = df.median(numeric_only=True)
    return {k: float(v) for k, v in med.items() if pd.notna(v)}


# ---------------------------------------------------------------------------
# 2. 核心逻辑：特征对齐 + 预测
# ---------------------------------------------------------------------------
def build_input_frame(
    values: dict[str, float],
    feature_order: list[str],
    base_values: dict[str, float] | None = None,
) -> pd.DataFrame:
    """把用户输入的 8 个值扩展成模型需要的 137 维 DataFrame。

    步骤：
    1) 先按 feature_order 建一行基线值：优先用训练集中位数（base_values），
       没有中位数时退回 0（0 表示“没有该行为记录”）；
    2) 用用户输入覆盖对应列；
    3) 列顺序、列名与 feature_list.csv 完全一致，避免 LightGBM 报 feature name mismatch。
    """
    base_values = base_values or {}
    row = {name: float(base_values.get(name, 0.0)) for name in feature_order}
    for key, value in values.items():
        if key in row:
            row[key] = float(value)
    frame = pd.DataFrame([row], columns=feature_order)
    # 双保险：只保留数值列、缺失填 0（本 Demo 里不会出现缺失，但换模型时更稳）
    frame = frame.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return frame


def check_model_features(model, feature_order: list[str]) -> None:
    """校验模型训练时的特征名与 CSV 是否一致，不一致就抛出可读错误。"""
    model_features = None
    if hasattr(model, "feature_name_"):          # LightGBM
        model_features = list(model.feature_name_)
    elif hasattr(model, "feature_names_in_"):    # sklearn / Pipeline
        model_features = list(model.feature_names_in_)
    if not model_features:
        return
    missing = [c for c in model_features if c not in feature_order]
    extra = [c for c in feature_order if c not in model_features]
    if missing or extra:
        raise ValueError(
            "模型与 feature_list.csv 的特征不一致："
            f"模型缺少 {len(missing)} 个（如 {missing[:5]}），"
            f"CSV 多出 {len(extra)} 个（如 {extra[:5]}）。"
            "请确认使用的是同一版特征工程产物。"
        )


def grade_of(prob: float) -> str:
    """概率 → A/B/C/D 等级（A 最高风险）。"""
    if prob >= GRADE_THRESHOLDS["A"]:
        return "A"
    if prob >= GRADE_THRESHOLDS["B"]:
        return "B"
    if prob >= GRADE_THRESHOLDS["C"]:
        return "C"
    return "D"


def predict_one(
    model,
    values: dict[str, float],
    feature_order: list[str],
    base_values: dict[str, float] | None = None,
) -> tuple[float, pd.DataFrame]:
    """单条预测：构建特征 → 校验列 → 调 predict_proba，返回 (概率, 输入帧)。"""
    frame = build_input_frame(values, feature_order, base_values)
    check_model_features(model, feature_order)
    if not hasattr(model, "predict_proba"):
        raise TypeError("模型没有 predict_proba 方法，无法输出违约概率。")
    prob = float(model.predict_proba(frame)[0, 1])
    return prob, frame


# ---------------------------------------------------------------------------
# 3. 业务解释：根据输入值拼一段人话
# ---------------------------------------------------------------------------
def build_explanation(values: dict[str, float], prob: float, grade: str) -> str:
    """规则化解释，重点回答“为什么是这个分”。"""
    risk: list[str] = []
    safe: list[str] = []

    n_apply = int(values["x_188"])
    if n_apply >= 3:
        risk.append(f"近 30 天向 {n_apply} 家机构申请贷款，多头借贷信号明显")
    elif n_apply == 2:
        risk.append("近 30 天向 2 家机构申贷，已出现轻度多头借贷")

    n_fail = int(values["x_152"])
    if n_fail >= 1:
        risk.append(f"近 30 天有 {n_fail} 家机构因余额不足扣款失败，现金流偏紧")

    n_loan = int(values["x_139"])
    if n_loan >= 5:
        risk.append(f"近 90 天放款 {n_loan} 笔，借款频率明显偏高")

    n_org = int(values["x_142"])
    if n_org >= 5:
        risk.append(f"近 180 天在 {n_org} 家机构有放款，融资渠道分散、负债难看清")

    m_fin = int(values["x_122"])
    if m_fin <= 2:
        risk.append(f"近 6 个月仅 {m_fin} 个月有金融类交易，账户活跃度偏低、可观测行为少")
    else:
        safe.append(f"近 6 个月有 {m_fin} 个月金融类交易，账户活跃度正常")

    amount = float(values["x_125"])
    if amount >= 50_000:
        risk.append(f"近 6 个月金融类消费 {amount:,.0f} 元，处于样本高位，资金需求偏旺")
    elif amount <= 3_000:
        safe.append(f"近 6 个月金融类消费仅 {amount:,.0f} 元，资金需求平稳")

    age = int(values["x_002"])
    if age <= 28:
        risk.append(f"年龄 {age} 岁，样本中该年龄段逾期率略高")

    if int(values["x_003"]) == 1:
        risk.append("名下有房；历史数据显示有房客户逾期率反而略高（26.6% 对 18.2%），这一项不宜单独作为拒贷依据")

    if not risk and not safe:
        safe.append("各项输入都接近样本中位数，没有突出的风险或保护信号")

    decision = "拒贷" if prob >= DECISION_THRESHOLD else "通过"
    parts = []
    if risk:
        parts.append("主要风险信号：" + "；".join(risk[:3]) + "。")
    if safe:
        parts.append("相对稳健之处：" + "；".join(safe[:2]) + "。")
    parts.append(
        f"综合以上输入，模型给出逾期概率 {prob:.2%}，落在 {grade} 档，"
        f"按 {DECISION_THRESHOLD:.2f} 的阈值建议“{decision}”。"
    )
    return "".join(parts)


# ---------------------------------------------------------------------------
# 4. 页面
# ---------------------------------------------------------------------------
def render_placeholder() -> None:
    st.markdown(
        """
        <div style="border:1px dashed #c9d3e3;border-radius:14px;padding:64px 24px;
                    text-align:center;background:#f8fafc;margin-top:8px">
            <div style="font-size:44px">🧭</div>
            <div style="font-size:20px;font-weight:600;color:#334155;margin-top:8px">
                请调整左侧特征并点击「开始预测」
            </div>
            <div style="font-size:14px;color:#64748b;margin-top:8px">
                右侧将显示逾期概率、A/B/C/D 风险等级与业务解释
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result(prob: float, values: dict[str, float], stats: dict[str, dict[str, float]]) -> None:
    """结果区：大字概率 + 红绿灯 + 解释 + 输入对照表。"""
    grade = grade_of(prob)
    decision = "拒贷" if prob >= DECISION_THRESHOLD else "通过"
    colors = {"A": "#d64545", "B": "#e08e3c", "C": "#3b6fb6", "D": "#2f9e6f"}
    color = colors[grade]

    st.markdown(
        f"""
        <div style="border:1px solid #e2e8f0;border-radius:16px;padding:22px 26px;background:white">
            <div style="font-size:15px;color:#64748b">该客户逾期概率</div>
            <div style="font-size:64px;font-weight:800;line-height:1.05;color:{color}">{prob:.2%}</div>
            <div style="margin-top:10px">
                <span style="display:inline-block;padding:4px 12px;border-radius:999px;background:{color};
                             color:white;font-weight:600">{grade} 档 · {decision}</span>
                <span style="color:#64748b;font-size:13px;margin-left:8px">
                    判定阈值 {DECISION_THRESHOLD:.2f}（≥ 阈值拒贷）
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 三盏灯：红 / 黄 / 绿，只亮对应的一盏
    lights = {
        "高风险（≥0.527）": "A",
        "中高风险（0.353–0.527）": "B",
        "中等风险（0.123–0.353）": "C",
        "低风险（<0.123）": "D",
    }
    cols = st.columns(4)
    for col, (label, g) in zip(cols, lights.items()):
        active = g == grade
        col.markdown(
            f"""
            <div style="text-align:center;padding:10px 6px;border-radius:10px;
                        background:{'#f1f5f9' if not active else '#eef2ff'};
                        border:1px solid {'#c7d2fe' if active else '#e2e8f0'}">
                <div style="font-size:26px;{'opacity:1' if active else 'opacity:.35'}">
                    {'' if not active else '🔴' if g == 'A' else '🟠' if g == 'B' else '🔵' if g == 'C' else '🟢'}
                    {'' if active else '⚪'}
                </div>
                <div style="font-size:12px;color:#334155;margin-top:4px">{label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.progress(min(max(prob, 0.0), 1.0))
    st.markdown("#### 业务解释")
    st.info(build_explanation(values, prob, grade))

    st.markdown("#### 输入特征与样本对比")
    rows = []
    for f in FEATURES:
        key = f["key"]
        med = stats.get(key, {}).get("median")
        value = values[key]
        if f["widget"] == "checkbox":
            value_txt = "有房" if value else "无房"
            med_txt = "—"
        elif key == "x_125":
            value_txt = f"{value:,.0f} 元"
            med_txt = f"{med:,.0f} 元" if med is not None else "—"
        else:
            value_txt = f"{int(value)}"
            med_txt = f"{med:.0f}" if med is not None else "—"
        rows.append(
            {
                "特征": key,
                "业务含义": f["meaning"],
                "本次输入": value_txt,
                "样本中位数": med_txt,
                "风险方向": DIRECTION_TEXT.get(key, "—"),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.caption(
        "说明：概率是模型原始输出，未做校准，不能理解为真实违约率；"
        "A/B/C/D 由验证集分位数划分，颜色只表示相对风险。"
        "其余 129 个特征按训练集中位数填充，代表“普通客户”，不是真实客户的全量信息。"
    )


def main() -> None:
    st.set_page_config(
        page_title="信贷风控模型在线实时预测系统",
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        """
        <h1 style="margin-bottom:0">🏦 信贷风控模型在线实时预测系统</h1>
        <div style="color:#64748b;margin-bottom:6px">
            LightGBM · 137 维入模特征 · 阈值 {:.2f} · 单笔客户实时打分
        </div>
        """.format(DECISION_THRESHOLD),
        unsafe_allow_html=True,
    )

    left, right = st.columns([0.4, 0.6], gap="large")

    # ---------- 左侧：输入区 ----------
    with left:
        st.markdown("### ① 客户特征输入")
        st.caption("只填 8 个核心字段，其余 129 个特征自动按训练集中位数补齐。")

        values: dict[str, float] = {}
        for f in FEATURES:
            key = f["key"]
            st.markdown(f"**{f['label']}**")
            if f["widget"] == "slider":
                values[key] = float(
                    st.slider(
                        label=key,
                        min_value=f["min"],
                        max_value=f["max"],
                        value=f["default"],
                        step=f["step"],
                        key=f"in_{key}",
                        label_visibility="collapsed",
                    )
                )
            elif f["widget"] == "number":
                values[key] = float(
                    st.number_input(
                        label=key,
                        min_value=f["min"],
                        max_value=f["max"],
                        value=f["default"],
                        step=f["step"],
                        key=f"in_{key}",
                        label_visibility="collapsed",
                    )
                )
            else:  # checkbox
                values[key] = 1.0 if st.checkbox("有房", value=bool(f["default"]), key=f"in_{key}") else 0.0
            st.caption(f["hint"])

        submitted = st.button("🚀 开始预测", type="primary", width="stretch")

        with st.expander("使用说明与阈值口径"):
            st.markdown(
                """
                - 概率 ≥ **0.15** 判为高风险并建议拒贷；该阈值是在验证集上按
                  「漏判坏客户 : 误拒好客户 = 5 : 1」的成本最小化得到的。
                - **A/B/C/D** 按验证集概率分位数划分：A 前 5%、B 5–20%、C 20–50%、D 后 50%。
                - 页面只收 8 个字段；其余字段用训练集中位数填充，适合演示模型链路，
                  不适合替代真实风控系统的全字段推理。
                """
            )

    # ---------- 右侧：结果区 ----------
    with right:
        st.markdown("### ② 预测结果")
        placeholder = st.empty()

        if not submitted:
            with placeholder.container():
                render_placeholder()
            return

        # 只有点击按钮才加载模型/数据，避免页面一打开就报错
        try:
            model, model_path = load_model()
            feature_order = load_feature_list()
            stats = load_reference_stats(tuple(f["key"] for f in FEATURES))
            medians = load_feature_medians(tuple(feature_order))
            prob, _ = predict_one(model, values, feature_order, medians)
        except Exception as exc:  # noqa: BLE001 —— Demo 需要把任何错误显示给人看
            st.error(f"预测失败：{type(exc).__name__}: {exc}")
            with st.expander("查看详细报错（调试用）"):
                st.exception(exc)
            st.caption(f"已尝试的模型文件：{MODEL_CANDIDATES[0]}")
            return

        with placeholder.container():
            st.caption(f"模型：`{model_path.name}`　特征：{len(feature_order)} 维　阈值：{DECISION_THRESHOLD}")
            render_result(prob, values, stats)


if __name__ == "__main__":
    main()
