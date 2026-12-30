# -*- coding: utf-8 -*-
"""信贷逾期预测 · Streamlit 单笔实时预测 Demo。

运行方式（在仓库根目录）：
    streamlit run app.py

设计要点：
1. 模型使用「筛选后的原始特征 + 领域衍生特征」（fe_ 前缀，由 src.feature_engineering
   逐行计算，无标签依赖）。页面让用户填写 11 个业务含义最清晰的字段，其余原始特征
   用训练集中位数填充（代表“普通客户”），再自动派生领域特征，按模型输入列对齐。
2. 判定阈值与 A/B/C/D 分级阈值从 reports/tables/final_metrics.json 动态读取
   （缺失时回退到 src/config.py），避免页面数字与训练结果脱节。
3. 页面额外给出：相对“中位客户”的概率变化、单条样本的 SHAP 主要贡献特征，
   让演示不只是“一个概率数字”。
4. 所有路径都基于本文件所在目录，换工作目录也能跑；加载/预测失败会在页面上报错。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# 0. 路径与常量
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src import config as C  # noqa: E402
from src.ensemble import model_feature_names  # noqa: E402
from src.feature_engineering import DOMAIN_PREFIX, add_domain_features  # noqa: E402

# 用户指定的模型路径优先；同时兼容项目保存的文件名
MODEL_CANDIDATES = [
    BASE_DIR / "models" / "final_model_full.joblib",
    BASE_DIR / "models" / "final_model.joblib",
]
FEATURE_CSV = BASE_DIR / "reports" / "tables" / "feature_list.csv"
TRAIN_CSV = BASE_DIR / "data" / "raw" / "train.csv"
METRICS_JSON = BASE_DIR / "reports" / "tables" / "final_metrics.json"


def load_thresholds() -> tuple[float, dict[str, float]]:
    """优先读训练产物里的阈值，保证页面口径与最终评估一致。"""
    metrics = {}
    if METRICS_JSON.exists():
        try:
            metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            metrics = {}
    decision = float(metrics.get("balanced_threshold", C.DECISION_THRESHOLD))
    grades = metrics.get("risk_thresholds") or C.RISK_THRESHOLDS
    grades = {k: float(grades[k]) for k in ("A", "B", "C")}
    return decision, grades


DECISION_THRESHOLD, GRADE_THRESHOLDS = load_thresholds()


def load_model_name() -> str:
    """从最终评估结果读取模型名称，保证页面标题与报告口径一致。"""
    try:
        metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
        return str(metrics.get("final_model") or "最终模型")
    except Exception:  # noqa: BLE001
        return "最终模型"


MODEL_NAME = load_model_name()

# 核心字段：key、业务含义、控件类型、范围；默认值运行时取训练集中位数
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
        "hint": "SHAP 排名最靠前的字段；活跃月份多通常伴随更高的资金周转需求",
    },
    {
        "key": "x_127",
        "label": "近 6 个月金融类消费金额均值/标准差",
        "meaning": "金融类消费金额的均值与标准差之比；越大表示消费金额相对越稳定",
        "widget": "slider", "min": 0, "max": 60, "step": 0.5, "default": 10,
        "hint": "SHAP 排名靠前；样本中 6–12 区间逾期率偏高，而 ≥30 的高稳定客户反而偏低",
    },
    {
        "key": "x_146",
        "label": "近 180 天最小单笔放款金额（元）",
        "meaning": "近 180 天内单笔放款金额的最小值（字典口径：180天内单笔放款金额最小值）",
        "widget": "number", "min": 0, "max": 300_000, "step": 1_000, "default": 0,
        "hint": "数值越低说明存在越小额的短期周转放款，样本中逾期率越高；0 表示未记录",
    },
    {
        "key": "x_125",
        "label": "近 6 个月金融类消费金额（元）",
        "meaning": "近 6 个月金融类消费的总金额",
        "widget": "number", "min": 0, "max": 500_000, "step": 1_000, "default": 10_644,
        "hint": "样本中位数约 1.06 万元，金额越高资金需求越旺",
    },
    {
        "key": "x_035",
        "label": "全国股份制商业银行卡片数",
        "meaning": "在全国性股份制商业银行持有的卡片数量（多头授信信号）",
        "widget": "slider", "min": 0, "max": 10, "step": 1, "default": 1,
        "hint": "单变量与逾期关系很弱，模型会结合其他字段综合判断",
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
    "x_188": "越高越危险", "x_152": "越高越危险", "x_139": "越高越危险", "x_142": "越高越危险",
    "x_122": "越高越危险", "x_127": "中段偏高、极高反而偏低", "x_146": "越低越危险",
    "x_125": "越高越危险", "x_035": "基本无单调关系", "x_002": "年龄偏小略危险",
    "x_003": "有房反而略危险",
}

# 常见模型特征的中文短名（用于 SHAP 贡献展示，未列出的显示特征名）
FEATURE_LABELS = {
    "x_122": "金融类交易月份数", "x_127": "金融消费金额均值/标准差", "x_146": "180天最小单笔放款金额",
    "x_125": "6个月金融类消费金额", "x_140": "90天最大放款金额", "x_142": "180天放款机构数",
    "x_139": "90天放款笔数", "x_188": "30天申请机构数", "x_152": "余额不足失败机构数",
    "x_035": "股份制银行卡片数", "x_047": "交易金额均值/标准差", "x_141": "90天最小放款金额",
    "x_148": "最近一笔失败还款金额", "x_002": "年龄", "x_003": "有房", "x_044": "交易笔数均值/标准差",
    "x_046": "近6月交易金额均值", "x_020": "借记卡数量", "x_021": "贷记卡数量",
    "fe_tx_amt_per_cnt": "平均单笔交易金额", "fe_tx_amt_per_month": "月均交易金额",
    "fe_apply_per_org_180": "180天每家机构申请笔数", "fe_apply_cnt_ratio_180_90": "180天/90天申请笔数比",
    "fe_loan_amt_ratio_180_90": "180天/90天放款金额比", "fe_cards_total": "卡片总数",
    "fe_bank_card_conc": "银行卡集中度", "fe_finance_share": "金融类消费占比",
    "fe_loan_amt_per_cnt_180": "180天平均单笔放款", "fe_apply_per_org_90": "90天每家机构申请笔数",
    "fe_apply_succ_cnt_rate_180": "180天申请成功率", "fe_repay_fail_rate_180": "180天还款失败率",
}


# ---------------------------------------------------------------------------
# 1. 数据加载（带缓存，避免每次交互都读盘）
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="正在加载模型…")
def load_model():
    """按候选顺序找模型文件，返回 (模型对象, 实际路径)。"""
    for path in MODEL_CANDIDATES:
        if path.exists():
            try:
                return joblib.load(path), path
            except Exception:  # noqa: BLE001 —— 旧/损坏模型文件直接跳过
                continue
    tried = "、".join(str(p) for p in MODEL_CANDIDATES)
    raise FileNotFoundError(
        f"没有找到模型文件。已尝试：{tried}\n"
        "请先运行 `python -m src.evaluate_final` 生成 models/final_model_full.joblib。"
    )


@st.cache_data(show_spinner=False)
def load_feature_list() -> list[str]:
    """读取入模特征（含领域衍生特征），返回严格有序的列名列表。"""
    if not FEATURE_CSV.exists():
        raise FileNotFoundError(
            f"没有找到特征列表：{FEATURE_CSV}\n"
            "请先运行 `python -m src.compare_models` 生成该文件。"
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
    """从训练集算中位数 / 10% / 90% 分位，用于默认值和“与样本对比”。"""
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
def load_raw_medians() -> dict[str, float]:
    """训练集上全部原始 x_ 字段的中位数：构建“中位客户”基线，也用于派生领域特征。"""
    if not TRAIN_CSV.exists():
        return {}
    df = pd.read_csv(TRAIN_CSV)
    x_cols = [c for c in df.columns if c.startswith("x_")]
    med = df[x_cols].median(numeric_only=True)
    return {k: float(v) for k, v in med.items() if pd.notna(v)}


# ---------------------------------------------------------------------------
# 2. 核心逻辑：特征对齐 + 预测
# ---------------------------------------------------------------------------
def build_input_frame(
    values: dict[str, float],
    feature_order: list[str],
    base_values: dict[str, float] | None = None,
) -> pd.DataFrame:
    """把用户输入扩展成模型需要的完整特征 DataFrame。

    步骤：1) 用训练集中位数构造全部原始字段的“中位客户”；2) 用用户输入覆盖；
    3) 若模型含领域特征（fe_ 前缀），逐行派生；4) 按 feature_order 对齐列。
    """
    base_values = base_values or {}
    raw_cols = list(base_values.keys()) or [c for c in feature_order if not c.startswith(DOMAIN_PREFIX)]
    row = {c: float(base_values.get(c, 0.0)) for c in raw_cols}
    for c in feature_order:
        if not c.startswith(DOMAIN_PREFIX) and c not in row:
            row[c] = 0.0
    for key, value in values.items():
        row[key] = float(value)
    frame = pd.DataFrame([row])
    if any(c.startswith(DOMAIN_PREFIX) for c in feature_order):
        frame = add_domain_features(frame)
    frame = frame.reindex(columns=feature_order)
    return frame.apply(pd.to_numeric, errors="coerce")


def check_model_features(model, feature_order: list[str]) -> None:
    """校验模型训练时的特征名与 CSV 是否一致，不一致就抛出可读错误。"""
    model_features = model_feature_names(model)
    if not model_features:
        return
    model_features = list(model_features)
    if model_features == list(feature_order):
        return
    missing = [c for c in model_features if c not in feature_order]
    extra = [c for c in feature_order if c not in model_features]
    raise ValueError(
        "模型与 feature_list.csv 的特征不一致："
        f"模型缺少 {len(missing)} 个（如 {missing[:5]}），"
        f"CSV 多出 {len(extra)} 个（如 {extra[:5]}）。"
        "请确认使用的是同一版特征工程产物。"
    )


def grade_of(prob: float, grades: dict[str, float] | None = None) -> str:
    """概率 → A/B/C/D 等级（A 最高风险）。"""
    g = grades or GRADE_THRESHOLDS
    if prob >= g["A"]:
        return "A"
    if prob >= g["B"]:
        return "B"
    if prob >= g["C"]:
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


def tree_member(model):
    """从最终模型中取出一个树模型成员，用于单条 SHAP 解释。"""
    if hasattr(model, "models_") and model.models_:
        return model.models_[0]
    if hasattr(model, "named_estimators_"):
        return next(iter(model.named_estimators_.values()), None)
    return model


@st.cache_resource(show_spinner=False)
def load_explainer(_model, model_key: str = ""):
    """为单条 SHAP 解释缓存 TreeExplainer；失败返回 None（页面自动跳过解释块）。

    模型对象（XGBoost）不可哈希，参数名加下划线让 Streamlit 不参与哈希；
    用模型文件名 + 修改时间作为缓存键，换模型后会自动重建解释器。
    """
    try:
        import shap

        member = tree_member(_model)
        if member is None:
            return None
        return shap.TreeExplainer(member)
    except Exception:  # noqa: BLE001
        return None


def single_shap(
    model,
    frame: pd.DataFrame,
    feature_order: list[str],
    top_n: int = 6,
    model_key: str = "",
) -> list[dict]:
    """返回单条样本贡献最大的 top_n 个特征及贡献方向（log-odds）。"""
    explainer = load_explainer(model, model_key)
    if explainer is None:
        return []
    try:
        sv = explainer.shap_values(frame)
        if isinstance(sv, list):
            sv = sv[1]
        values = np.asarray(sv, dtype=float)
        if values.ndim == 3:
            values = values[0, :, -1]
        elif values.ndim == 2:
            values = values[0]
        values = values.reshape(-1)
    except Exception:  # noqa: BLE001
        return []
    ser = pd.Series(values, index=feature_order[: len(values)])
    ser = ser.reindex(feature_order).fillna(0.0)
    top = ser.reindex(ser.abs().sort_values(ascending=False).index).head(top_n)
    return [
        {
            "feature": k,
            "label": FEATURE_LABELS.get(k, k),
            "value": float(frame.iloc[0][k]) if k in frame.columns else float("nan"),
            "shap": float(v),
        }
        for k, v in top.items()
    ]


# ---------------------------------------------------------------------------
# 3. 业务解释：根据输入值拼一段人话
# ---------------------------------------------------------------------------
def build_explanation(values: dict[str, float], prob: float, grade: str) -> str:
    """规则化解释，重点回答“为什么是这个分”。"""
    risk: list[str] = []
    safe: list[str] = []

    n_apply = int(values.get("x_188", 0))
    if n_apply >= 3:
        risk.append(f"近 30 天向 {n_apply} 家机构申请贷款，多头借贷信号明显")
    elif n_apply == 2:
        risk.append("近 30 天向 2 家机构申贷，已出现轻度多头借贷")

    n_fail = int(values.get("x_152", 0))
    if n_fail >= 1:
        risk.append(f"近 30 天有 {n_fail} 家机构因余额不足扣款失败，现金流偏紧")

    n_loan = int(values.get("x_139", 0))
    if n_loan >= 5:
        risk.append(f"近 90 天放款 {n_loan} 笔，借款频率明显偏高")

    n_org = int(values.get("x_142", 0))
    if n_org >= 5:
        risk.append(f"近 180 天在 {n_org} 家机构有放款，融资渠道分散、负债难看清")

    m_fin = int(values.get("x_122", 0))
    if m_fin >= 4:
        risk.append(f"近 6 个月有 {m_fin} 个月金融类交易，金融消费活跃、资金周转需求偏强")
    elif m_fin >= 1:
        safe.append(f"近 6 个月有 {m_fin} 个月金融类交易，账户活跃度正常")

    ratio = float(values.get("x_127", 0))
    if 6 <= ratio < 12:
        risk.append(f"金融类消费金额均值/标准差为 {ratio:.1f}，处于样本中段偏高区间")
    elif ratio >= 30:
        safe.append(f"金融类消费金额均值/标准差为 {ratio:.1f}，金额相对稳定，样本中逾期率反而偏低")

    min_loan = float(values.get("x_146", 0))
    if 0 < min_loan <= 3_000:
        risk.append(f"近 180 天存在小额短期放款（最小单笔 {min_loan:,.0f} 元），样本中逾期率较高")
    elif min_loan >= 10_000:
        safe.append(f"近 180 天最小单笔放款 {min_loan:,.0f} 元，单笔金额较大、样本中逾期率反而较低")

    amount = float(values.get("x_125", 0))
    if amount >= 50_000:
        risk.append(f"近 6 个月金融类消费 {amount:,.0f} 元，处于样本高位，资金需求偏旺")
    elif amount <= 3_000:
        safe.append(f"近 6 个月金融类消费仅 {amount:,.0f} 元，资金需求平稳")

    n_cards = int(values.get("x_035", 0))
    if n_cards >= 3:
        safe.append(f"持有 {n_cards} 张股份制银行卡片；该项单变量与逾期关联较弱")

    age = int(values.get("x_002", 31))
    if age <= 28:
        risk.append(f"年龄 {age} 岁，样本中该年龄段逾期率略高")

    if int(values.get("x_003", 0)) == 1:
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
                右侧将显示逾期概率、A/B/C/D 风险等级、SHAP 主要贡献与业务解释
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result(
    prob: float,
    values: dict[str, float],
    stats: dict[str, dict[str, float]],
    base_prob: float | None = None,
    contrib: list[dict] | None = None,
) -> None:
    """结果区：大字概率 + 等级灯 + 相对中位客户变化 + SHAP 贡献 + 解释 + 对照表。"""
    grade = grade_of(prob)
    decision = "拒贷" if prob >= DECISION_THRESHOLD else "通过"
    colors = {"A": "#d64545", "B": "#e08e3c", "C": "#3b6fb6", "D": "#2f9e6f"}
    color = colors[grade]

    delta_html = ""
    if base_prob is not None:
        d = prob - base_prob
        sign = "+" if d >= 0 else ""
        delta_html = (
            f'<span style="color:#64748b;font-size:13px;margin-left:8px">'
            f"相对“中位客户”基线 {base_prob:.2%}：{sign}{d * 100:.2f} 个百分点</span>"
        )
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
                {delta_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    lights = {
        f"高风险（≥{GRADE_THRESHOLDS['A']:.3f}）": "A",
        f"中高风险（{GRADE_THRESHOLDS['B']:.3f}–{GRADE_THRESHOLDS['A']:.3f}）": "B",
        f"中等风险（{GRADE_THRESHOLDS['C']:.3f}–{GRADE_THRESHOLDS['B']:.3f}）": "C",
        f"低风险（<{GRADE_THRESHOLDS['C']:.3f}）": "D",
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

    if contrib:
        st.markdown("#### 模型为什么这么判（SHAP 主要贡献）")
        rows = []
        for c in contrib:
            rows.append(
                {
                    "特征": c["label"],
                    "本次取值": f"{c['value']:,.2f}" if pd.notna(c["value"]) else "缺失",
                    "推高/拉低风险": "推高" if c["shap"] >= 0 else "拉低",
                    "贡献（log-odds）": round(c["shap"], 3),
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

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
        elif key in ("x_125", "x_146"):
            value_txt = f"{value:,.0f} 元"
            med_txt = f"{med:,.0f} 元" if med is not None else "—"
        elif key == "x_127":
            value_txt = f"{value:.1f}"
            med_txt = f"{med:.1f}" if med is not None else "—"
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

    n_shown = len(FEATURES)
    st.caption(
        "说明：概率是模型原始输出，未做概率校准，不能理解为真实违约率；"
        "A/B/C/D 由验证集分位数划分，颜色只表示相对风险。"
        f"页面只填 {n_shown} 个字段，其余原始特征按训练集中位数填充（代表“普通客户”），"
        "领域特征由这些原始字段逐行派生，因此演示结果与全量真实数据推理会有差异。"
    )


def main() -> None:
    st.set_page_config(
        page_title="信贷风控模型在线实时预测系统",
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        f"""
        <h1 style="margin-bottom:0">🏦 信贷风控模型在线实时预测系统</h1>
        <div style="color:#64748b;margin-bottom:6px">
            {MODEL_NAME} · 原始特征 + 领域衍生特征 · 判定阈值 {DECISION_THRESHOLD:.2f} · 单笔客户实时打分
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([0.4, 0.6], gap="large")

    # ---------- 左侧：输入区 ----------
    with left:
        st.markdown("### ① 客户特征输入")
        st.caption("只填下面这些核心字段，其余原始特征自动按训练集中位数补齐，再派生领域特征。")

        stats = load_reference_stats(tuple(f["key"] for f in FEATURES))
        values: dict[str, float] = {}
        for f in FEATURES:
            key = f["key"]
            med = stats.get(key, {}).get("median")
            if f["widget"] == "checkbox":
                default = bool(f["default"])
            elif med is not None:
                default = float(med)
                if f["step"] and float(f["step"]).is_integer():
                    default = float(round(default))
                else:
                    default = float(round(default / f["step"]) * f["step"])
                default = float(min(max(default, f["min"]), f["max"]))
            else:
                default = float(f["default"])
            st.markdown(f"**{f['label']}**")
            if f["widget"] in ("slider", "number"):
                # Streamlit 1.68 要求 min/max/value/step 类型严格一致：
                # 步长为整数时统一用 int，否则统一用 float（如 x_127 的 0.5 步长）
                integral = (
                    float(f["step"]).is_integer()
                    and float(f["min"]).is_integer()
                    and float(f["max"]).is_integer()
                )
                if integral:
                    min_v = int(f["min"])
                    max_v = int(f["max"])
                    val_v = int(round(default))
                    step_v = int(round(f["step"]))
                else:
                    min_v = float(f["min"])
                    max_v = float(f["max"])
                    val_v = float(default)
                    step_v = float(f["step"])
                widget = st.slider if f["widget"] == "slider" else st.number_input
                values[key] = float(
                    widget(
                        label=key,
                        min_value=min_v,
                        max_value=max_v,
                        value=val_v,
                        step=step_v,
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
                f"""
                - 概率 ≥ **{DECISION_THRESHOLD:.2f}** 判为高风险并建议拒贷；该阈值是在验证集上按
                  「漏判坏客户 : 误拒好客户 = 5 : 1」的成本最小化得到的。
                - **A/B/C/D** 按验证集概率分位数划分：A 前 5%、B 5–20%、C 20–50%、D 后 50%；
                  当前等级阈值为 A ≥ {GRADE_THRESHOLDS['A']:.3f}、B ≥ {GRADE_THRESHOLDS['B']:.3f}、
                  C ≥ {GRADE_THRESHOLDS['C']:.3f}。
                - 页面只收 {len(FEATURES)} 个字段；其余原始字段用训练集中位数填充，适合演示模型链路，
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
            medians = load_raw_medians()
            prob, frame = predict_one(model, values, feature_order, medians)
            base_prob = float(model.predict_proba(build_input_frame({}, feature_order, medians))[0, 1])
            model_key = f"{model_path.name}:{int(model_path.stat().st_mtime)}"
            contrib = single_shap(model, frame, feature_order, model_key=model_key)
        except Exception as exc:  # noqa: BLE001 —— Demo 需要把任何错误显示给人看
            st.error(f"预测失败：{type(exc).__name__}: {exc}")
            with st.expander("查看详细报错（调试用）"):
                st.exception(exc)
            st.caption(f"已尝试的模型文件：{MODEL_CANDIDATES[0]}")
            return

        with placeholder.container():
            st.caption(
                f"模型：`{model_path.name}`　特征：{len(feature_order)} 维（含领域衍生）"
                f"　阈值：{DECISION_THRESHOLD:.2f}"
            )
            render_result(prob, values, stats, base_prob=base_prob, contrib=contrib)


if __name__ == "__main__":
    main()
