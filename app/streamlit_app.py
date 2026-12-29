# -*- coding: utf-8 -*-
"""D8 演示页面（可选加分项）：单条表单 + 批量上传。

运行（仓库根目录，先 pip install streamlit）：
    streamlit run app/streamlit_app.py

页面读取 models/final_model_full.joblib（没有则依次退到 final_model、baseline_lr），
按训练特征名对齐，表单里没填的字段按缺失值处理（树模型原生支持）。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config as C  # noqa: E402
from src.predict import default_model_path, load_model, model_features, predict_frame  # noqa: E402

st.set_page_config(page_title="信贷逾期预测 Demo", page_icon="💳", layout="wide")
st.title("银行贷款逾期预测 Demo")
_metrics_path = C.TABLE_DIR / "final_metrics.json"
try:
    _model_label = json.loads(_metrics_path.read_text(encoding="utf-8")).get("final_model", "最终模型")
except Exception:  # noqa: BLE001
    _model_label = "最终模型"
st.caption(f"{_model_label} · 原始特征 + 领域衍生特征 · 业务阈值 · 人工智能课程设计")

model_path = default_model_path()
if not model_path.exists():
    st.error(f"没找到模型文件：{model_path}\n请先在项目根目录运行 `python -m src.evaluate_final`。")
    st.stop()

model = load_model(model_path)
n_feat = len(model_features(model) or [])
st.caption(f"模型：`{model_path.name}`　｜　特征数 {n_feat}　｜　默认阈值 {C.DECISION_THRESHOLD}")

threshold = st.sidebar.slider(
    "判定阈值", 0.02, 0.90, float(C.DECISION_THRESHOLD), 0.01,
    help="阈值越低越宽松（拒贷更少、通过率更高）；默认值为验证集上期望成本最低的均衡阈值。",
)

tab1, tab2 = st.tabs(["单条预测", "批量上传"])

with tab1:
    with st.form("single"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("年龄（x_002）", 18, 80, 35)
        has_house = c2.selectbox("是否有房（x_003）", ["无/未知", "有"], index=0)
        has_car = c3.selectbox("是否有车（x_004）", ["无/未知", "有"], index=0)

        card_level = c1.selectbox("借记卡最高等级（x_027）", ["未知", "普卡", "金卡", "白金卡", "钻石卡"], index=1)
        fin_months = c2.slider("近 6 个月金融类交易月份数（x_122）", 0, 6, 6)
        fin_amount = c3.number_input("近 6 个月金融类消费金额（x_125）", 0, 500_000, 5_000, step=500)

        fin_ratio = c1.number_input("金融类消费金额均值/标准差（x_127）", 0.0, 60.0, 7.0, step=0.5)
        loan_amount = c2.number_input("最近一笔放款金额（x_131）", 0, 1_000_000, 20_000, step=1_000)
        loan_cnt_90d = c3.number_input("90 天内放款总笔数（x_139）", 0, 100, 6)

        fail_cnt = c1.number_input("30 天内余额不足失败还款机构数（x_152）", 0, 20, 1)
        apply_cnt = c2.number_input("30 天内申请贷款机构数（x_188）", 0, 30, 2)
        bank_cards = c3.number_input("全国股份制商业银行卡片数（x_035）", 0, 50, 2)

        st.caption("其余原始字段留空即可：模型按缺失值处理，领域衍生特征由已填字段逐行计算，不会报错。")
        submitted = st.form_submit_button("开始预测", type="primary")

    if submitted:
        row = {
            "x_002": age,
            "x_003": 1 if has_house == "有" else 0,
            "x_004": 1 if has_car == "有" else 0,
            "x_027": ["未知", "普卡", "金卡", "白金卡", "钻石卡"].index(card_level),
            "x_122": fin_months,
            "x_125": fin_amount,
            "x_127": fin_ratio,
            "x_131": loan_amount,
            "x_139": loan_cnt_90d,
            "x_152": fail_cnt,
            "x_188": apply_cnt,
            "x_035": bank_cards,
        }
        try:
            out = predict_frame(model, pd.DataFrame([row]), threshold=threshold)
            p = float(out.loc[0, "probability"])
            grade = out.loc[0, "risk_grade"]
            decision = out.loc[0, "decision"]

            m1, m2, m3 = st.columns(3)
            m1.metric("违约概率", f"{p:.1%}")
            m2.metric("风险等级", grade)
            m3.metric("建议", decision)
            st.progress(min(max(p, 0.0), 1.0))

            msg = {
                "A": ("error", "A 档：高风险，建议拒贷或人工复核"),
                "B": ("warning", "B 档：较高风险，建议降额或要求增信"),
                "C": ("info", "C 档：中等风险，可正常放款但控制额度"),
                "D": ("success", "D 档：低风险，可正常放款"),
            }[grade]
            getattr(st, msg[0])(msg[1])
            st.caption(f"判定阈值 {threshold:.2f}：概率 ≥ 阈值即拒贷。概率未做校准，等级是相对排序。")
        except Exception as exc:  # 演示页面不吞异常，直接显示原因
            st.error(f"预测失败：{exc}")

with tab2:
    st.write("上传 CSV（至少包含部分特征列；`user_id`/`y` 会被自动忽略），批量打分并下载。")
    file = st.file_uploader("选择 CSV 文件", type=["csv"])
    if file is not None:
        try:
            df = pd.read_csv(file)
            out = predict_frame(model, df, threshold=threshold)
            st.write(f"共 {len(out):,} 行，判定拒贷 {(out['decision'] == '拒贷').mean():.1%}")
            st.dataframe(out.head(50))
            st.download_button(
                "下载打分结果 CSV",
                out.to_csv(index=False).encode("utf-8-sig"),
                file_name="predictions.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"处理失败：{exc}")
