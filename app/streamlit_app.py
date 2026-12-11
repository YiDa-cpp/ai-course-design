# -*- coding: utf-8 -*-
"""可选加分项：Streamlit 演示页面（D8）。

运行（先 pip install streamlit）：
    streamlit run app/streamlit_app.py

页面功能：
    1. 单条表单：填写关键字段 → 输出违约概率、风险等级、拒贷/通过；
    2. 批量上传 CSV → 下载打分结果。
"""
import sys
from pathlib import Path

# 让 streamlit 起在仓库根目录时也能 import src
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config as C  # noqa: E402
from src.predict import load_model, predict_frame  # noqa: E402

st.set_page_config(page_title="信贷逾期预测 Demo", page_icon="💳", layout="wide")
st.title("银行贷款逾期预测 Demo")
st.caption("LightGBM + 业务阈值 · 课程设计演示")

model_path = C.MODEL_DIR / "baseline_lr.joblib"
if not model_path.exists():
    st.warning(f"没找到模型文件：{model_path}\n请先运行 `python -m src.train` 训练基线。")
    st.stop()

model = load_model(model_path)

tab1, tab2 = st.tabs(["单条预测", "批量上传"])

with tab1:
    with st.form("single"):
        # TODO(D8)：把下面换成你数据里真正用到的关键字段。
        # 示例字段（按你的数据集修改）：
        # age = st.number_input("年龄", 18, 100, 35)
        # income = st.number_input("月收入", 0, 1_000_000, 8000)
        st.info("TODO：把表单字段替换为你的数据集字段，再调用 predict_frame。")
        submitted = st.form_submit_button("预测")

    if submitted:
        st.write("示例：请补全字段后调用 predict_frame(model, pd.DataFrame([row]))")

with tab2:
    file = st.file_uploader("上传待预测 CSV（列名需与训练数据一致）", type=["csv"])
    threshold = st.slider("判定阈值", 0.05, 0.95, 0.30, 0.01)
    if file is not None:
        df = pd.read_csv(file)
        out = predict_frame(model, df, threshold=threshold)
        st.dataframe(out.head(50))
        st.download_button(
            "下载打分结果 CSV",
            out.to_csv(index=False).encode("utf-8-sig"),
            file_name="predictions.csv",
            mime="text/csv",
        )
