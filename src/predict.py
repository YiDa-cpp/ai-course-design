# -*- coding: utf-8 -*-
"""D8 预测：加载训练好的 Pipeline，对单条 / 批量数据打分并给风险等级。

用法：
    python -m src.predict --model models/baseline_lr.joblib \
        --input data/raw/sample.csv --output reports/pred.csv --threshold 0.3

输入 CSV 的列要和训练时一致（不需要标签列，有也不影响）。
"""
import argparse

import pandas as pd

from . import config as C


def risk_grade(prob):
    """概率 → 风险等级：A 最高风险，D 最低。阈值在 src/config.py 里改。"""
    if prob >= C.RISK_THRESHOLDS["A"]:
        return "A"
    if prob >= C.RISK_THRESHOLDS["B"]:
        return "B"
    if prob >= C.RISK_THRESHOLDS["C"]:
        return "C"
    return "D"


def load_model(path):
    if not path:
        raise ValueError("请用 --model 指定模型文件（.joblib）")
    import joblib  # 延迟导入：只做风险分级/冒烟测试时不需要装 joblib

    return joblib.load(path)


def predict_frame(model, df, threshold=0.5):
    """给 DataFrame 打分，返回带 probability / risk_grade / decision 的新表。"""
    # 训练时 label 和主键列都已从 X 里去掉，这里同样丢掉，避免列不匹配
    drop = [c for c in (C.TARGET_COL, C.ID_COL) if c and c in df.columns]
    X = df.drop(columns=drop)
    prob = model.predict_proba(X)[:, 1]

    out = df.copy()
    out["probability"] = prob
    out["risk_grade"] = [risk_grade(p) for p in prob]
    out["decision"] = ["拒贷" if p >= threshold else "通过" for p in prob]
    return out


def main():
    ap = argparse.ArgumentParser(description="批量预测")
    ap.add_argument("--model", required=True, help="模型路径，如 models/baseline_lr.joblib")
    ap.add_argument("--input", required=True, help="待预测 CSV")
    ap.add_argument("--output", default="reports/pred.csv", help="输出 CSV 路径")
    ap.add_argument("--threshold", type=float, default=C.DECISION_THRESHOLD,
                    help="判定阈值，默认取 src/config.py 的 DECISION_THRESHOLD（D7 阈值扫描结果）")
    args = ap.parse_args()

    C.ensure_dirs()
    model = load_model(args.model)
    df = pd.read_csv(args.input)
    out = predict_frame(model, df, threshold=args.threshold)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")

    n = len(out)
    n_reject = int((out["decision"] == "拒贷").sum())
    print(f"已预测 {n:,} 条，其中判定拒贷 {n_reject:,} 条（{n_reject / max(n, 1):.2%}）")
    print("风险等级分布：")
    print(out["risk_grade"].value_counts().sort_index().to_string())
    print(f"结果已保存：{args.output}")


if __name__ == "__main__":
    main()
