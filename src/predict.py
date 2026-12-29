# -*- coding: utf-8 -*-
"""D8 预测：加载训练好的模型，对单条 / 批量数据打分并给风险等级。

用法（仓库根目录）：
    python -m src.predict                       # 默认用 models/final_model_full.joblib
    python -m src.predict --input data/raw/train.csv --output reports/pred.csv
    python -m src.predict --model models/final_model.joblib --input data/raw/train.csv \
        --threshold 0.15

输入 CSV 不需要和训练集列完全一致：模型会按训练特征名对齐，缺失字段按缺失值处理，
多余的列（含 user_id、y）自动忽略。
"""
import argparse
from pathlib import Path

import pandas as pd

from . import config as C
from .feature_engineering import DOMAIN_PREFIX, add_domain_features
from .ensemble import model_feature_names

DEFAULT_MODELS = ("final_model_full.joblib", "final_model.joblib", "baseline_lr.joblib")


def risk_grade(prob):
    """概率 → 风险等级：A 最高风险，D 最低。阈值在 src/config.py 里改。"""
    if prob >= C.RISK_THRESHOLDS["A"]:
        return "A"
    if prob >= C.RISK_THRESHOLDS["B"]:
        return "B"
    if prob >= C.RISK_THRESHOLDS["C"]:
        return "C"
    return "D"


def default_model_path():
    """按优先级找默认模型文件。"""
    for name in DEFAULT_MODELS:
        p = C.MODEL_DIR / name
        if p.exists():
            return p
    return C.MODEL_DIR / DEFAULT_MODELS[0]


def load_model(path=None):
    if path is None:
        path = default_model_path()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"没找到模型文件：{path}\n请先运行 `python -m src.evaluate_final` 或 `python -m src.train`。"
        )
    import joblib  # 延迟导入：只做风险分级/冒烟测试时不需要装 joblib

    return joblib.load(path)


def model_features(model):
    """取训练时的特征列：LightGBM 用 feature_name_，sklearn 用 feature_names_in_，Pipeline 看最后一步。"""
    if hasattr(model, "feature_name_"):
        return list(model.feature_name_)
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    if hasattr(model, "steps") and model.steps:
        return model_features(model.steps[-1][1])
    return model_feature_names(model)


def predict_frame(model, df, threshold=None):
    """给 DataFrame 打分，返回带 probability / risk_grade / decision 的新表。

    若模型使用领域衍生特征（fe_ 前缀），先按原始字段自动计算衍生特征；
    特征按模型训练时的列名对齐，输入缺少的字段补 NaN（LightGBM 原生支持缺失）。
    """
    threshold = C.DECISION_THRESHOLD if threshold is None else float(threshold)

    drop = [c for c in (C.TARGET_COL, C.ID_COL) if c and c in df.columns]
    X = df.drop(columns=drop, errors="ignore")

    feats = model_features(model)
    missing = []
    if feats:
        need_domain = any(c.startswith(DOMAIN_PREFIX) for c in feats) or any(
            c.startswith(DOMAIN_PREFIX) for c in X.columns
        )
        if need_domain:
            X = add_domain_features(X)
        missing = [c for c in feats if c not in X.columns]
        X = X.reindex(columns=feats)

    prob = model.predict_proba(X)[:, 1]

    out = df.copy()
    out["probability"] = prob
    out["risk_grade"] = [risk_grade(p) for p in prob]
    out["decision"] = ["拒贷" if p >= threshold else "通过" for p in prob]
    out.attrs["missing_features"] = missing
    out.attrs["n_model_features"] = len(feats) if feats else X.shape[1]
    return out


def main():
    ap = argparse.ArgumentParser(description="批量预测")
    ap.add_argument("--model", default=None, help="模型路径；默认自动找 models/final_model_full.joblib")
    ap.add_argument("--input", required=True, help="待预测 CSV")
    ap.add_argument("--output", default="reports/pred.csv", help="输出 CSV 路径")
    ap.add_argument("--threshold", type=float, default=None,
                    help=f"判定阈值，默认取 src/config.py 的 DECISION_THRESHOLD（当前 {C.DECISION_THRESHOLD}）")
    args = ap.parse_args()

    C.ensure_dirs()
    model = load_model(args.model)
    src = Path(args.input)
    if not src.exists():
        raise SystemExit(f"找不到输入文件：{src}")
    try:
        df = pd.read_csv(src)
    except Exception as exc:
        raise SystemExit(f"读取 CSV 失败：{src}\n{exc}")
    out = predict_frame(model, df, threshold=args.threshold)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")

    missing = out.attrs.get("missing_features") or []
    print(f"模型特征 {out.attrs.get('n_model_features', '?')} 个，输入缺少 {len(missing)} 个字段"
          f"{'（按缺失值处理）' if missing else ''}")
    n = len(out)
    n_reject = int((out["decision"] == "拒贷").sum())
    print(f"已预测 {n:,} 条，其中判定拒贷 {n_reject:,} 条（{n_reject / max(n, 1):.2%}）")
    print("风险等级分布：")
    print(out["risk_grade"].value_counts().sort_index().to_string())
    print(f"结果已保存：{args.output}")


if __name__ == "__main__":
    main()
