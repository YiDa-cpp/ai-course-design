# -*- coding: utf-8 -*-
"""D4 统一评估：AUC / KS / PR-AUC / F1 / 混淆矩阵 / 阈值扫描。

所有模型都走这里，保证“指标口径统一”——这是规划文档 2.4 节的验收标准。
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def ks_statistic(y_true, y_score):
    """KS = max(|累计正样本占比 - 累计负样本占比|)，风控常用。"""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return float("nan")

    order = np.argsort(-y_score, kind="mergesort")
    y = y_true[order]
    total_pos = y.sum()
    total_neg = len(y) - total_pos
    cum_pos = np.cumsum(y) / total_pos
    cum_neg = np.cumsum(1 - y) / total_neg
    return float(np.max(np.abs(cum_pos - cum_neg)))


def classification_metrics(y_true, y_prob, threshold=0.5):
    """一次算全所有指标，返回 dict，便于写进实验记录表。"""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "ks": ks_statistic(y_true, y_prob),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "threshold": float(threshold),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "positive_rate": float(y_true.mean()),
    }


def threshold_table(y_true, y_prob, thresholds=None):
    """扫描阈值，返回 Precision / Recall / F1 / 通过率 表（6.2 节用）。"""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.05)

    rows = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        rows.append({
            "threshold": round(float(t), 2),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "approval_rate": float(1 - y_pred.mean()),   # 模型判为“好客户”的比例
        })
    return pd.DataFrame(rows)


def business_threshold(y_true, y_prob, fn_cost=5.0, fp_cost=1.0):
    """按“漏判成本 : 误判成本”选择期望损失最小的阈值。

    默认 FN : FP = 5 : 1（放过大客户的代价更高），规划文档 2.6 节。
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    best = (0.5, float("inf"))
    for t in np.arange(0.05, 0.96, 0.01):
        y_pred = (y_prob >= t).astype(int)
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        loss = fn * fn_cost + fp * fp_cost
        if loss < best[1]:
            best = (round(float(t), 3), float(loss))
    return best


def save_metrics(metrics, path):
    """把指标存成 JSON，文件名建议带实验 ID（E001、E002…）。"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return path
