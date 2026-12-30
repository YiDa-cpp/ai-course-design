# -*- coding: utf-8 -*-
"""把最终模型导出为展示页可离线运行的 JSON（真实 LightGBM 推理）。

导出内容（reports/tables/web_model.json）：
- members：每个成员（单模型 / 多种子 / 软投票）的压缩树数组，节点 [split_feature, threshold, left, right, default_left]，
  split_feature = -1 表示叶子，threshold 存叶子值；推理 = Σ叶子值 + base_logit → sigmoid，多成员按概率等权平均；
- raw_columns / raw_medians：199 个原始字段的训练集中位数（页面滑块的“中位客户”基准）；
- fe：领域特征的公式规格（与 src.feature_engineering 完全同源，逐行确定性）；
- features：模型输入列顺序（210）；
- base_prob：中位客户概率；
- verify：与 Python 模型在样本上的最大绝对误差（应 < 1e-6）。

用法（仓库根目录）：python tools/export_web_model.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lightgbm import LGBMClassifier  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from src import config as C  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.ensemble import SeedAveragedClassifier, model_feature_names  # noqa: E402
from src.feature_engineering import (  # noqa: E402
    FE_BANKS,
    FE_RATIOS,
    FE_SUMS,
    FE_TRENDS,
    transform_feature_set,
)
from src.features import split_data, split_xy  # noqa: E402

TABLES = C.TABLE_DIR


def collect_members(model):
    """返回 [(est, weight)]；多成员按概率等权平均。"""
    if isinstance(model, (LGBMClassifier, XGBClassifier)):
        return [(model, 1.0)]
    if isinstance(model, SeedAveragedClassifier):
        subs = [collect_members(m) for m in model.models_]
        n = len(subs)
        out = []
        for group in subs:
            for est, w in group:
                out.append((est, w / n))
        return out
    if isinstance(model, VotingClassifier):
        ests = list(model.estimators_)
        n = len(ests)
        out = []
        for e in ests:
            if not isinstance(e, (LGBMClassifier, XGBClassifier)):
                raise RuntimeError(f"展示页离线推理暂不支持投票成员类型：{type(e).__name__}")
            out.append((e, 1.0 / n))
        return out
    raise RuntimeError(f"不支持的最终模型类型：{type(model).__name__}")


def walk_node(n, nodes):
    idx = len(nodes)
    nodes.append(None)
    if "leaf_value" in n and "split_feature" not in n:
        nodes[idx] = [-1, float(n["leaf_value"]), -1, -1, 0, 0]
        return idx
    l = walk_node(n["left_child"], nodes)
    r = walk_node(n["right_child"], nodes)
    dt = int(n.get("decision_type", 0))
    dl = 1 if (dt >> 2) & 1 else 0
    nodes[idx] = [int(n["split_feature"]), float(n["threshold"]), l, r, dl, 0]
    return idx


def walk_xgb(n, nodes, idmap, name_to_idx):
    """XGBoost dump(json) 节点 → 统一数组；第 6 位 mode=1 表示走 v < threshold 分支。"""
    idx = len(nodes)
    nodes.append(None)
    idmap[n["nodeid"]] = idx
    if "leaf" in n:
        nodes[idx] = [-1, float(n["leaf"]), -1, -1, 0, 1]
        return idx
    for ch in n["children"]:
        walk_xgb(ch, nodes, idmap, name_to_idx)
    split = n["split"]
    f = name_to_idx[split] if split in name_to_idx else int(split.lstrip("f"))
    l = idmap[n["yes"]]
    r = idmap[n["no"]]
    dl = 1 if idmap.get(n["missing"]) == l else 0
    nodes[idx] = [f, float(n["split_condition"]), l, r, dl, 1]
    return idx


def encode_booster(est):
    if isinstance(est, XGBClassifier):
        booster = est.get_booster()
        features = list(booster.feature_names or est.feature_names_in_)
        name_to_idx = {name: i for i, name in enumerate(features)}
        trees = []
        for raw_tree in booster.get_dump(dump_format="json"):
            nodes = []
            walk_xgb(json.loads(raw_tree), nodes, {}, name_to_idx)
            trees.append(nodes)
        return trees, features, booster
    booster = est.booster_
    dump = booster.dump_model()
    trees = []
    for ti in dump["tree_info"]:
        nodes = []
        walk_node(ti["tree_structure"], nodes)
        trees.append(nodes)
    feature_names = list(dump.get("feature_names") or [])
    return trees, feature_names, booster


def leaf_sum_py(X, trees):
    """Python 侧按导出后的树数组复算 raw score（与 JS 同逻辑，用于校验 base）。"""
    X = np.asarray(X, dtype=float)
    n = len(X)
    out = np.zeros(n)
    for nodes in trees:
        for i in range(n):
            j = 0
            while True:
                nd = nodes[j]
                f, t, l, r, dl = nd[0], nd[1], nd[2], nd[3], nd[4]
                if f < 0:
                    out[i] += t
                    break
                v = X[i, f]
                if np.isnan(v):
                    j = l if dl else r
                elif len(nd) > 5 and nd[5] == 1:
                    # XGBoost 以 float32 比较：值 < 阈值
                    j = l if np.float32(v) < np.float32(t) else r
                else:
                    j = l if v <= t else r
    return out


def main():
    C.ensure_dirs()
    raw = load_raw()
    train_df, _, _ = split_data(raw)
    raw_cols = [c for c in raw.columns if c not in (C.ID_COL, C.TARGET_COL)]
    X_raw_tr, y_tr = split_xy(train_df)
    raw_med = X_raw_tr.median()

    model = joblib.load(C.MODEL_DIR / "final_model.joblib")
    features = model_feature_names(model)
    if not features:
        raise RuntimeError("无法取得最终模型的特征列顺序")

    members = collect_members(model)
    X_tr = transform_feature_set(X_raw_tr, features)
    sample_idx = np.random.RandomState(C.SEED).choice(len(X_tr), size=min(300, len(X_tr)), replace=False)
    Xs = X_tr.iloc[sample_idx].to_numpy(dtype=float)

    payload_members = []
    all_notes = []
    for est, w in members:
        trees, feat_names, booster = encode_booster(est)
        if isinstance(est, XGBClassifier):
            from xgboost import DMatrix  # noqa: E402

            raw_ref = booster.predict(
                DMatrix(Xs, feature_names=feat_names), output_margin=True
            )
        else:
            raw_ref = booster.predict(Xs, raw_score=True)
        leaf = leaf_sum_py(Xs, trees)
        base = float(np.mean(raw_ref - leaf))
        max_dev = float(np.max(np.abs(raw_ref - (leaf + base))))
        payload_members.append({"weight": float(w), "base_logit": base, "trees": trees})
        all_notes.append(
            {
                "weight": float(w),
                "trees": len(trees),
                "nodes": int(sum(len(t) for t in trees)),
                "n_features": len(feat_names),
                "base_logit": base,
                "max_raw_dev": max_dev,
            }
        )

    # 中位客户
    med_row_raw = {c: (None if pd.isna(raw_med[c]) else float(raw_med[c])) for c in raw_cols}
    X_med_raw = pd.DataFrame([{c: np.nan if v is None else v for c, v in med_row_raw.items()}])[raw_cols]
    X_med = transform_feature_set(X_med_raw, features)
    base_prob = float(model.predict_proba(X_med)[:, 1][0])

    # 校验样本：随机 8 个训练样本（完整 199 原始字段 + fe 由 JS 端现算），用于 node 对拍
    check_idx = sample_idx[:8]
    rows = []
    for k, i in enumerate(check_idx):
        Xrow = X_raw_tr.iloc[i]
        rows.append(
            {
                "raw": {c: (None if pd.isna(Xrow[c]) else float(Xrow[c])) for c in raw_cols},
                "py_prob": float(model.predict_proba(X_tr.iloc[[i]])[:, 1][0]),
            }
        )
    with open(TABLES / "web_model_check.json", "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "base_raw": med_row_raw, "base_prob": base_prob}, f, ensure_ascii=False)

    # ---------- 模型测试台：测试集真实样本 30 条（15 逾期 / 15 正常） ----------
    _, _, test_df = split_data(raw)
    X_raw_te, y_te = split_xy(test_df)
    rng_tb = np.random.RandomState(C.SEED + 2026)
    chosen = []
    for label in (1, 0):
        idx = np.flatnonzero(y_te.to_numpy() == label)
        chosen.extend(rng_tb.choice(idx, size=min(15, len(idx)), replace=False).tolist())
    chosen = sorted(int(i) for i in chosen)
    X_tb = transform_feature_set(X_raw_te.iloc[chosen], features)
    tb_probs = model.predict_proba(X_tb)[:, 1]
    tb_cases = []
    for k, i in enumerate(chosen):
        row = X_raw_te.iloc[i]
        tb_cases.append(
            {
                "id": int(i),
                "raw": {c: (None if pd.isna(row[c]) else float(row[c])) for c in raw_cols},
                "y": int(y_te.iloc[i]),
                "py_prob": float(tb_probs[k]),
            }
        )
    tb_payload = {
        "file": "data/raw/train.csv 测试划分（与 evaluate_final 同一切分，seed=42）",
        "n": len(tb_cases),
        "n_pos": int(sum(c["y"] for c in tb_cases)),
        "n_neg": int(sum(1 - c["y"] for c in tb_cases)),
        "cases": tb_cases,
        "note": "测试台样本，仅用于网页交互抽检；全量测试指标见 final_metrics.json",
    }
    with open(TABLES / "web_test_cases.json", "w", encoding="utf-8") as f:
        json.dump(tb_payload, f, ensure_ascii=False, separators=(",", ":"))

    web = {
        "features": list(features),
        "raw_columns": raw_cols,
        "raw_medians": med_row_raw,
        "fe": {
            "banks": FE_BANKS,
            "sums": FE_SUMS,
            "ratios": FE_RATIOS,
            "trends": FE_TRENDS,
        },
        "members": payload_members,
        "base_prob": base_prob,
        "note": "浏览器端真实树模型推理（叶子值求和 + base_logit → sigmoid，多成员等权平均概率）",
    }
    with open(TABLES / "web_model.json", "w", encoding="utf-8") as f:
        json.dump(web, f, ensure_ascii=False, separators=(",", ":"))
    size_kb = (TABLES / "web_model.json").stat().st_size / 1024
    print(f"members: {len(payload_members)}")
    for n in all_notes:
        print(
            f"  weight={n['weight']:.3f} trees={n['trees']} nodes={n['nodes']} "
            f"features={n['n_features']} base={n['base_logit']:.6f} max_dev={n['max_raw_dev']:.2e}"
        )
    print(f"base_prob={base_prob:.6f}  size={size_kb:.0f} KB")
    print(f"written {TABLES / 'web_model.json'}")
    print(f"written {TABLES / 'web_model_check.json'}")
    print(f"written {TABLES / 'web_test_cases.json'}  cases={len(tb_cases)} pos={tb_payload['n_pos']} neg={tb_payload['n_neg']}")


if __name__ == "__main__":
    main()
