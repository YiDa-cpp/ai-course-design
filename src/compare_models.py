# -*- coding: utf-8 -*-
"""D6 模型复核与融合：在领域特征集上重复交叉验证、配对检验、软投票。

用法（仓库根目录）：
    python -m src.compare_models            # 全部流程（约 10–15 分钟，单进程）
    python -m src.compare_models --quick    # 快速模式：跳过多种子/融合候选

流程与落点：
1. 同一组重复 5×3 折（15 折）上复核 6 个候选：
   - 旧版基线：LightGBM 原参数 + 137 个筛选原始特征（v1 口径）
   - 原参数 + 领域特征（拆解“特征工程”的贡献）
   - 调参 LightGBM + 领域特征（D5 搜索结果，拆解“调参”的贡献）
   - 调参 XGBoost + 领域特征（第二家族）
   - 多随机种子平均 LightGBM（3 个种子）
   - LGBM + XGB 软投票融合
2. 与最佳单模型做配对 t 检验；融合/多种子只有在平均 AUC 提升 ≥ 0.002 且 p < 0.05 时采纳，
   否则保留最佳单模型（避免“为了融合而融合”）。
3. 选出的最终模型只在训练集上训练，存 models/final_model.joblib；验证集用于阈值选择，
   测试集直到 evaluate_final 才打开一次。
"""
import argparse
import json
import time
from collections import OrderedDict
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import ttest_rel
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from . import config as C
from .data import load_raw
from .ensemble import SEEDS, SeedAveragedClassifier
from .evaluate import classification_metrics
from .feature_engineering import fit_feature_set, transform_feature_set
from .features import select_feature_columns, split_data, split_xy

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = C.SEED
N_JOBS = 1  # 本机路径含中文，loky 并行会因 GBK 编码失败；统一单进程

# D5 调参结果的兜底默认值；若 reports/tables/tuning_*.json 存在则以搜索结果为准
LGBM_TUNED_DEFAULT = dict(
    num_leaves=31, learning_rate=0.01, min_child_samples=100, colsample_bytree=0.6,
    subsample=0.7, subsample_freq=1, reg_lambda=10.0, reg_alpha=0.1, n_estimators=600,
)
XGB_TUNED_DEFAULT = dict(
    max_depth=5, learning_rate=0.015, n_estimators=700, subsample=0.7, colsample_bytree=0.5,
    min_child_weight=10.0, reg_lambda=50.0, reg_alpha=0.0, gamma=0.5,
)
# v1 最终模型参数（137 特征、无领域特征）
LGBM_OLD = dict(
    num_leaves=63, learning_rate=0.02, min_child_samples=200, colsample_bytree=0.6,
    subsample=0.8, subsample_freq=1, reg_lambda=20.0, n_estimators=396,
)


def load_best_params(name, fallback):
    path = C.TABLE_DIR / f"tuning_{name}.json"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            params = data.get("best_params") or {}
            return {**fallback, **params}
        except Exception:
            return dict(fallback)
    return dict(fallback)


def make_lgbm(params):
    return LGBMClassifier(**params, random_state=SEED, n_jobs=N_JOBS, verbose=-1)


def make_xgb(params):
    return XGBClassifier(
        **params, random_state=SEED, n_jobs=N_JOBS, eval_metric="auc", tree_method="hist",
        verbosity=0,
    )


def repeated_scores(model, X, y):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    return cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=N_JOBS)


def summarize(name, scores, ref=None, note=""):
    row = {
        "模型": name,
        "平均AUC": float(np.mean(scores)),
        "标准差": float(np.std(scores)),
        "最小": float(np.min(scores)),
        "最大": float(np.max(scores)),
        "折数": len(scores),
        "说明": note,
    }
    if ref is not None:
        stat, p = ttest_rel(scores, ref)
        row["p值(vs 最佳单模型)"] = float(p)
    return row


def plot_scores(rows, path):
    df = pd.DataFrame(rows).sort_values("平均AUC")
    fig, ax = plt.subplots(figsize=(8.6, 0.82 * len(df) + 1.7))
    y_pos = np.arange(len(df))
    ax.barh(y_pos, df["平均AUC"], xerr=df["标准差"], color="#4C78A8", alpha=0.85,
            error_kw=dict(ecolor="#333333", capsize=3, lw=1))
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["模型"])
    base = float((df["平均AUC"] - df["标准差"]).min())
    right = float((df["平均AUC"] + df["标准差"]).max())
    ax.set_xlim(base - 0.015, right + 0.02)
    for i, (m, s) in enumerate(zip(df["平均AUC"], df["标准差"])):
        ax.text(m + s + 0.002, i, f"{m:.4f}±{s:.4f}", va="center", fontsize=9)
    ax.set_xlabel("Repeated 5×3 折 CV AUC（误差棒 = 标准差）")
    ax.set_title("D6 模型复核：重复交叉验证下的 AUC")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


FUSION_MARKERS = ("投票", "多种子")


def is_fusion(name):
    return any(k in name for k in FUSION_MARKERS)


def main():
    ap = argparse.ArgumentParser(description="D6 模型复核与融合（领域特征版）")
    ap.add_argument("--quick", action="store_true", help="跳过多种子/软投票候选")
    args = ap.parse_args()

    C.ensure_dirs()
    t0 = time.time()
    df = load_raw()
    train_df, valid_df, _ = split_data(df)
    X_tr_raw, y_tr = split_xy(train_df)
    X_va_raw, y_va = split_xy(valid_df)

    keep137 = select_feature_columns(X_tr_raw)
    X137_tr = X_tr_raw[keep137]
    keep, X_tr = fit_feature_set(X_tr_raw)
    X_va = transform_feature_set(X_va_raw, keep)
    n_raw = sum(1 for c in keep if not c.startswith("fe_"))
    n_domain = len(keep) - n_raw
    pd.DataFrame(
        {"特征": keep, "类型": ["领域衍生" if c.startswith("fe_") else "原始" for c in keep]}
    ).to_csv(C.TABLE_DIR / "feature_list.csv", index=False, encoding="utf-8-sig")

    lgbm_params = load_best_params("lgbm", LGBM_TUNED_DEFAULT)
    xgb_params = load_best_params("xgb", XGB_TUNED_DEFAULT)

    print("=" * 64)
    print(f"训练 {len(X_tr):,} 行 / 验证 {len(X_va):,} 行 / 入模特征 {X_tr.shape[1]}"
          f"（原始 {n_raw} + 领域 {n_domain}）")
    print("LGBM 参数：" + json.dumps(lgbm_params, ensure_ascii=False))
    print("XGB  参数：" + json.dumps(xgb_params, ensure_ascii=False))

    # ---------- 候选模型 ----------
    candidates = OrderedDict(
        [
            ("旧版基线: LightGBM(137特征)", (make_lgbm(LGBM_OLD), X137_tr, "v1 口径：无领域特征")),
            ("LightGBM(原参数+领域特征)", (make_lgbm(LGBM_OLD), X_tr, "特征工程增益")),
            ("LightGBM(调参+领域特征)", (make_lgbm(lgbm_params), X_tr, "特征工程+调参")),
            ("XGBoost(调参+领域特征)", (make_xgb(xgb_params), X_tr, "第二模型家族")),
        ]
    )
    if not args.quick:
        candidates["多随机种子LightGBM"] = (
            SeedAveragedClassifier(make_lgbm(lgbm_params), seeds=SEEDS),
            X_tr,
            f"{len(SEEDS)} 个随机种子概率平均",
        )
        candidates["软投票: LGBM+XGB"] = (
            VotingClassifier(
                [
                    ("lgbm", make_lgbm(lgbm_params)),
                    ("xgb", make_xgb(xgb_params)),
                ],
                voting="soft",
                n_jobs=N_JOBS,
            ),
            X_tr,
            "等权概率平均",
        )

    scores = {}
    print("\n[1/3] 重复 5×3 折交叉验证（15 折，同一组折）...")
    for name, (model, X, _note) in candidates.items():
        t1 = time.time()
        s = repeated_scores(model, X, y_tr)
        scores[name] = s
        print(f"{name:<28} {s.mean():.4f} ± {s.std():.4f}  ({time.time() - t1:.0f}s)", flush=True)

    # ---------- 选型 ----------
    print("\n[2/3] 选型与融合准入 ...")
    single_names = [n for n in candidates if not is_fusion(n)]
    best_single = max(single_names, key=lambda n: scores[n].mean())
    best_single_scores = scores[best_single]

    fusion_name = None
    fusion_delta = fusion_p = None
    fusion_candidates = [n for n in candidates if is_fusion(n)]
    if fusion_candidates:
        cand = max(fusion_candidates, key=lambda n: scores[n].mean())
        fusion_delta = float(np.mean(scores[cand] - best_single_scores))
        fusion_p = float(ttest_rel(scores[cand], best_single_scores)[1])
        print(f"最佳单模型：{best_single}（{best_single_scores.mean():.4f}）")
        print(f"最佳融合候选：{cand}（{scores[cand].mean():.4f}）；Δ={fusion_delta:+.4f}，p={fusion_p:.4f}")
        if fusion_delta >= 0.002 and fusion_p < 0.05:
            fusion_name = cand
            print("融合通过准入（Δ≥0.002 且 p<0.05），采用融合模型。")
        else:
            print("融合未通过准入（需 Δ≥0.002 且 p<0.05），保留最佳单模型。")
    best_name = fusion_name or best_single

    rows = []
    for name in candidates:
        rows.append(
            summarize(
                name,
                scores[name],
                ref=None if name == best_name else best_single_scores,
                note=candidates[name][2],
            )
        )
    table = pd.DataFrame(rows).sort_values("平均AUC", ascending=False).reset_index(drop=True)

    # ---------- 拟合最终模型 ----------
    print("\n[3/3] 拟合最终模型（仅训练集）...")
    best_model, best_X = None, None
    if best_name == "软投票: LGBM+XGB" or best_name.startswith("软投票"):
        best_model = VotingClassifier(
            [("lgbm", make_lgbm(lgbm_params)), ("xgb", make_xgb(xgb_params))],
            voting="soft", n_jobs=N_JOBS,
        )
        best_X = X_tr
    else:
        for name, (model, X, _note) in candidates.items():
            if name == best_name:
                best_model, best_X = model, X
                break
    best_model.fit(best_X, y_tr)
    prob = best_model.predict_proba(X_va)[:, 1]
    metrics = classification_metrics(y_va, prob)
    print(f"最终模型：{best_name}，验证 AUC {metrics['auc']:.4f} / KS {metrics['ks']:.4f}")

    table.to_csv(C.TABLE_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")
    plot_scores(table.to_dict("records"), C.FIGURE_DIR / "13_repeated_cv.png")
    joblib.dump(best_model, C.MODEL_DIR / "final_model.joblib")

    best_scores = scores[best_name]
    highlights = [
        {
            "name": r["模型"],
            "mean": float(r["平均AUC"]),
            "std": float(r["标准差"]),
            "note": r["说明"],
        }
        for r in rows
    ]
    highlights.sort(key=lambda h: -h["mean"])

    tuning_info = {}
    for key in ("lgbm", "xgb"):
        p = C.TABLE_DIR / f"tuning_{key}.json"
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                tuning_info[key] = {
                    "n_trials": d.get("n_trials"),
                    "best_cv3_auc": d.get("best_cv3_auc"),
                    "best_params": d.get("best_params"),
                }
            except Exception:
                pass

    with open(C.TABLE_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "features": int(X_tr.shape[1]),
                "n_raw_features": int(n_raw),
                "n_domain_features": int(n_domain),
                "feature_set": f"筛选原始特征 {n_raw} + 领域衍生 {n_domain}",
                "best_model": best_name,
                "best_single_model": best_single,
                "cv_mean": float(best_scores.mean()),
                "cv_std": float(best_scores.std()),
                "fusion_candidate": fusion_name or (
                    max(fusion_candidates, key=lambda n: scores[n].mean()) if fusion_candidates else None
                ),
                "fusion_delta_vs_best_single": fusion_delta,
                "fusion_pvalue": fusion_p,
                "fusion_accepted": bool(fusion_name),
                "highlights": highlights,
                "scores": {k: float(v.mean()) for k, v in scores.items()},
                "valid_metrics": metrics,
                "lgbm_params": lgbm_params,
                "xgb_params": xgb_params,
                "tuning": tuning_info,
            },
            f,
            ensure_ascii=False,
            indent=2,
            default=float,
        )

    today = datetime.now().strftime("%Y-%m-%d")
    exp = [
        {
            "实验ID": f"E{6 + i:02d}",
            "日期": today,
            "数据版本": "train.csv 11017×201",
            "特征版本": "v1/137列" if "138" in r["模型"] or "137" in r["模型"] else f"D3.5/{X_tr.shape[1]}列",
            "模型": r["模型"],
            "关键参数": "repeated 5x3",
            "CV AUC": round(r["平均AUC"], 4),
            "验证 AUC": round(metrics["auc"], 4) if r["模型"] == best_name else "",
            "KS": round(metrics["ks"], 4) if r["模型"] == best_name else "",
            "备注": "D6 重复CV/融合",
        }
        for i, r in enumerate(rows)
    ]
    path = C.TABLE_DIR / "experiments.csv"
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig")
        exp = pd.concat([old, pd.DataFrame(exp)], ignore_index=True)
    pd.DataFrame(exp).drop_duplicates(subset=["日期", "模型", "特征版本"], keep="last").to_csv(
        path, index=False, encoding="utf-8-sig"
    )

    print("\n" + table.to_string(index=False))
    print(f"\n表：{C.TABLE_DIR / 'model_comparison.csv'}")
    print(f"图：{C.FIGURE_DIR / '13_repeated_cv.png'}")
    print(f"模型：{C.MODEL_DIR / 'final_model.joblib'}")
    print(f"总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
