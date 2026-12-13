# -*- coding: utf-8 -*-
"""D6 模型复核与融合：重复交叉验证、随机森林调参、软投票。

用法：
    python -m src.compare_models            # 全部流程（约 4–6 分钟）
    python -m src.compare_models --quick    # 跳过随机森林搜索，只做重复 CV

结论落点：
- 用 RepeatedStratifiedKFold(5×3) 复核 D5 的「随机森林 vs LightGBM」，给出配对 t 检验；
- 随机森林再做一轮小范围搜索；
- 试 LR + LightGBM 软投票，只有稳定提升才保留；
- 选出的最终模型存 models/final_model.joblib，测试集不动。
"""
import argparse
import json
import time
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import ttest_rel
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

from . import config as C
from .data import load_raw
from .evaluate import classification_metrics
from .features import build_preprocessor, infer_columns, select_feature_columns, split_data, split_xy

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEED = C.SEED
N_JOBS = 1

LGBM_PARAMS = dict(
    num_leaves=63,
    learning_rate=0.02,
    min_child_samples=200,
    colsample_bytree=0.6,
    subsample=0.8,
    subsample_freq=1,
    reg_lambda=20.0,
    n_estimators=396,
    random_state=SEED,
    n_jobs=N_JOBS,
    verbose=-1,
)

RF_PARAMS = dict(
    n_estimators=400,
    max_depth=10,
    min_samples_leaf=20,
    random_state=SEED,
    n_jobs=N_JOBS,
)


def make_lr(X):
    num_cols, cat_cols = infer_columns(X)
    return Pipeline(
        [
            ("prep", build_preprocessor(num_cols, cat_cols, scale=True)),
            (
                "clf",
                LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
            ),
        ]
    )


def make_rf(**kwargs):
    params = {**RF_PARAMS, **kwargs}
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(**params)),
        ]
    )


def make_lgbm():
    return LGBMClassifier(**LGBM_PARAMS)


def repeated_scores(model, X, y):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    return cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=N_JOBS)


def summarize(name, scores, ref=None):
    row = {
        "模型": name,
        "平均AUC": float(np.mean(scores)),
        "标准差": float(np.std(scores)),
        "最小": float(np.min(scores)),
        "最大": float(np.max(scores)),
        "折数": len(scores),
    }
    if ref is not None:
        stat, p = ttest_rel(scores, ref)
        row["p值(vs 基准)"] = float(p)
    return row


def tune_rf(X, y, n_iter=15):
    space = {
        "model__n_estimators": [300, 500, 800],
        "model__max_depth": [6, 10, 14, None],
        "model__min_samples_leaf": [5, 10, 20, 50],
        "model__max_features": ["sqrt", "log2", 0.3],
    }
    search = RandomizedSearchCV(
        make_rf(),
        param_distributions=space,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
        random_state=SEED,
        n_jobs=N_JOBS,
        refit=True,
        verbose=0,
    )
    search.fit(X, y)
    return search


def plot_scores(rows, path):
    df = pd.DataFrame(rows).sort_values("平均AUC")
    fig, ax = plt.subplots(figsize=(8.2, 0.9 * len(df) + 1.6))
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


def main():
    ap = argparse.ArgumentParser(description="D6 模型复核与融合")
    ap.add_argument("--quick", action="store_true", help="跳过随机森林搜索")
    ap.add_argument("--rf-iter", type=int, default=15)
    args = ap.parse_args()

    C.ensure_dirs()
    t0 = time.time()
    df = load_raw()
    train_df, valid_df, _ = split_data(df)
    X_tr, y_tr = split_xy(train_df)
    X_va, y_va = split_xy(valid_df)
    keep = select_feature_columns(X_tr)
    X_tr, X_va = X_tr[keep], X_va[keep]

    print("=" * 64)
    print(f"训练 {len(X_tr):,} 行 / 验证 {len(X_va):,} 行 / 特征 {X_tr.shape[1]} 列")

    # ---------- 1. 重复 CV：D5 的两位主角 ----------
    print("\n[1/4] 重复 5×3 折交叉验证 ...")
    lgbm_scores = repeated_scores(make_lgbm(), X_tr, y_tr)
    rf_scores = repeated_scores(make_rf(), X_tr, y_tr)
    print(f"LightGBM    {lgbm_scores.mean():.4f} ± {lgbm_scores.std():.4f}")
    print(f"随机森林     {rf_scores.mean():.4f} ± {rf_scores.std():.4f}")
    stat, p = ttest_rel(rf_scores, lgbm_scores)
    print(f"配对 t 检验：差值 {np.mean(rf_scores - lgbm_scores):+.4f}，p = {p:.4f}")

    rows = [summarize("LightGBM(D5 调参)", lgbm_scores), summarize("随机森林(D5)", rf_scores, lgbm_scores)]
    score_map = {"LightGBM(D5 调参)": lgbm_scores, "随机森林(D5)": rf_scores}

    # ---------- 2. 随机森林再调一轮 ----------
    if args.quick:
        rf_best = make_rf()
        rf_best_scores = rf_scores
    else:
        print(f"\n[2/4] 随机森林随机搜索（{args.rf_iter} 组 × 3 折）...")
        search = tune_rf(X_tr, y_tr, n_iter=args.rf_iter)
        rf_best = search.best_estimator_
        print("最佳参数：" + json.dumps(search.best_params_, ensure_ascii=False))
        print(f"搜索内 CV AUC {search.best_score_:.4f}")
        rf_best_scores = repeated_scores(rf_best, X_tr, y_tr)
        print(f"随机森林(调参) {rf_best_scores.mean():.4f} ± {rf_best_scores.std():.4f}")
        rows.append(summarize("随机森林(调参)", rf_best_scores, lgbm_scores))
        score_map["随机森林(调参)"] = rf_best_scores

    # ---------- 3. 软投票 ----------
    print("\n[3/4] 软投票：LR + LightGBM / 随机森林 + LightGBM ...")
    votes = {
        "投票 LR+LGBM": VotingClassifier(
            [("lr", make_lr(X_tr)), ("lgbm", make_lgbm())],
            voting="soft",
            n_jobs=N_JOBS,
        ),
        "投票 RF+LGBM": VotingClassifier(
            [("rf", rf_best), ("lgbm", make_lgbm())],
            voting="soft",
            n_jobs=N_JOBS,
        ),
    }
    vote_scores = {}
    for name, model in votes.items():
        scores = repeated_scores(model, X_tr, y_tr)
        vote_scores[name] = scores
        score_map[name] = scores
        rows.append(summarize(name, scores, lgbm_scores))
        print(f"{name:<12} {scores.mean():.4f} ± {scores.std():.4f}")

    # ---------- 4. 选型与落盘 ----------
    print("\n[4/4] 选型 ...")
    table = pd.DataFrame(rows).sort_values("平均AUC", ascending=False).reset_index(drop=True)
    best_name = table.loc[0, "模型"]
    candidates = {"LightGBM(D5 调参)": make_lgbm(), "随机森林(D5)": make_rf()}
    if not args.quick:
        candidates["随机森林(调参)"] = rf_best
    candidates.update(votes)

    # 融合准入规则：必须比最好的单模型高 0.002 以上，且配对检验 p < 0.05
    fuse_delta, fuse_p = None, None
    if best_name.startswith("投票"):
        singles = table[~table["模型"].str.startswith("投票")]
        single_name = singles.iloc[0]["模型"]
        fuse_delta = float(np.mean(score_map[best_name] - score_map[single_name]))
        fuse_p = float(ttest_rel(score_map[best_name], score_map[single_name])[1])
        if fuse_delta < 0.002 or fuse_p >= 0.05:
            print(
                f"融合未通过准入（相对 {single_name}：Δ={fuse_delta:+.4f}，p={fuse_p:.3f}），"
                "改用单模型"
            )
            best_name = single_name

    best_model = candidates[best_name]

    best_model.fit(X_tr, y_tr)
    prob = best_model.predict_proba(X_va)[:, 1]
    metrics = classification_metrics(y_va, prob)
    print(f"最终模型：{best_name}，验证 AUC {metrics['auc']:.4f} / KS {metrics['ks']:.4f}")

    table.to_csv(C.TABLE_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")
    plot_scores(table.to_dict("records"), C.FIGURE_DIR / "13_repeated_cv.png")
    joblib.dump(best_model, C.MODEL_DIR / "final_model.joblib")

    with open(C.TABLE_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "features": int(X_tr.shape[1]),
                "lgbm_vs_rf_pvalue": float(p),
                "mean_diff_rf_minus_lgbm": float(np.mean(rf_scores - lgbm_scores)),
                "fusion_delta_vs_best_single": fuse_delta,
                "fusion_pvalue": fuse_p,
                "best_model": best_name,
                "valid_metrics": metrics,
                "scores": {r["模型"]: float(r["平均AUC"]) for r in rows},
            },
            f,
            ensure_ascii=False,
            indent=2,
            default=float,
        )

    today = datetime.now().strftime("%Y-%m-%d")
    exp = [
        {
            "实验ID": f"E{5+i:02d}",
            "日期": today,
            "数据版本": "train.csv 11017×201",
            "特征版本": f"D3/{X_tr.shape[1]}列",
            "模型": r["模型"],
            "关键参数": "repeated 5x3" if "投票" in r["模型"] else "D6 复核",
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
