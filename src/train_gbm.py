# -*- coding: utf-8 -*-
"""D5 集成模型：LightGBM / XGBoost / 随机森林对比 + LightGBM 随机搜索调参。

用法（在仓库根目录）：
    python -m src.train_gbm                 # 固定参数对比 + 20 组随机搜索
    python -m src.train_gbm --search-iter 30 --folds 5

说明：
- 特征与 D4 一致：训练集上 select_feature_columns 选出 137 列，验证集只 transform。
- LightGBM / XGBoost 原生支持缺失值，直接喂带 NaN 的 DataFrame；随机森林用中位数填充。
- 随机搜索用 3 折控制时间，调参后再用 10% 训练子集做早停确定树数，最后全量重训。
- 测试集封存，D7 才打开。
"""
import argparse
import json
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from . import config as C
from .data import load_raw
from .evaluate import classification_metrics
from .features import select_feature_columns, split_data, split_xy
from .train import plot_curves

SEED = C.SEED
N_JOBS = 1  # 本机路径含中文，loky 并行会因 GBK 编码失败；调参用单进程


def build_fixed():
    """三套固定参数模型，作为 D5 的对照。"""
    return OrderedDict(
        [
            (
                "lgbm",
                LGBMClassifier(
                    n_estimators=800,
                    learning_rate=0.05,
                    num_leaves=31,
                    min_child_samples=50,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    random_state=SEED,
                    n_jobs=N_JOBS,
                    verbose=-1,
                ),
            ),
            (
                "xgb",
                XGBClassifier(
                    n_estimators=800,
                    learning_rate=0.05,
                    max_depth=4,
                    min_child_weight=5,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    random_state=SEED,
                    n_jobs=N_JOBS,
                    eval_metric="auc",
                    tree_method="hist",
                ),
            ),
            (
                "rf",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "model",
                            RandomForestClassifier(
                                n_estimators=400,
                                max_depth=10,
                                min_samples_leaf=20,
                                random_state=SEED,
                                n_jobs=N_JOBS,
                            ),
                        ),
                    ]
                ),
            ),
        ]
    )


def param_distributions():
    """LightGBM 随机搜索空间（D5–D6）。"""
    return {
        "num_leaves": [15, 31, 63, 127],
        "learning_rate": [0.02, 0.03, 0.05, 0.08],
        "min_child_samples": [20, 50, 100, 200],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "subsample": [0.7, 0.8, 1.0],
        "reg_lambda": [0.0, 1.0, 5.0, 20.0],
        "n_estimators": [400, 600, 800],
    }


def search_lgbm(X, y, folds=3, n_iter=20, verbose=1):
    """随机搜索，返回 best estimator。"""
    base = LGBMClassifier(
        subsample_freq=1,
        random_state=SEED,
        n_jobs=N_JOBS,
        verbose=-1,
    )
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(
        base,
        param_distributions=param_distributions(),
        n_iter=n_iter,
        scoring="roc_auc",
        cv=cv,
        random_state=SEED,
        n_jobs=N_JOBS,
        refit=True,
        verbose=verbose,
    )
    search.fit(X, y)
    return search


def early_stop_iters(X, y, params, rounds=100):
    """在训练集内切 10% 做早停，返回最佳树数。"""
    X_sub, X_es, y_sub, y_es = train_test_split(
        X, y, test_size=0.10, stratify=y, random_state=SEED
    )
    model = LGBMClassifier(**params, random_state=SEED, n_jobs=N_JOBS, verbose=-1)
    model.fit(
        X_sub,
        y_sub,
        eval_X=X_es,
        eval_y=y_es,
        callbacks=[early_stopping(rounds, verbose=False)],
    )
    return int(model.best_iteration_ or params.get("n_estimators", 600))


def append_experiments(rows):
    """把这次实验追加到 reports/tables/experiments.csv（同一天同模型去重）。"""
    path = C.TABLE_DIR / "experiments.csv"
    df = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig")
        df = pd.concat([old, df], ignore_index=True)
    df = df.drop_duplicates(subset=["日期", "模型", "特征版本"], keep="last")
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def main():
    ap = argparse.ArgumentParser(description="D5 集成模型对比与调参")
    ap.add_argument("--folds", type=int, default=5, help="固定模型 CV 折数")
    ap.add_argument("--search-folds", type=int, default=3, help="调参 CV 折数")
    ap.add_argument("--search-iter", type=int, default=20, help="随机搜索组数")
    args = ap.parse_args()

    C.ensure_dirs()
    t0 = time.time()
    df = load_raw()
    train_df, valid_df, _test_df = split_data(df)
    X_tr, y_tr = split_xy(train_df)
    X_va, y_va = split_xy(valid_df)
    keep = select_feature_columns(X_tr)
    X_tr, X_va = X_tr[keep], X_va[keep]

    print("=" * 64)
    print(f"训练 {len(X_tr):,} 行 / 验证 {len(X_va):,} 行 / 特征 {X_tr.shape[1]} 列")
    print(f"验证集正样本率 {y_va.mean():.4f}")

    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    models = build_fixed()
    results, proba = {}, {}

    for name, model in models.items():
        t1 = time.time()
        cv_auc = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=N_JOBS)
        model.fit(X_tr, y_tr)
        proba[name] = model.predict_proba(X_va)[:, 1]
        m = classification_metrics(y_va, proba[name])
        results[name] = {
            "cv_auc_mean": float(cv_auc.mean()),
            "cv_auc_std": float(cv_auc.std()),
            **m,
        }
        print(
            f"{name:<6} CV {cv_auc.mean():.4f}±{cv_auc.std():.4f}  "
            f"验证 AUC {m['auc']:.4f}  KS {m['ks']:.4f}  ({time.time()-t1:.0f}s)"
        )

    print(f"\n随机搜索 LightGBM：{args.search_iter} 组 × {args.search_folds} 折 ...")
    t2 = time.time()
    search = search_lgbm(
        X_tr, y_tr, folds=args.search_folds, n_iter=args.search_iter, verbose=0
    )
    best_params = dict(search.best_params_)
    best_idx = int(search.best_index_)
    cv_mean = float(search.best_score_)
    cv_std = float(search.cv_results_["std_test_score"][best_idx])
    print(f"搜索完成（{time.time()-t2:.0f}s），最佳 CV AUC {cv_mean:.4f}±{cv_std:.4f}")
    print("最佳参数：" + json.dumps(best_params, ensure_ascii=False))

    best_iter = early_stop_iters(X_tr, y_tr, best_params)
    print(f"早停确定树数：{best_iter}")

    tuned = LGBMClassifier(
        **{**best_params, "n_estimators": max(best_iter, 50)},
        random_state=SEED,
        n_jobs=N_JOBS,
        verbose=-1,
    )
    tuned.fit(X_tr, y_tr)
    proba["lgbm_tuned"] = tuned.predict_proba(X_va)[:, 1]
    m = classification_metrics(y_va, proba["lgbm_tuned"])
    results["lgbm_tuned"] = {
        "cv_auc_mean": cv_mean,
        "cv_auc_std": cv_std,
        "best_iter": best_iter,
        "params": best_params,
        **m,
    }
    print(
        f"lgbm_tuned 验证 AUC {m['auc']:.4f}  KS {m['ks']:.4f}  "
        f"PR {m['pr_auc']:.4f}"
    )

    # ---------- 落盘 ----------
    joblib.dump(tuned, C.MODEL_DIR / "lgbm_tuned.joblib")

    with open(C.TABLE_DIR / "gbm_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)

    plot_curves(
        {k: {"m": classification_metrics(y_va, proba[k]), "prob": proba[k]}
         for k in ("lgbm", "xgb", "rf", "lgbm_tuned")},
        y_va,
        C.FIGURE_DIR / "12_gbm_roc_pr.png",
    )

    today = datetime.now().strftime("%Y-%m-%d")
    rows = []
    for i, (name, r) in enumerate(results.items(), start=1):
        rows.append(
            {
                "实验ID": f"E{i:02d}",
                "日期": today,
                "数据版本": "train.csv 11017×201",
                "特征版本": f"D3/{X_tr.shape[1]}列",
                "模型": name,
                "关键参数": json.dumps(r.get("params", {}), ensure_ascii=False)
                if r.get("params")
                else "-",
                "CV AUC": round(r["cv_auc_mean"], 4),
                "验证 AUC": round(r["auc"], 4),
                "KS": round(r["ks"], 4),
                "备注": "D5 集成对比" if name != "lgbm_tuned" else "随机搜索 + 早停",
            }
        )
    path = append_experiments(rows)

    print(f"\n结果已保存：{C.TABLE_DIR / 'gbm_metrics.json'}")
    print(f"实验记录：{path}")
    print(f"图：{C.FIGURE_DIR / '12_gbm_roc_pr.png'}")
    print(f"总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
