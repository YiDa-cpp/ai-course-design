# -*- coding: utf-8 -*-
"""D5 调参：在「筛选原始特征 + 领域衍生特征」上做随机搜索（LGBM / XGBoost）。

用法（仓库根目录）：
    python -m src.tune_gbm --model lgbm --trials 40
    python -m src.tune_gbm --model xgb  --trials 30

说明：
- 只在训练集上做 3 折分层 CV 搜索，验证集与测试集不参与；
- 搜索结果（全部试验 + 最优参数）写入 reports/tables/tuning_<model>.json，
  供 compare_models.py 取用并在报告中汇报；
- 单进程训练，保证与 D6 对比口径一致、可复现。
"""
import argparse
import json
import time
from datetime import datetime

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from . import config as C
from .data import load_raw
from .feature_engineering import fit_feature_set, transform_feature_set
from .features import split_data, split_xy

SEED = C.SEED
N_JOBS = 1


def load_xy():
    train_df, valid_df, _ = split_data(load_raw())
    X_tr, y_tr = split_xy(train_df)
    X_va, y_va = split_xy(valid_df)
    keep, X_tr = fit_feature_set(X_tr)
    X_va = transform_feature_set(X_va, keep)
    return keep, X_tr, y_tr, X_va, y_va


def sample_lgbm(rng):
    lr = float(rng.choice([0.01, 0.015, 0.02, 0.03]))
    return dict(
        num_leaves=int(rng.choice([31, 63, 95, 127])),
        learning_rate=lr,
        min_child_samples=int(rng.choice([100, 150, 200, 300, 500])),
        colsample_bytree=float(rng.choice([0.4, 0.5, 0.6, 0.7, 0.8])),
        subsample=float(rng.choice([0.7, 0.8, 0.9])),
        subsample_freq=1,
        reg_lambda=float(rng.choice([5, 10, 20, 50, 100])),
        reg_alpha=float(rng.choice([0.0, 0.1, 1.0, 5.0])),
        n_estimators=int(rng.choice([300, 400, 500, 600, 800, 1000, 1200])),
    )


def sample_xgb(rng):
    return dict(
        max_depth=int(rng.choice([3, 4, 5, 6])),
        learning_rate=float(rng.choice([0.01, 0.015, 0.02, 0.03])),
        n_estimators=int(rng.choice([300, 500, 700, 900, 1100])),
        subsample=float(rng.choice([0.7, 0.8, 0.9])),
        colsample_bytree=float(rng.choice([0.4, 0.5, 0.6, 0.7, 0.8])),
        min_child_weight=float(rng.choice([5, 10, 20, 50])),
        reg_lambda=float(rng.choice([1, 5, 20, 50])),
        reg_alpha=float(rng.choice([0.0, 0.5, 2.0])),
        gamma=float(rng.choice([0.0, 0.1, 0.5])),
    )


def main():
    ap = argparse.ArgumentParser(description="LGBM / XGBoost 随机搜索（领域特征版）")
    ap.add_argument("--model", choices=["lgbm", "xgb"], required=True)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    C.ensure_dirs()
    keep, X_tr, y_tr, _, _ = load_xy()
    print(f"{args.model} 调参：{len(X_tr):,} 行 × {X_tr.shape[1]} 特征，{args.trials} 组 × 3 折", flush=True)

    rng = np.random.RandomState(args.seed)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED - 1)
    trials, best = [], None
    t0 = time.time()
    for i in range(args.trials):
        p = sample_lgbm(rng) if args.model == "lgbm" else sample_xgb(rng)
        if args.model == "lgbm":
            est = LGBMClassifier(**p, random_state=SEED, n_jobs=N_JOBS, verbose=-1)
        else:
            est = XGBClassifier(
                **p, random_state=SEED, n_jobs=N_JOBS, tree_method="hist",
                eval_metric="auc", verbosity=0,
            )
        scores = cross_val_score(est, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=N_JOBS)
        m = float(scores.mean())
        rec = {"params": p, "cv3_auc": m, "cv3_std": float(scores.std())}
        trials.append(rec)
        if best is None or m > best["cv3_auc"]:
            best = rec
            print(f"[{i+1:02d}] new best {m:.4f} in {time.time()-t0:.0f}s: {json.dumps(p)}", flush=True)
        else:
            print(f"[{i+1:02d}] {m:.4f} ({time.time()-t0:.0f}s)", flush=True)

    out = {
        "model": args.model,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "features": int(X_tr.shape[1]),
        "n_trials": args.trials,
        "cv": "StratifiedKFold(3, shuffle, seed=%d)" % (SEED - 1),
        "best_params": best["params"],
        "best_cv3_auc": best["cv3_auc"],
        "elapsed_sec": round(time.time() - t0, 1),
        "trials": sorted(trials, key=lambda r: -r["cv3_auc"]),
    }
    path = C.TABLE_DIR / f"tuning_{args.model}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)
    print("TOP5:")
    for r in out["trials"][:5]:
        print(round(r["cv3_auc"], 4), json.dumps(r["params"]))


if __name__ == "__main__":
    main()
