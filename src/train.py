# -*- coding: utf-8 -*-
"""训练入口：D4 先跑基线（Dummy / 逻辑回归），D5 之后接 LightGBM。

用法（在仓库根目录）：
    python -m src.train --data data/raw/train.csv --folds 5

产出：
    models/baseline_<模型>.joblib     训练好的 Pipeline（预处理 + 模型）
    reports/tables/baseline_metrics.json  各模型验证集指标
"""
import argparse
import json

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from . import config as C
from .data import load_raw
from .evaluate import classification_metrics
from .features import build_preprocessor, infer_columns, split_data, split_xy


def build_baseline_models(num_cols, cat_cols):
    """基线与逻辑回归：Dummy 是效果下限，LR 是可解释基线。

    每个模型都重新建一份 preprocessor，避免共享同一个已 fit 的转换器。
    """
    return {
        "dummy": Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols, scale=False)),
            ("clf", DummyClassifier(strategy="prior", random_state=C.SEED)),
        ]),
        "lr": Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols, scale=True)),
            ("clf", LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=C.SEED,
            )),
        ]),
    }


def run(args):
    C.ensure_dirs()
    df = load_raw(args.data)
    if C.TARGET_COL not in df.columns:
        raise KeyError(
            f"数据里找不到标签列 {C.TARGET_COL!r}；"
            "请在 src/config.py 里把 TARGET_COL 改成你的标签列名。"
        )

    train, valid, test = split_data(df)
    X_tr, y_tr = split_xy(train)
    X_va, y_va = split_xy(valid)

    num_cols, cat_cols = infer_columns(X_tr)

    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=C.SEED)
    rows, best_name, best_model, best_auc = [], None, None, -1.0

    for name, model in build_baseline_models(num_cols, cat_cols).items():
        # n_jobs=1：本机路径含中文，joblib 的 loky 并行会因路径 ASCII 编码报错；
        # 基线顺序跑足够快，D5 调参需要并行时把 JOBLIB_TEMP_FOLDER 指到纯英文路径再开多进程。
        cv_scores = cross_val_score(model, X_tr, y_tr, scoring="roc_auc", cv=cv, n_jobs=1)
        model.fit(X_tr, y_tr)
        prob = model.predict_proba(X_va)[:, 1]
        m = classification_metrics(y_va, prob)
        m.update({"experiment": f"E-{name}", "model": name,
                  "cv_auc_mean": round(float(cv_scores.mean()), 4),
                  "cv_auc_std": round(float(cv_scores.std()), 4)})
        rows.append(m)
        print(f"[{name}] CV AUC {cv_scores.mean():.4f} ± {cv_scores.std():.4f} | "
              f"验证集 AUC {m['auc']:.4f}  KS {m['ks']:.4f}")

        if m["auc"] > best_auc:
            best_name, best_model, best_auc = name, model, m["auc"]

    path = C.MODEL_DIR / f"baseline_{best_name}.joblib"
    joblib.dump(best_model, path)
    metrics_path = C.TABLE_DIR / "baseline_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f"\n最优基线：{best_name}（验证集 AUC {best_auc:.4f}）")
    print(f"模型已保存：{path}")
    print(f"指标已保存：{metrics_path}")

    # TODO(D5-D6)：在这里接 LightGBM / XGBoost，用 configs/lgbm.yaml 里的参数，
    # 并加上早停（valid 集）与 RandomizedSearchCV 调参，结果追加进实验记录表。
    print("\n提示：测试集现在还没动过——D7 之前不要打开 test，避免反复调参污染结果。")


def main():
    ap = argparse.ArgumentParser(description="训练基线模型")
    ap.add_argument("--data", default=None, help="CSV 路径，默认 data/raw/train.csv")
    ap.add_argument("--folds", type=int, default=5, help="交叉验证折数，默认 5")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
