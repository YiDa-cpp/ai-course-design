# -*- coding: utf-8 -*-
"""D4 训练入口：基线三件套（Dummy / 逻辑回归 / 浅层决策树）。

三个模型走同一个评估函数、同一个特征列集（D3 筛出的 137 列），保证指标口径一致。

用法（在仓库根目录）：
    python -m src.train --data data/raw/train.csv --folds 5

产出：
    models/baseline_<最优模型>.joblib        训练好的 Pipeline（预处理 + 模型）
    reports/tables/baseline_metrics.json     各模型验证集指标
    reports/tables/baseline_results.csv      同上的表格版（进报告 6.3 节）
    reports/figures/11_baseline_roc_pr.png   ROC / PR 对比图
"""
import argparse
import json

import joblib
import matplotlib

matplotlib.use("Agg")  # 无窗口环境也能出图
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .data import load_raw
from .evaluate import classification_metrics
from .features import (
    build_preprocessor,
    infer_columns,
    select_feature_columns,
    split_data,
    split_xy,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_baseline_models(num_cols, cat_cols):
    """基线三件套：Dummy 是效果下限，LR 可解释，浅层树用于对照非线性。"""
    return {
        "dummy": Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols, scale=False)),
            ("clf", DummyClassifier(strategy="prior", random_state=C.SEED)),
        ]),
        "lr": Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols, scale=True)),
            ("clf", LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=C.SEED,
            )),
        ]),
        "tree": Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols, scale=False)),
            ("clf", DecisionTreeClassifier(
                max_depth=4, min_samples_leaf=100,
                class_weight="balanced", random_state=C.SEED,
            )),
        ]),
    }


def plot_curves(results, y_va, path):
    """小多图：左 ROC、右 PR，三条曲线同一个验证集。"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(y_va, r["prob"])
        axes[0].plot(fpr, tpr, lw=1.8, label=f"{name}（AUC {r['m']['auc']:.3f}）")
        prec, rec, _ = precision_recall_curve(y_va, r["prob"])
        axes[1].plot(rec, prec, lw=1.8, label=f"{name}（PR-AUC {r['m']['pr_auc']:.3f}）")

    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1, label="随机猜测")
    axes[0].set(xlabel="假正率 FPR", ylabel="真正率 TPR", title="验证集 ROC")
    axes[1].axhline(y_va.mean(), ls="--", color="grey", lw=1,
                    label=f"随机基线 {y_va.mean():.2%}")
    axes[1].set(xlabel="召回率 Recall", ylabel="精确率 Precision", title="验证集 PR 曲线")
    for ax in axes:
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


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

    # 用训练集统计量选列（验证集只 transform，不看缺失/常量）
    keep = select_feature_columns(X_tr)
    X_tr, X_va = X_tr[keep], X_va[keep]
    print(f"特征筛选：{df.shape[1] - 2} -> {len(keep)} 列（删高缺失 + 近常量）")
    print(f"训练 {len(X_tr):,} 行（正样本 {y_tr.mean():.2%}），验证 {len(X_va):,} 行，测试集封存")

    num_cols, cat_cols = infer_columns(X_tr)
    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=C.SEED)

    rows, results, best_name, best_model, best_auc = [], {}, None, None, -1.0
    for name, model in build_baseline_models(num_cols, cat_cols).items():
        # n_jobs=1：本机路径含中文，joblib 的 loky 并行会因路径 ASCII 编码报错；
        # 基线顺序跑足够快，D5 调参需要并行时把 JOBLIB_TEMP_FOLDER 指到纯英文路径再开多进程。
        cv_scores = cross_val_score(model, X_tr, y_tr, scoring="roc_auc", cv=cv, n_jobs=1)
        model.fit(X_tr, y_tr)
        prob = model.predict_proba(X_va)[:, 1]
        m = classification_metrics(y_va, prob)
        m.update({
            "experiment": f"E-{name}", "model": name,
            "n_features": len(keep),
            "cv_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_auc_std": round(float(cv_scores.std()), 4),
        })
        rows.append(m)
        results[name] = {"m": m, "prob": prob}
        print(f"[{name:5s}] CV AUC {cv_scores.mean():.4f} ± {cv_scores.std():.4f} | "
              f"验证集 AUC {m['auc']:.4f}  KS {m['ks']:.4f}  PR-AUC {m['pr_auc']:.4f}")

        if m["auc"] > best_auc:
            best_name, best_model, best_auc = name, model, m["auc"]

    model_path = C.MODEL_DIR / f"baseline_{best_name}.joblib"
    joblib.dump(best_model, model_path)

    metrics_path = C.TABLE_DIR / "baseline_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    table = pd.DataFrame(rows)[[
        "experiment", "model", "n_features", "cv_auc_mean", "cv_auc_std",
        "auc", "ks", "pr_auc", "f1", "precision", "recall", "tp", "fp", "fn", "tn",
    ]]
    csv_path = C.TABLE_DIR / "baseline_results.csv"
    table.to_csv(csv_path, index=False, encoding="utf-8-sig")

    fig_path = C.FIGURE_DIR / "11_baseline_roc_pr.png"
    plot_curves(results, y_va, fig_path)

    print("\n" + table.drop(columns=["tp", "fp", "fn", "tn"]).to_string(index=False))
    print(f"\n最优基线：{best_name}（验证集 AUC {best_auc:.4f}）")
    print(f"模型已保存：{model_path}")
    print(f"指标已保存：{metrics_path}")
    print(f"表格已保存：{csv_path}")
    print(f"曲线已保存：{fig_path}")
    print("\n提示：测试集现在还没动过——D7 之前不要打开 test，避免反复调参污染结果。")


def main():
    ap = argparse.ArgumentParser(description="训练基线模型（Dummy / LR / 决策树）")
    ap.add_argument("--data", default=None, help="CSV 路径，默认 data/raw/train.csv")
    ap.add_argument("--folds", type=int, default=5, help="交叉验证折数，默认 5")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
