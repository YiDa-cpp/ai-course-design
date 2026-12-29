# -*- coding: utf-8 -*-
"""D7 最终评估：阈值选择、风险分级、SHAP 解释、错误分析、测试集一次性评估。

用法（仓库根目录）：
    python -m src.evaluate_final

口径约定：
- 阈值与风险等级只用「训练集训练、验证集评估」，测试集不参与任何选择；
- 测试集只在最后打开一次，用于报告 6.2 的最终数字；
- 业务成本：漏判一个坏客户（FN）记为 5，误拒一个好客户（FP）记为 1。
"""
import json
import time
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.metrics import precision_recall_curve, roc_curve

from . import config as C
from .data import load_raw
from .evaluate import classification_metrics
from .feature_engineering import FEATURE_DESCRIPTIONS, fit_feature_set, transform_feature_set
from .features import split_data, split_xy
from .predict import model_features as model_feature_columns

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def load_field_meanings():
    """从字段解释 Excel 取变量名 → 含义，用于图表标签。"""
    try:
        df = pd.read_excel(C.RAW_DIR / "字段解释.xlsx", skiprows=1)
        return {str(r["变量名"]).strip(): str(r["变量解释"]).strip() for _, r in df.iterrows()}
    except Exception:
        return {}


def shap_member(model):
    """取用于 SHAP 解释的树模型成员，并给出显示名。

    - 多随机种子集成：取第一个 LightGBM 成员；
    - 软投票融合：优先取名为 lgbm 的成员，否则取第一个；
    - 单模型：本体。
    """
    if hasattr(model, "models_") and model.models_:
        return model.models_[0], "多随机种子集成 · 第 1 个 LightGBM 成员"
    if hasattr(model, "named_estimators_"):
        est = model.named_estimators_
        if "lgbm" in est:
            return est["lgbm"], "软投票融合 · LightGBM 成员"
        return next(iter(est.values())), "软投票融合 · 第一个成员"
    return model, "最终模型本体"


def top_contributions(sv_row, columns, frame_row, meanings, top_n=8):
    """单条样本的 top-n SHAP 贡献，供展示页个体解释切换器使用。"""
    series = pd.Series(np.asarray(sv_row, dtype=float), index=columns)
    order = series.abs().sort_values(ascending=False).index[:top_n]
    out = []
    for name in order:
        meaning = meanings.get(name) or FEATURE_DESCRIPTIONS.get(name) or name
        val = frame_row[name]
        out.append(
            {
                "feature": str(name),
                "meaning": str(meaning),
                "value": None if pd.isna(val) else float(val),
                "shap": float(series[name]),
            }
        )
    return out


def scan_thresholds(y, prob, cost_fn=C.COST_FN, cost_fp=C.COST_FP):
    rows = []
    for t in np.round(np.arange(0.05, 0.901, 0.01), 2):
        pred = (prob >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        approved = tn + fn
        rows.append(
            {
                "阈值": float(t),
                "拒贷数": tp + fp,
                "通过率": approved / len(y),
                "通过样本逾期率": fn / max(approved, 1),
                "召回率": tp / max(tp + fn, 1),
                "精确率": tp / max(tp + fp, 1),
                "F1": 2 * tp / max(2 * tp + fp + fn, 1),
                "成本": cost_fn * fn + cost_fp * fp,
                "坏客户漏过数": fn,
                "好客户误拒数": fp,
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values("阈值").reset_index(drop=True)


def pick_points(df, conservative_rate=0.05, aggressive_rate=0.12):
    """保守 / 均衡 / 激进三个操作点（按放贷后坏账率容忍度定义）。

    - 保守：通过样本逾期率 ≤ 5% 时尽量多放（严审）
    - 均衡：期望成本最小
    - 激进：通过样本逾期率 ≤ 12% 时尽量多放（宽松）
    """
    balanced = df.loc[df["成本"].idxmin()]

    ok = df[df["通过样本逾期率"] <= conservative_rate]
    conservative = ok.loc[ok["通过率"].idxmax()] if len(ok) else df.iloc[0]

    ok2 = df[df["通过样本逾期率"] <= aggressive_rate]
    aggressive = ok2.loc[ok2["通过率"].idxmax()] if len(ok2) else df.iloc[-1]
    return {"保守": conservative, "均衡": balanced, "激进": aggressive}


def risk_table(y, prob, thresholds):
    def grade(p):
        if p >= thresholds["A"]:
            return "A"
        if p >= thresholds["B"]:
            return "B"
        if p >= thresholds["C"]:
            return "C"
        return "D"

    df = pd.DataFrame({"y": y, "prob": prob, "grade": [grade(p) for p in prob]})
    g = df.groupby("grade").agg(人数=("y", "size"), 平均概率=("prob", "mean"), 实际逾期率=("y", "mean"))
    g["人数占比"] = g["人数"] / len(df)
    return g.reindex(["A", "B", "C", "D"]).reset_index()


def plot_threshold(df, points, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), sharex=True)

    ax1.plot(df["阈值"], df["召回率"] * 100, label="召回率（坏客户拦截率）", color="#C44E52")
    ax1.plot(df["阈值"], df["精确率"] * 100, label="精确率（拒贷命中率）", color="#4C72B0")
    ax1.plot(df["阈值"], df["通过率"] * 100, label="通过率", color="#55A868")
    ax1.set_xlabel("判定阈值（概率 ≥ 阈值 → 拒贷）")
    ax1.set_ylabel("百分比（%）")
    ax1.set_title("阈值 vs 召回 / 精确 / 通过率")
    ax1.grid(alpha=0.3)
    ax1.set_ylim(0, 108)
    for name, p in points.items():
        ax1.axvline(p["阈值"], ls="--", lw=1, color="#777777")

    ax2.plot(df["阈值"], df["成本"], label="期望成本 5×FN + FP", color="#8172B2")
    ax2.set_xlabel("判定阈值")
    ax2.set_ylabel("期望成本")
    ax2.set_title("阈值 vs 业务成本与放贷坏账率")
    ax2.grid(alpha=0.3)
    ax2b = ax2.twinx()
    ax2b.plot(df["阈值"], df["通过样本逾期率"] * 100, label="通过样本逾期率", color="#DD8452", ls="--")
    ax2b.set_ylabel("通过样本逾期率（%）")
    for name, p in points.items():
        ax2.axvline(p["阈值"], ls="--", lw=1, color="#777777")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    h3, l3 = ax2b.get_legend_handles_labels()
    fig.legend(h1 + h2 + h3, l1 + l2 + l3, loc="lower center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, -0.03))
    note = "　｜　".join(
        f"{name} t={p['阈值']:.2f}（通过率 {p['通过率']:.0%}，坏账率 {p['通过样本逾期率']:.1%}）"
        for name, p in points.items()
    )
    fig.text(0.5, -0.10, note, ha="center", fontsize=8, color="#333333")
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_grades(g, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    colors = ["#C44E52", "#DD8452", "#4C72B0", "#55A868"]
    bars = ax.bar(g["grade"], g["实际逾期率"] * 100, color=colors, width=0.6)
    for b, r in zip(bars, g["实际逾期率"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{r:.1%}", ha="center", fontsize=9)
    ax.axhline(0.1946 * 100, ls="--", color="#333333", lw=1)
    ax.text(3.3, 0.1946 * 100 + 0.8, "全样本 19.5%", ha="right", fontsize=8)
    ax.set_ylabel("实际逾期率（%）")
    ax.set_xlabel("风险等级（A 最高 → D 最低）")
    ax.set_title("风险分级校验：等级越高，实际逾期率越高")
    ax.grid(axis="y", alpha=0.3)
    for gname, share in zip(g["grade"], g["人数占比"]):
        ax.text(gname, 1, f"{share:.0%}", ha="center", fontsize=8, color="white")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_shap_global(sv, names, path):
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)[-15:]
    fig, ax = plt.subplots(figsize=(10.2, 6.0))
    ax.barh([f"{names[i]}" for i in order], mean_abs[order], color="#4C72B0")
    ax.set_xlabel("平均 |SHAP|（对违约 log-odds 的影响）")
    ax.set_title("全局特征重要性（验证集 SHAP）")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_waterfall(explanation, path, title):
    shap.plots.waterfall(explanation, max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8.2, 5.0)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    C.ensure_dirs()
    t0 = time.time()
    df = load_raw()
    train_df, valid_df, test_df = split_data(df)
    X_tr, y_tr = split_xy(train_df)
    X_va, y_va = split_xy(valid_df)
    X_te, y_te = split_xy(test_df)
    keep, X_tr = fit_feature_set(X_tr)
    X_va = transform_feature_set(X_va, keep)
    X_te = transform_feature_set(X_te, keep)
    pd.DataFrame({"特征": keep, "类型": ["领域衍生" if c.startswith("fe_") else "原始" for c in keep]}).to_csv(
        C.TABLE_DIR / "feature_list.csv", index=False, encoding="utf-8-sig"
    )
    meanings = load_field_meanings()
    nice = {
        c: (f"{c} {meanings[c] if meanings.get(c) else FEATURE_DESCRIPTIONS.get(c, '')}".strip())
        for c in X_va.columns
    }
    n_raw = sum(1 for c in keep if not c.startswith("fe_"))
    n_domain = len(keep) - n_raw

    print("=" * 64)
    print(
        f"训练 {len(X_tr):,} / 验证 {len(X_va):,} / 测试 {len(X_te):,}，"
        f"特征 {X_tr.shape[1]}（原始 {n_raw} + 领域衍生 {n_domain}）"
    )

    # ---------- 1. 验证集上做阈值选择 ----------
    model = joblib.load(C.MODEL_DIR / "final_model.joblib")  # D6 选出的最终模型，只在训练集上训练
    expected = model_feature_columns(model)
    if expected and list(expected) != list(keep):
        raise ValueError("final_model.joblib 的特征列与本次特征工程不一致，请先重新运行 src.compare_models")
    prob_va = model.predict_proba(X_va)[:, 1]
    scan = scan_thresholds(y_va.values, prob_va)
    points = pick_points(scan)
    scan.to_csv(C.TABLE_DIR / "threshold_analysis.csv", index=False, encoding="utf-8-sig")
    plot_threshold(scan, points, C.FIGURE_DIR / "14_threshold_cost.png")

    print("\n[1/5] 阈值三档（验证集）")
    for name, p in points.items():
        print(
            f"  {name:<3} t={p['阈值']:.2f}  通过率 {p['通过率']:.1%}  通过样本逾期率 {p['通过样本逾期率']:.1%}  "
            f"召回 {p['召回率']:.1%}  精确 {p['精确率']:.1%}  成本 {p['成本']:.0f}"
        )
    balanced_t = float(points["均衡"]["阈值"])
    m_bal = classification_metrics(y_va.values, prob_va, threshold=balanced_t)
    print(f"  均衡点指标：AUC {m_bal['auc']:.4f} / KS {m_bal['ks']:.4f} / F1 {m_bal['f1']:.4f}")

    # ---------- 2. 风险分级（分位数切分） ----------
    q = np.quantile(prob_va, [0.50, 0.80, 0.95])
    thresholds = {"A": float(q[2]), "B": float(q[1]), "C": float(q[0])}
    grades = risk_table(y_va.values, prob_va, thresholds)
    grades.to_csv(C.TABLE_DIR / "risk_grades.csv", index=False, encoding="utf-8-sig")
    plot_grades(grades, C.FIGURE_DIR / "15_risk_grades.png")
    print("\n[2/5] 风险分级阈值：" + "，".join(f"{k}≥{v:.3f}" for k, v in thresholds.items()))
    print(grades.to_string(index=False))

    # ---------- 3. SHAP ----------
    rng = np.random.RandomState(C.SEED)
    idx = rng.choice(len(X_va), size=min(500, len(X_va)), replace=False)
    X_sample = X_va.iloc[idx].reset_index(drop=True)
    member, member_note = shap_member(model)
    explainer = shap.TreeExplainer(member)
    sv = explainer.shap_values(X_sample)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv, dtype=float)
    if sv.ndim == 3:
        sv = sv[:, :, -1]
    names = [nice[c] for c in X_sample.columns]
    plot_shap_global(sv, names, C.FIGURE_DIR / "16_shap_global.png")

    base = explainer.expected_value
    if isinstance(base, (list, np.ndarray)):
        base = float(np.ravel(base)[-1])
    high_i = int(np.argmax(prob_va[idx]))
    low_i = int(np.argmin(prob_va[idx]))
    exp_high = shap.Explanation(
        values=sv[high_i],
        base_values=base,
        data=X_sample.iloc[high_i].values,
        feature_names=names,
    )
    exp_low = shap.Explanation(
        values=sv[low_i],
        base_values=base,
        data=X_sample.iloc[low_i].values,
        feature_names=names,
    )
    plot_waterfall(exp_high, C.FIGURE_DIR / "17_shap_waterfall_high.png", "个体 SHAP（log-odds 贡献）：被判 A 档的高风险客户")
    plot_waterfall(exp_low, C.FIGURE_DIR / "18_shap_waterfall_low.png", "个体 SHAP（log-odds 贡献）：被判 D 档的低风险客户")

    # 展示页“个体解释切换器”用的样本集：最高/最低 + 若干分位点
    prob_sample = prob_va[idx]
    quant_idx = [int(np.argmin(np.abs(prob_sample - np.quantile(prob_sample, q)))) for q in (0.85, 0.55, 0.25)]
    demo_indices = []
    for i in [high_i, *quant_idx, low_i]:
        if i not in demo_indices:
            demo_indices.append(i)
    labels = ["高风险样本（A 档）", "较高风险（85 分位）", "中等风险（55 分位）", "较低风险（25 分位）", "低风险样本（D 档）"]
    cases = []
    for label, i in zip(labels, demo_indices):
        cases.append(
            {
                "label": label,
                "prob": float(prob_sample[i]),
                "top": top_contributions(sv[i], list(X_sample.columns), X_sample.iloc[i], meanings, top_n=8),
            }
        )
    shap_demo = {
        "base_value": float(base),
        "member": member_note,
        "cases": cases,
    }
    with open(C.TABLE_DIR / "shap_demo.json", "w", encoding="utf-8") as f:
        json.dump(shap_demo, f, ensure_ascii=False, indent=2, default=float)

    mean_abs = np.abs(sv).mean(axis=0)
    imp = pd.DataFrame({"特征": names, "特征名": list(X_sample.columns), "平均|SHAP|": mean_abs}).sort_values(
        "平均|SHAP|", ascending=False
    )
    imp.to_csv(C.TABLE_DIR / "shap_top_features.csv", index=False, encoding="utf-8-sig")

    # 特征重要性图（图 20）：用平均 |SHAP| 排序 Top15
    fig, ax = plt.subplots(figsize=(10.2, 6.0))
    order = imp.head(15).iloc[::-1]
    colors = ["#0e8f7e" if n.startswith("fe_") else "#1f5fd6" for n in order["特征名"]]
    ax.barh(order["特征"], order["平均|SHAP|"], color=colors)
    ax.set_xlabel("平均 |SHAP|（对违约 log-odds 的影响）")
    ax.set_title("最终模型 Top15 重要特征（青色为领域衍生特征）")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURE_DIR / "20_feature_importance.png", dpi=160)
    plt.close(fig)
    print("\n[3/5] SHAP Top5：" + "、".join(imp["特征"].head(5)))

    # ---------- 4. 错误分析 ----------
    va = X_va.copy()
    va["user_id"] = valid_df[C.ID_COL].values
    va["y"] = y_va.values
    va["prob"] = prob_va
    va["pred"] = (prob_va >= balanced_t).astype(int)
    fp = va[(va["y"] == 0) & (va["pred"] == 1)].sort_values("prob", ascending=False)
    fn = va[(va["y"] == 1) & (va["pred"] == 0)].sort_values("prob")
    cols = ["user_id", "y", "prob", "x_002", "x_139", "x_152", "x_188", "x_125", "x_142"]
    cols = [c for c in cols if c in va.columns]
    err = pd.concat(
        [
            fp[cols].head(5).assign(类型="FP 好客户被误拒"),
            fn[cols].head(5).assign(类型="FN 坏客户被放过"),
        ]
    )
    err.to_csv(C.TABLE_DIR / "error_cases.csv", index=False, encoding="utf-8-sig")
    print(f"\n[4/5] 错误分析：FP {len(fp)} 条 / FN {len(fn)} 条，已存 error_cases.csv")

    # ---------- 5. 训练+验证重训，测试集只评估一次 ----------
    prod = clone(model)
    prod.fit(pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va]))
    joblib.dump(prod, C.MODEL_DIR / "final_model_full.joblib")

    prob_te = prod.predict_proba(X_te)[:, 1]
    m_test = classification_metrics(y_te.values, prob_te, threshold=balanced_t)
    # 测试集逐样本预测（展示页交互式 ROC / PR 曲线直接读取，避免站点重复推理）
    pd.DataFrame({"user_id": test_df[C.ID_COL].values, "y": y_te.values, "prob": prob_te}).to_csv(
        C.TABLE_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    fpr, tpr, _ = roc_curve(y_te, prob_te)
    axes[0].plot(fpr, tpr, color="#4C72B0", lw=1.6, label=f"最终模型（AUC {m_test['auc']:.3f}）")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#999999", lw=1)
    axes[0].set_xlabel("假正率 FPR")
    axes[0].set_ylabel("真正率 TPR")
    axes[0].set_title("测试集 ROC")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    prec, rec, _ = precision_recall_curve(y_te, prob_te)
    axes[1].plot(rec, prec, color="#DD8452", lw=1.6, label=f"PR-AUC {m_test['pr_auc']:.3f}")
    axes[1].axhline(y_te.mean(), ls="--", color="#999999", lw=1, label=f"随机基线 {y_te.mean():.1%}")
    axes[1].set_xlabel("召回率 Recall")
    axes[1].set_ylabel("精确率 Precision")
    axes[1].set_title("测试集 PR")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURE_DIR / "19_test_roc_pr.png", dpi=160)
    plt.close(fig)

    print(
        f"\n[5/5] 测试集（一次性）：AUC {m_test['auc']:.4f} / KS {m_test['ks']:.4f} / "
        f"PR-AUC {m_test['pr_auc']:.4f} / F1 {m_test['f1']:.4f}（阈值 {balanced_t:.2f}）"
    )

    mc_note = {}
    mc_path = C.TABLE_DIR / "model_comparison.json"
    if mc_path.exists():
        try:
            mc_note = json.loads(mc_path.read_text(encoding="utf-8"))
        except Exception:
            mc_note = {}
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "final_model": mc_note.get("best_model", "最终模型"),
        "n_features": len(keep),
        "n_raw_features": n_raw,
        "n_domain_features": n_domain,
        "thresholds": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in points.items()},
        "balanced_threshold": balanced_t,
        "risk_thresholds": thresholds,
        "valid_metrics": m_bal,
        "test_metrics": m_test,
        "test_approval_rate": float((y_te.values[prob_te < balanced_t]).size / len(y_te)),
        "test_approved_default_rate": float(
            ((y_te.values == 1) & (prob_te < balanced_t)).sum() / max((prob_te < balanced_t).sum(), 1)
        ),
    }
    with open(C.TABLE_DIR / "final_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)

    print(f"\n表：threshold_analysis.csv / risk_grades.csv / shap_top_features.csv / error_cases.csv / final_metrics.json")
    print(f"图：14–20；模型：final_model.joblib / final_model_full.joblib")
    print(f"总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
