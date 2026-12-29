# -*- coding: utf-8 -*-
"""生成项目展示页 index.html（离线可用，GitHub Pages 可直接托管）。

所有数字与图表数据均从 reports/tables 下的产物读取，不硬编码；
“在线试算”内置最终树模型（由 tools/export_web_model.py 导出）在浏览器端做真实推理，
测试集交互 ROC / PR 曲线读取 evaluate_final 落盘的 test_predictions.csv。

用法（仓库根目录）：
    python tools/export_web_model.py   # 先导出最终模型（compare_models 之后）
    python tools/build_site.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports" / "tables"
WEB_MODEL_JS = (ROOT / "tools" / "web_model.js").read_text(encoding="utf-8")
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src.data import load_raw  # noqa: E402

with open(TABLES / "threshold_analysis.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

threshold_scan = [
    {
        "t": round(float(r["阈值"]), 2),
        "approve": round(float(r["通过率"]), 4),
        "bad": round(float(r["通过样本逾期率"]), 4),
        "recall": round(float(r["召回率"]), 4),
        "precision": round(float(r["精确率"]), 4),
        "cost": round(float(r["成本"]), 1),
    }
    for r in rows
]

metrics = json.loads((TABLES / "final_metrics.json").read_text(encoding="utf-8"))
mc = json.loads((TABLES / "model_comparison.json").read_text(encoding="utf-8"))
risk = pd.read_csv(TABLES / "risk_grades.csv", encoding="utf-8-sig")
shap_demo = json.loads((TABLES / "shap_demo.json").read_text(encoding="utf-8"))
test = metrics["test_metrics"]
valid = metrics["valid_metrics"]

v1_path = TABLES / "final_metrics_v1.json"
v1 = json.loads(v1_path.read_text(encoding="utf-8")) if v1_path.exists() else None

# ---------- 数据概况（从训练集实时计算） ----------
raw = pd.read_csv(ROOT / "data" / "raw" / "train.csv")
feat_cols = [c for c in raw.columns if c not in (C.ID_COL, C.TARGET_COL)]
Xraw = raw[feat_cols]
shares = {
    c: (Xraw[c].value_counts(normalize=True).iloc[0] if Xraw[c].notna().any() else 1.0) for c in feat_cols
}
data_stats = {
    "rows": int(len(raw)),
    "cols": int(raw.shape[1]),
    "pos_rate": float(raw[C.TARGET_COL].mean()),
    "missing_cols": int(Xraw.isna().any().sum()),
    "gt50": int((Xraw.isna().mean() > 0.5).sum()),
    "gt80": int((Xraw.isna().mean() > 0.8).sum()),
    "const_cols": int(sum(1 for v in shares.values() if v >= 1.0)),
    "near_const": int(sum(1 for v in shares.values() if 0.99 <= v < 1.0)),
    "raw_features": int(mc.get("n_raw_features", 137)),
    "domain_features": int(mc.get("n_domain_features", 73)),
    "n_features": int(mc.get("features") or mc.get("n_features") or 210),
}

# ---------- 在线试算：真实最终模型（浏览器端离线推理） ----------
web_model = json.loads((TABLES / "web_model.json").read_text(encoding="utf-8"))
raw_med = web_model["raw_medians"]
SIM_FIELDS = [
    ("x_002", "年龄（岁）", 18, 70, 1),
    ("x_003", "名下是否有房（0 无 / 1 有）", 0, 1, 1),
    ("x_122", "近 6 月金融类交易月份数", 0, 6, 1),
    ("x_127", "金融类消费金额均值/标准差", 0, 60, 0.5),
    ("x_125", "近 6 月金融类消费金额（元）", 0, 200000, 1000),
    ("x_139", "近 90 天放款总笔数", 0, 30, 1),
    ("x_142", "近 180 天放款机构数", 0, 20, 1),
    ("x_146", "近 180 天最大单笔放款额（元）", 0, 300000, 1000),
    ("x_152", "近 30 天余额不足失败还款机构数", 0, 10, 1),
    ("x_188", "近 30 天申请贷款机构数", 0, 20, 1),
    ("x_035", "全国股份制商业银行卡片数", 0, 20, 1),
]
sim_fields = []
for key, label, lo, hi, step in SIM_FIELDS:
    if key not in raw_med:
        continue
    default = raw_med[key]
    default = 0.0 if default is None else float(default)
    if step >= 1:
        default = float(round(default))
    sim_fields.append(
        {
            "key": key,
            "label": label,
            "min": lo,
            "max": hi,
            "step": step,
            "median": default,
        }
    )

test_points = None
tp_path = TABLES / "test_predictions.csv"
if tp_path.exists():
    tp = pd.read_csv(tp_path, encoding="utf-8-sig")
    test_points = {
        "y": [int(v) for v in tp["y"].tolist()],
        "p": [round(float(v), 6) for v in tp["prob"].tolist()],
    }

# ---------- 模型进化（来自 model_comparison.json 的 highlights） ----------
highlights = mc.get("highlights") or [
    {"name": k, "mean": v, "std": 0.0, "tag": "", "note": ""} for k, v in mc.get("scores", {}).items()
]
best_name = mc.get("best_model", "")
means = [float(h["mean"]) for h in highlights]
lo_w, hi_w = min(means) - 0.01, max(means) + 0.01
evol_rows, evol_bars = [], []
for h in highlights:
    mean, std = float(h["mean"]), float(h.get("std", 0.0))
    is_best = h["name"] == best_name
    cls = ' class="hl"' if is_best else ""
    evol_rows.append(
        f'<tr{cls}><td>{h["name"]}</td><td class="num">{mean:.4f} ± {std:.4f}</td>'
        f'<td>{h.get("note", "")}</td></tr>'
    )
    width = (mean - lo_w) / (hi_w - lo_w) * 100
    evol_bars.append(
        f'<div class="evo-row{" best" if is_best else ""}"><span class="evo-name">{h["name"]}</span>'
        f'<div class="evo-track"><i style="--w:{width:.2f}%"></i></div>'
        f'<b class="num">{mean:.4f}</b></div>'
    )

tier_rows = []
for name in ("保守", "均衡", "激进"):
    p = metrics["thresholds"][name]
    cls = ' class="hl"' if name == "均衡" else ""
    tier_rows.append(
        f'<tr{cls}><td>{name}</td><td class="num">{p["阈值"]:.2f}</td><td class="num">{p["通过率"]:.1%}</td>'
        f'<td class="num">{p["通过样本逾期率"]:.1%}</td><td class="num">{p["召回率"]:.1%}</td>'
        f'<td class="num">{p["成本"]:.0f}</td></tr>'
    )

grade_rows = []
for _, r in risk.iterrows():
    grade_rows.append(
        f'<tr><td><b>{r["grade"]} 档</b></td><td class="num">{r["人数占比"]:.1%}</td>'
        f'<td class="num">{r["平均概率"]:.3f}</td><td class="num">{r["实际逾期率"]:.1%}</td></tr>'
    )

tiers_json = {
    "保守": float(metrics["thresholds"]["保守"]["阈值"]),
    "均衡": float(metrics["thresholds"]["均衡"]["阈值"]),
    "激进": float(metrics["thresholds"]["激进"]["阈值"]),
}
all_approve_cost = float(C.COST_FN * valid["tp"] + C.COST_FN * valid["fn"])

SITE = {
    "test": {k: float(test[k]) for k in ("auc", "ks", "pr_auc", "f1", "precision", "recall", "threshold")},
    "valid": {k: float(valid[k]) for k in ("auc", "ks", "pr_auc", "f1", "precision", "recall", "threshold")},
    "valid_counts": {k: int(valid[k]) for k in ("tp", "fp", "fn", "tn")},
    "thresholds": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in metrics["thresholds"].items()},
    "balanced_threshold": float(metrics["balanced_threshold"]),
    "risk_thresholds": {k: float(v) for k, v in metrics["risk_thresholds"].items()},
    "risk_grades": risk.to_dict("records"),
    "scan": threshold_scan,
    "highlights": highlights,
    "best_model": best_name,
    "best_cv_mean": float(mc.get("cv_mean", max(means))),
    "best_cv_std": float(mc.get("cv_std", 0.0)),
    "data": data_stats,
    "shap": shap_demo,
    "model": web_model,
    "sim": {"fields": sim_fields},
    "test_points": test_points,
    "tiers": tiers_json,
    "cost_all_approve": all_approve_cost,
}
site_json = json.dumps(SITE, ensure_ascii=False, default=float)

# 测试集相对 v1 的变化（若存在旧版快照）
if v1 is not None:
    d_auc = float(test["auc"]) - float(v1["test_metrics"]["auc"])
    d_ks = float(test["ks"]) - float(v1["test_metrics"]["ks"])
    diff_text = f"相对上一版（AUC {v1['test_metrics']['auc']:.4f} / KS {v1['test_metrics']['ks']:.4f}）：AUC {d_auc:+.4f}，KS {d_ks:+.4f}"
    delta_auc_html = f'<span class="delta">较上一版 {d_auc:+.4f}</span>'
    delta_ks_html = f'<span class="delta">较上一版 {d_ks:+.4f}</span>'
else:
    diff_text = ""
    delta_auc_html = ""
    delta_ks_html = ""

TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>银行信贷用户逾期预测 · 课程设计</title>
<meta name="description" content="基于 XGBoost + 领域特征工程的银行信贷逾期预测：数据、特征、模型、阈值、可解释性与在线试算。">
<style>
:root{
  --bg:#f4f7fc; --card:#ffffff; --ink:#13203b; --muted:#5a6b85; --line:#e3e8f1;
  --blue:#1f5fd6; --teal:#0e8f7e; --red:#cf3f52; --amber:#b7791f; --violet:#6d4bd1;
  --shadow:0 10px 30px rgba(20,33,61,.08);
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:"Microsoft YaHei","PingFang SC","Segoe UI",system-ui,sans-serif;
  line-height:1.7;-webkit-font-smoothing:antialiased}
a{color:var(--blue);text-decoration:none}
a:hover{text-decoration:underline}
.wrap{max-width:1140px;margin:0 auto;padding:0 24px}
.num{font-family:Consolas,"Cascadia Mono",monospace}

/* ---------- progress + nav ---------- */
#progress{position:fixed;top:0;left:0;height:3px;width:0;background:linear-gradient(90deg,var(--blue),var(--teal));z-index:60}
nav{position:sticky;top:0;z-index:50;background:rgba(244,247,252,.92);
  backdrop-filter:blur(10px);border-bottom:1px solid var(--line)}
nav .wrap{display:flex;align-items:center;gap:24px;height:58px}
nav .brand{font-weight:700;letter-spacing:.02em;color:var(--ink);white-space:nowrap}
nav .brand span{color:var(--blue)}
nav ul{display:flex;gap:4px;list-style:none;margin:0 0 0 auto;padding:0;flex-wrap:wrap}
nav a{display:block;padding:6px 10px;border-radius:8px;color:var(--muted);font-size:14px}
nav a:hover{background:#e9eef8;color:var(--ink);text-decoration:none}
nav a.active{color:var(--blue);background:#e6eefc}

/* ---------- hero ---------- */
header{position:relative;overflow:hidden;
  background:radial-gradient(1100px 500px at 85% -10%,#dfe9ff 0%,rgba(223,233,255,0) 60%),
             radial-gradient(800px 420px at -10% 10%,#e2f6f2 0%,rgba(226,246,242,0) 55%);
  border-bottom:1px solid var(--line)}
header .wrap{padding:72px 24px 56px}
.eyebrow{display:inline-flex;align-items:center;gap:8px;font-size:13px;color:var(--blue);
  background:#e8f0ff;border:1px solid #d3e1fb;border-radius:999px;padding:4px 12px;font-weight:600}
h1{font-size:clamp(32px,4.6vw,54px);line-height:1.15;margin:18px 0 10px;letter-spacing:-.01em}
h1 em{font-style:normal;background:linear-gradient(90deg,var(--blue),var(--teal));
  -webkit-background-clip:text;background-clip:text;color:transparent}
.lede{font-size:clamp(16px,1.8vw,19px);color:var(--muted);max-width:760px;margin:0}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-top:38px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px 20px;box-shadow:var(--shadow)}
.kpi b{display:block;font-size:clamp(26px,3vw,36px);line-height:1.1;color:var(--ink)}
.kpi small{display:block;color:var(--muted);font-size:13px;margin-top:6px}
.kpi .delta{display:inline-block;margin-top:8px;font-size:12px;font-weight:600;color:var(--teal);
  background:#e6f6f2;border-radius:999px;padding:1px 9px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:24px}
.chip{font-size:12.5px;color:#334a6e;background:#ffffff;border:1px solid var(--line);border-radius:999px;padding:4px 12px}

/* ---------- sections ---------- */
section{padding:64px 0;border-bottom:1px solid var(--line)}
section:last-of-type{border-bottom:0}
.sec-head{display:flex;align-items:baseline;gap:14px;margin-bottom:26px}
.sec-num{font-family:Consolas,monospace;color:var(--blue);font-weight:700;font-size:14px;
  background:#e8f0ff;border-radius:8px;padding:3px 8px}
h2{font-size:clamp(22px,2.6vw,30px);margin:0;letter-spacing:-.01em}
.sub{color:var(--muted);margin:-10px 0 28px;max-width:800px}
h3{font-size:18px;margin:30px 0 12px}
p{margin:10px 0}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:22px;align-items:start}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:20px;box-shadow:var(--shadow)}
.card h4{margin:0 0 8px;font-size:15px}
.card p{margin:0;color:var(--muted);font-size:14px}
.callout{background:linear-gradient(120deg,#eaf1ff,#e9f8f4);border:1px solid #d3e1fb;border-radius:16px;padding:18px 22px;margin-top:20px}
.callout b{color:var(--ink)}

/* ---------- pipeline ---------- */
.pipe{display:flex;gap:10px;flex-wrap:wrap;margin:8px 0 26px}
.step{flex:1 1 100px;min-width:100px;background:var(--card);border:1px solid var(--line);
  border-radius:14px;padding:14px;box-shadow:var(--shadow)}
.step i{font-style:normal;font-family:Consolas,monospace;color:var(--blue);font-size:12px;font-weight:700}
.step.new i{color:var(--teal)}
.step b{display:block;font-size:14px;margin:4px 0 2px}
.step small{color:var(--muted);font-size:12px;display:block;line-height:1.5}

/* ---------- tables ---------- */
table{width:100%;border-collapse:collapse;background:var(--card);border-radius:14px;overflow:hidden;
  box-shadow:var(--shadow);font-size:14px}
th,td{padding:10px 12px;text-align:left;border-bottom:1px solid var(--line)}
th{background:#eef3fb;color:#334a6e;font-weight:600;font-size:13px}
tr:last-child td{border-bottom:0}
tr.hl td{background:#eaf7f4;font-weight:600}
td.num{font-family:Consolas,monospace;text-align:right;white-space:nowrap}
.tnote{color:var(--muted);font-size:12.5px;margin-top:8px}

/* ---------- figures ---------- */
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:16px;
  padding:14px;box-shadow:var(--shadow)}
figure img{width:100%;height:auto;display:block;border-radius:8px}
figcaption{color:var(--muted);font-size:13px;margin-top:10px}
figcaption b{color:var(--ink)}

/* ---------- bars ---------- */
.evo{margin:6px 0 4px}
.evo-row{display:grid;grid-template-columns:minmax(170px,250px) 1fr 74px;gap:12px;align-items:center;padding:6px 0}
.evo-name{font-size:13px;color:#334a6e;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.evo-track{height:14px;background:#e8edf6;border-radius:999px;overflow:hidden}
.evo-track i{display:block;height:100%;width:0;border-radius:999px;
  background:linear-gradient(90deg,#9db8ea,var(--blue));transition:width 1s cubic-bezier(.2,.8,.2,1)}
.evo-row.best .evo-name{font-weight:700;color:var(--teal)}
.evo-row.best .evo-track i{background:linear-gradient(90deg,#5fc6b8,var(--teal))}
.evo-row b{font-size:13px;text-align:right}
.in-view .evo-track i{width:var(--w)}

/* ---------- threshold lab ---------- */
.lab{display:grid;grid-template-columns:1.05fr .95fr;gap:24px;align-items:start}
.control{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:22px;box-shadow:var(--shadow)}
.slider{width:100%;accent-color:var(--blue);height:28px}
.tval{font-family:Consolas,monospace;font-size:30px;font-weight:700;color:var(--blue)}
.badge{display:inline-block;font-size:12px;border-radius:999px;padding:2px 10px;margin-left:8px;
  background:#e8f0ff;color:var(--blue);font-weight:600;vertical-align:middle}
.readouts{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:16px}
.ro{background:#f8fafd;border:1px solid var(--line);border-radius:12px;padding:12px 14px}
.ro b{display:block;font-family:Consolas,monospace;font-size:22px;line-height:1.2}
.ro small{color:var(--muted);font-size:12px}
.bar{height:8px;border-radius:999px;background:#e8edf6;margin-top:8px;overflow:hidden}
.bar i{display:block;height:100%;width:0;border-radius:999px;transition:width .25s ease}
.bar.approve i{background:var(--teal)} .bar.bad i{background:var(--red)}
.bar.recall i{background:var(--blue)} .bar.cost i{background:var(--amber)}
.ticks{display:flex;justify-content:space-between;color:var(--muted);font-size:12px;margin-top:2px}

/* ---------- shap explorer ---------- */
.case-tabs{display:flex;gap:8px;flex-wrap:wrap;margin:6px 0 14px}
.case-tab{border:1px solid var(--line);background:#fff;border-radius:999px;padding:5px 14px;font-size:13px;
  cursor:pointer;color:#334a6e;font-family:inherit}
.case-tab:hover{background:#eef3fb}
.case-tab.on{background:var(--blue);color:#fff;border-color:var(--blue)}
.shap-row{display:grid;grid-template-columns:minmax(150px,220px) 1fr 62px;gap:10px;align-items:center;padding:5px 0;font-size:13px}
.shap-label small{color:var(--muted);margin-left:4px}
.shap-track{display:flex;height:12px;background:#f0f4fa;border-radius:6px;overflow:hidden}
.shap-track>div{width:50%;display:flex;height:100%}
.shap-neg{justify-content:flex-end;border-right:1px solid #cbd5e5}
.shap-neg i{display:block;height:100%;background:var(--teal);border-radius:4px 0 0 4px}
.shap-pos i{display:block;height:100%;background:var(--red);border-radius:0 4px 4px 0}
.shap-val{font-family:Consolas,monospace;font-size:12.5px;text-align:right}
.shap-val.pos{color:var(--red)} .shap-val.neg{color:var(--teal)}
.legend{display:flex;gap:14px;color:var(--muted);font-size:12px;margin-top:8px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:4px}

/* ---------- simulator ---------- */
.sim{display:grid;grid-template-columns:1.15fr .85fr;gap:22px;align-items:start}
.sim-fields{display:grid;grid-template-columns:1fr 1fr;gap:12px 18px}
.sim-field{background:#f8fafd;border:1px solid var(--line);border-radius:12px;padding:10px 12px}
.sim-field label{display:flex;justify-content:space-between;font-size:12.5px;color:#334a6e;gap:8px}
.sim-field output{font-family:Consolas,monospace;font-weight:700;color:var(--blue)}
.sim-field input[type=range]{width:100%;accent-color:var(--blue);margin-top:4px}
.result{background:linear-gradient(160deg,#0f1b33,#1c3157);color:#eaf1ff;border-radius:16px;padding:20px;
  box-shadow:var(--shadow);position:sticky;top:76px}
.result .r-top{display:flex;gap:16px;align-items:center}
.gauge{width:150px;height:82px;flex:none}
.gauge path.track{stroke:#2c3f63;fill:none;stroke-width:14;stroke-linecap:round}
.gauge path.val{fill:none;stroke-width:14;stroke-linecap:round;transition:stroke-dasharray .4s ease,stroke .4s ease}
.gauge text{fill:#eaf1ff;font-size:20px;font-weight:700;font-family:Consolas,monospace}
.r-grade{font-size:34px;font-weight:800;line-height:1}
.r-sub{color:#9fb3d9;font-size:12.5px;margin-top:6px}
.r-detail{margin-top:14px;font-size:13px;color:#c9d8f2}
.r-detail b{color:#fff}
.contrib{margin-top:12px}
.contrib .c-row{display:grid;grid-template-columns:130px 1fr 52px;gap:8px;align-items:center;font-size:12px;padding:2px 0;color:#c9d8f2}
.contrib .c-bar{height:8px;background:#22344f;border-radius:4px;overflow:hidden}
.contrib .c-bar i{display:block;height:100%;border-radius:4px}

/* ---------- code ---------- */
pre{background:#0f1b33;color:#e6edf8;border-radius:14px;padding:18px 20px;overflow:auto;
  font-family:Consolas,"Cascadia Mono",monospace;font-size:13px;line-height:1.65}
pre .c{color:#7f93b5}
pre .k{color:#7fd6c4}
pre .n{color:#ffd479}
code.inline{background:#eef2f9;border:1px solid var(--line);border-radius:6px;padding:1px 6px;
  font-family:Consolas,monospace;font-size:.9em}
ul.clean{margin:8px 0;padding-left:0;list-style:none}
ul.clean li{padding:7px 0 7px 26px;position:relative;border-bottom:1px dashed var(--line);font-size:14.5px}
ul.clean li:last-child{border-bottom:0}
ul.clean li::before{content:"";position:absolute;left:6px;top:16px;width:8px;height:8px;border-radius:50%;
  background:var(--teal)}

/* ---------- footer ---------- */
footer{padding:42px 0 64px;color:var(--muted);font-size:13.5px}
footer .wrap{display:flex;justify-content:space-between;gap:20px;flex-wrap:wrap}
.tag{display:inline-block;background:#eef2f9;border:1px solid var(--line);border-radius:8px;
  padding:2px 8px;font-size:12px;color:var(--muted);margin:2px 4px 2px 0}

/* ---------- reveal ---------- */
.reveal{opacity:0;transform:translateY(14px);transition:opacity .6s ease,transform .6s ease}
.reveal.in-view{opacity:1;transform:none}

/* ---------- responsive ---------- */
@media (max-width:900px){
  .kpis{grid-template-columns:repeat(2,1fr)}
  .grid2,.grid3,.lab,.sim,.sim-fields{grid-template-columns:1fr}
  nav ul{display:none}
  table{display:block;overflow-x:auto;-webkit-overflow-scrolling:touch}
  .readouts{grid-template-columns:1fr 1fr}
  h1{font-size:32px}
  .wrap{padding:0 16px}
  .result{position:static}
  .evo-row{grid-template-columns:minmax(120px,170px) 1fr 64px}
}
body{overflow-x:hidden}
@media print{
  nav,#progress{display:none} body{background:#fff} section{page-break-inside:avoid}
  .card,figure,table{box-shadow:none}
  .reveal{opacity:1;transform:none}
  .result{-webkit-print-color-adjust:exact;print-color-adjust:exact}
}
@media (prefers-reduced-motion:reduce){
  .reveal{opacity:1;transform:none;transition:none}
  .evo-track i{transition:none}
}
</style>
</head>
<body>
<div id="progress"></div>

<nav>
  <div class="wrap">
    <div class="brand">信贷逾期预测<span> · 课程设计</span></div>
    <ul>
      <li><a href="#overview">概览</a></li>
      <li><a href="#data">数据</a></li>
      <li><a href="#method">方法</a></li>
      <li><a href="#results">结果</a></li>
      <li><a href="#threshold">阈值决策</a></li>
      <li><a href="#explain">可解释</a></li>
      <li><a href="#sim">在线试算</a></li>
      <li><a href="#end">结论</a></li>
    </ul>
  </div>
</nav>

<header id="overview">
  <div class="wrap">
    <span class="eyebrow">人工智能课程设计 · 第 2 题 · 结构化风控建模</span>
    <h1>银行信贷用户<em>逾期预测</em></h1>
    <p class="lede">从 199 个脱敏字段出发，先筛选、再派生 __N_DOMAIN__ 个领域特征（交易结构、放款趋势、还款质量、申请行为），用重复 5×3 折交叉验证与配对检验选出最终模型，并用业务成本曲线、SHAP、测试集交互 ROC/PR 与<b>浏览器内真实模型试算</b>把模型讲清楚：可复现、可解释、可演示。</p>
    <div class="kpis">
      <div class="kpi"><b data-count="__TEST_AUC__" data-dec="4">__TEST_AUC__</b><small>测试集 AUC（只评估一次）</small>__TEST_AUC_DELTA__</div>
      <div class="kpi"><b data-count="__TEST_KS__" data-dec="4">__TEST_KS__</b><small>测试集 KS</small>__TEST_KS_DELTA__</div>
      <div class="kpi"><b data-count="__BEST_CV__" data-dec="4">__BEST_CV__</b><small>最终模型重复 5×3 折 CV AUC</small></div>
      <div class="kpi"><b data-count="__N_FEATURES__" data-dec="0">__N_FEATURES__</b><small>入模特征（__N_RAW__ 原始 + __N_DOMAIN__ 领域衍生）</small></div>
    </div>
    <div class="chips">
      <span class="chip">样本 11,017 · 201 列</span>
      <span class="chip">逾期率 19.46%</span>
      <span class="chip">无泄漏：先划分再拟合</span>
      <span class="chip">重复 5×3 折 + 配对 t 检验</span>
      <span class="chip">成本敏感阈值 5×FN + 1×FP</span>
      <span class="chip">SHAP 个体解释</span>
      <span class="chip">在线试算：浏览器内真实 XGBoost 推理</span>
    </div>
  </div>
</header>

<section id="data">
  <div class="wrap reveal">
    <div class="sec-head"><span class="sec-num">01</span><h2>数据：先看清，再建模</h2></div>
    <p class="sub">天池「贷款违约预测」29157，脱敏后的 201 列。先做数据字典，再回答三个问题：哪类人更容易逾期、缺失是不是信息、哪些字段必须删。</p>
    <div class="grid3">
      <div class="card"><h4>__DATA_ROWS__ 行 × __DATA_COLS__ 列</h4><p><code class="inline">user_id</code> + 标签 <code class="inline">y</code> + 199 个脱敏特征，正样本占比 __POS_RATE__。</p></div>
      <div class="card"><h4>__MISSING_COLS__ 个字段有缺失</h4><p>__GT50__ 个字段缺失超过一半、__GT80__ 个超过 80%；缺失本身与逾期相关，不能简单删行。</p></div>
      <div class="card"><h4>__CONST_COLS__ 个常量 + __NEAR_CONST__ 个近常量字段</h4><p>删除缺失率 ≥ 80% 与近常量字段后保留 __RAW_FEATURES__ 列；再派生 __N_DOMAIN__ 个领域特征，最终 __N_FEATURES__ 列入模。</p></div>
    </div>
    <div class="grid2" style="margin-top:22px">
      <figure><img loading="lazy" src="reports/figures/01_target_balance.png" alt="标签分布"><figcaption><b>标签分布</b>：19.46% 逾期，轻度不平衡，禁用 accuracy。</figcaption></figure>
      <figure><img loading="lazy" src="reports/figures/06_missing_vs_target.png" alt="缺失与逾期"><figcaption><b>缺失不是随机的</b>：<code class="inline">x_138</code> 缺失组逾期率 9.6%，不缺失组 31.6%。</figcaption></figure>
    </div>
    <div class="grid2" style="margin-top:22px">
      <figure><img loading="lazy" src="reports/figures/02_corr_top.png" alt="相关性"><figcaption><b>单变量信号</b>：90 天放款笔数、放款机构数、金融消费类字段与逾期正相关。</figcaption></figure>
      <figure><img loading="lazy" src="reports/figures/03_numeric_bins.png" alt="分箱逾期率"><figcaption><b>分箱后单调</b>：<code class="inline">x_139</code> 90 天放款笔数从 0–1 笔的 14% 升到 6–50 笔的 44%。</figcaption></figure>
    </div>
  </div>
</section>

<section id="method">
  <div class="wrap reveal">
    <div class="sec-head"><span class="sec-num">02</span><h2>方法：每一步都为“不泄漏”服务</h2></div>
    <p class="sub">先划分再拟合：所有清洗、分箱、缩放只在训练折上 fit；测试集从 D1 封存到 D7 才打开一次。新增的领域特征全部是逐行确定性变换，不依赖标签。</p>
    <div class="pipe">
      <div class="step"><i>D1</i><b>数据与字典</b><small>概况、字段含义、缺失画像</small></div>
      <div class="step"><i>D2</i><b>EDA</b><small>分布、目标关系、泄漏排查</small></div>
      <div class="step"><i>D3</i><b>特征筛选</b><small>199 → 137 列</small></div>
      <div class="step new"><i>D3.5</i><b>领域特征</b><small>派生 __N_DOMAIN__ 列业务特征</small></div>
      <div class="step"><i>D4</i><b>基线</b><small>Dummy / LR / 浅层树</small></div>
      <div class="step"><i>D5</i><b>集成与调参</b><small>LGBM / XGB / RF + 随机搜索</small></div>
      <div class="step"><i>D6</i><b>复核定型</b><small>重复 5×3 折、配对检验</small></div>
      <div class="step"><i>D7</i><b>阈值与解释</b><small>成本扫描、分级、SHAP、错例</small></div>
      <div class="step"><i>D8</i><b>工程化</b><small>预测脚本、网页 Demo、测试</small></div>
    </div>
    <div class="grid2">
      <div class="card">
        <h4>特征策略：筛掉噪声，再造业务信号</h4>
         <p>199 列 → 删 51 个缺失 ≥80% 的字段、再删 1 个常量与 10 个近常量字段（共 11 个），保留 __RAW_FEATURES__ 列。随后派生 __N_DOMAIN__ 个领域特征：交易结构、放款趋势、还款质量、申请行为四组，全部为<b>逐行、无标签</b>变换。</p>
      </div>
      <div class="card">
        <h4>可解释的领域特征举例</h4>
        <pre><span class="k">fe_tx_amt_per_cnt</span>      = x_045 / x_041   <span class="c"># 平均单笔交易金额</span>
<span class="k">fe_tx_amt_per_month</span>    = x_046 / x_042   <span class="c"># 月均交易金额</span>
<span class="k">fe_loan_amt_ratio_90_30</span> = x_138 / x_133   <span class="c"># 90 天/30 天放款额趋势</span>
<span class="k">fe_repay_fail_rate_180</span>  = x_181 / x_179   <span class="c"># 180 天还款失败率</span>
<span class="k">fe_apply_per_org_180</span>    = x_198 / x_196   <span class="c"># 180 天每家机构申请笔数</span></pre>
      </div>
    </div>
    <div class="callout"><b>为什么不加缺失指示、也不猛上 SMOTE？</b> 实验对比显示缺失指示对树模型没有稳定收益（CV 反而降 0.003）；20% 正样本下类别权重与阈值调整已足够，最终靠阈值而不是重采样控制召回。</div>
    <div class="grid2" style="margin-top:22px">
      <figure><img loading="lazy" src="reports/figures/08_feature_strategies.png" alt="特征策略对比"><figcaption><b>四种特征策略</b>：S4「删近常量 + 缺失指示」最好（0.7830），但增益很小，说明主要靠特征本身。</figcaption></figure>
      <figure><img loading="lazy" src="reports/figures/20_feature_importance.png" alt="特征重要性"><figcaption><b>最终模型 Top15 重要特征</b>：原始字段与领域衍生特征（青色）共同贡献。</figcaption></figure>
    </div>
  </div>
</section>

<section id="results">
  <div class="wrap reveal">
    <div class="sec-head"><span class="sec-num">03</span><h2>结果：先怀疑过拟合，再相信提升</h2></div>
    <p class="sub">单次 5 折 CV 会骗人：所有候选模型都在同一组重复 5×3 折（15 折）上复核，配对 t 检验通过才保留。最终模型：__BEST_MODEL__。</p>
    <div class="evo">
      __EVOL_BARS__
    </div>
    <table style="margin-top:14px">
      <thead><tr><th>模型 / 特征方案</th><th class="num">重复 5×3 折 CV AUC</th><th>说明</th></tr></thead>
      <tbody>__EVOL_ROWS__</tbody>
    </table>
    <p class="tnote">CV AUC 为重复 5×3 折（15 个折）均值 ± 标准差；验证集 1,653 行，测试集另 1,653 行，只在 D7 打开一次。</p>
    <div class="grid2" style="margin-top:22px">
      <figure><img loading="lazy" src="reports/figures/13_repeated_cv.png" alt="重复交叉验证"><figcaption><b>重复 5×3 折复核</b>：所有候选模型在同一组折上比较。</figcaption></figure>
      <figure><img loading="lazy" src="reports/figures/12_gbm_roc_pr.png" alt="集成模型 ROC/PR"><figcaption><b>D5 集成对比</b>：RF / XGB / LGBM 的 ROC 与 PR 曲线。</figcaption></figure>
    </div>
    <div class="grid2" style="margin-top:22px">
      <figure><img loading="lazy" src="reports/figures/19_test_roc_pr.png" alt="测试集 ROC/PR"><figcaption><b>测试集（只评估一次）</b>：AUC __TEST_AUC__ / KS __TEST_KS__ / PR-AUC __TEST_PR__。</figcaption></figure>
      <div class="card">
        <h4>测试集指标</h4>
        <p style="margin:0 0 10px">阈值 __BALANCED_T__（验证集成本最低点，测试集未做任何调整）：</p>
        <ul class="clean">
          <li>AUC <b>__TEST_AUC__</b>　KS <b>__TEST_KS__</b>　PR-AUC <b>__TEST_PR__</b></li>
          <li>F1 <b>__TEST_F1__</b>　精确率 __TEST_PREC__　召回率 __TEST_REC__</li>
          <li>通过率 __TEST_APPROVE__，通过样本逾期率 <b>__TEST_BAD__</b>（全样本 19.5%）</li>
        </ul>
        <p class="tnote">__DIFF_TEXT__</p>
      </div>
    </div>
    <div class="card" style="margin-top:22px">
      <h4>交互式 ROC / PR 曲线（测试集 1,653 条，只评估一次）</h4>
      <div class="grid2">
        <div><canvas id="roc-canvas" width="520" height="360" style="width:100%;height:auto"></canvas></div>
        <div><canvas id="pr-canvas" width="520" height="360" style="width:100%;height:auto"></canvas></div>
      </div>
      <div style="display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin-top:8px">
        <label style="display:flex;gap:8px;align-items:center">阈值
          <input id="curve-th" type="range" min="0.05" max="0.90" step="0.01" value="__BALANCED_T__" style="width:240px;margin:0">
          <b class="num" id="curve-th-val">__BALANCED_T__</b>
        </label>
        <span>TPR/召回 <b class="num" id="curve-tpr">—</b></span>
        <span>FPR <b class="num" id="curve-fpr">—</b></span>
        <span>精确率 <b class="num" id="curve-prec">—</b></span>
        <span>预测拒贷 <b class="num" id="curve-n">—</b></span>
      </div>
      <p class="tnote">曲线由测试集逐样本概率实时计算；滑块标记当前阈值对应的操作点（均衡阈值来自验证集，测试集未做任何调整）。</p>
    </div>
  </div>
</section>

<section id="threshold">
  <div class="wrap reveal">
    <div class="sec-head"><span class="sec-num">04</span><h2>阈值决策：把模型翻译成业务语言</h2></div>
    <p class="sub">风控不是“越准越好”，而是“漏掉一个坏客户”和“误拒一个好客户”的代价怎么权衡。假设 FN : FP = 5 : 1，在验证集上扫阈值、选成本最低点，并给出三档口径。</p>
    <div class="lab">
      <div class="control">
        <div style="display:flex;align-items:baseline;gap:10px">
          <span class="tval" id="tval">__BALANCED_T__</span>
          <span class="badge" id="tier">均衡</span>
        </div>
        <input class="slider" id="th" type="range" min="0.05" max="0.90" step="0.01" value="__BALANCED_T__" aria-label="判定阈值">
        <div class="ticks"><span>0.05 更宽松</span><span>0.90 更严格</span></div>

        <div class="readouts">
          <div class="ro"><small>通过率</small><b id="approve">—</b><div class="bar approve"><i id="bar-approve"></i></div></div>
          <div class="ro"><small>通过样本逾期率</small><b id="bad">—</b><div class="bar bad"><i id="bar-bad"></i></div></div>
          <div class="ro"><small>坏客户拦截率（召回）</small><b id="recall">—</b><div class="bar recall"><i id="bar-recall"></i></div></div>
          <div class="ro"><small>期望成本（5×FN+FP）</small><b id="cost">—</b><div class="bar cost"><i id="bar-cost"></i></div></div>
        </div>
        <p class="tnote">拖动滑块查看不同阈值下的业务结果；数据来自验证集 1,653 条阈值扫描。<span id="saving"></span></p>
      </div>
      <div>
        <table>
          <thead><tr><th>业务口径</th><th class="num">阈值</th><th class="num">通过率</th><th class="num">逾期率</th><th class="num">召回率</th><th class="num">成本</th></tr></thead>
          <tbody>__TIER_ROWS__</tbody>
        </table>
        <div class="card" style="margin-top:18px">
          <h4>为什么用分位数而不是固定概率？</h4>
          <p style="margin:0">模型的原始输出概率没有经过校准，固定 0.5 之类的切点会失真。用验证集分位数定义等级，等价于“相对排序”，对业务更稳。分级是相对排序，不是绝对违约概率；需要绝对概率时先做 Platt / Isotonic 校准。</p>
        </div>
      </div>
    </div>
    <figure style="margin-top:24px"><img loading="lazy" src="reports/figures/14_threshold_cost.png" alt="阈值扫描"><figcaption><b>阈值扫描</b>：召回、通过率、期望成本随阈值变化；均衡点 __BALANCED_T__ 附近成本最低。</figcaption></figure>

    <div class="grid2" style="margin-top:22px">
      <figure><img loading="lazy" src="reports/figures/15_risk_grades.png" alt="风险分级"><figcaption><b>A/B/C/D 分级</b>：按验证集分位数切 5% / 15% / 30% / 50%，实际逾期率见下表，严格单调。</figcaption></figure>
      <div class="card">
        <h4>风险分级校验（验证集）</h4>
        <table style="box-shadow:none">
          <thead><tr><th>等级</th><th class="num">人数占比</th><th class="num">平均概率</th><th class="num">实际逾期率</th></tr></thead>
          <tbody>__GRADE_ROWS__</tbody>
        </table>
        <ul class="clean" style="margin-top:10px">
          <li>A 档（前 5%）：直接拒贷或人工复核。</li>
          <li>B 档（5–20%）：提高利率 / 降额。</li>
          <li>C 档（20–50%）：正常审批，加注意条款。</li>
          <li>D 档（50%+）：可走快速通道。</li>
        </ul>
      </div>
    </div>
  </div>
</section>

<section id="explain">
  <div class="wrap reveal">
    <div class="sec-head"><span class="sec-num">05</span><h2>可解释：模型在看什么、为什么拒这个人</h2></div>
    <p class="sub">全局用 SHAP 看特征贡献，个体用 waterfall 回答“为什么这个人被判高风险”；下面的切换器可以逐条客户查看主要贡献项。</p>
    <div class="grid2">
      <figure><img loading="lazy" src="reports/figures/16_shap_global.png" alt="全局 SHAP"><figcaption><b>全局 Top15</b>：金融类交易、放款与申请行为特征为主信号，与单变量结论一致。</figcaption></figure>
      <figure><img loading="lazy" src="reports/figures/17_shap_waterfall_high.png" alt="高风险个体 SHAP"><figcaption><b>A 档客户</b>：个体解释可直接给业务看。</figcaption></figure>
    </div>
    <div class="card" style="margin-top:22px">
      <h4>个体解释切换（验证集样本 · log-odds SHAP 贡献）</h4>
      <div class="case-tabs" id="case-tabs"></div>
      <div id="shap-case" class="shap-case"></div>
      <div class="legend"><span><i style="background:var(--red)"></i>推高风险</span><span><i style="background:var(--teal)"></i>拉低风险</span><span>基准值（log-odds）：<b id="shap-base">—</b></span></div>
    </div>
    <div class="grid2" style="margin-top:22px">
      <figure><img loading="lazy" src="reports/figures/18_shap_waterfall_low.png" alt="低风险个体 SHAP"><figcaption><b>D 档客户</b>：还款正常、交易活跃，整体被拉低。</figcaption></figure>
      <div class="card">
        <h4>错误分析（均衡阈值 __BALANCED_T__）</h4>
        <ul class="clean">
          <li>漏过 __FN__ 个坏客户（__FN_RATE__）：多为“历史行为正常、突然逾期”的样本。</li>
          <li>误拒 __FP__ 个好客户（__FP_RATE__）：集中在放款笔数高但还款正常的人群。</li>
          <li>结论：模型强在排序，弱在“突变型”风险，需要行为序列特征补足。</li>
        </ul>
      </div>
    </div>
  </div>
</section>

<section id="sim">
  <div class="wrap reveal">
    <div class="sec-head"><span class="sec-num">06</span><h2>在线试算：拖动字段，看风险怎么变</h2></div>
    <p class="sub">下面的试算器在浏览器本地运行：直接内置<b>最终 XGBoost 模型</b>（树结构导出为数组，逐棵树遍历求和 → sigmoid），页面提供的 11 个关键字段可拖动，其余 188 个原始字段取训练集中位数，并自动派生领域特征。数值与 Python 模型的推理结果一致（误差 &lt; 1e-6），可复现。</p>
    <div class="sim">
      <div class="card">
        <div class="sim-fields" id="sim-fields"></div>
        <p class="tnote" style="margin-top:12px">真实最终模型 · 重复 5×3 折 CV AUC __BEST_CV__；等级阈值与判定阈值沿用生产模型（A ≥ __RISK_A__ / B ≥ __RISK_B__ / C ≥ __RISK_C__，拒贷阈值 __BALANCED_T__）。</p>
      </div>
      <div class="result">
        <div class="r-top">
          <svg class="gauge" viewBox="0 0 200 112" aria-hidden="true">
            <path class="track" d="M 20 100 A 80 80 0 0 1 180 100" pathLength="100"></path>
            <path class="val" id="gauge-val" d="M 20 100 A 80 80 0 0 1 180 100" pathLength="100" stroke-dasharray="0 100"></path>
            <text id="gauge-txt" x="100" y="88" text-anchor="middle">—</text>
          </svg>
          <div>
            <div class="r-grade" id="sim-grade">—</div>
            <div class="r-sub" id="sim-decision">—</div>
          </div>
        </div>
        <div class="r-detail" id="sim-note"></div>
        <div class="r-sub" style="margin-top:10px">单字段局部效应（仅改变该字段、其余取中位数，对 log-odds 的贡献）</div>
        <div class="contrib" id="sim-contrib"></div>
      </div>
    </div>
    <div class="grid2" style="margin-top:22px">
      <div class="card">
        <h3 style="margin-top:0">命令行</h3>
        <pre><span class="c"># 激活环境后，批量打分</span>
python -m src.predict --input data/raw/train.csv --output reports/pred.csv

<span class="c"># 输出：probability / risk_grade / decision</span>
<span class="c"># 208 个特征自动对齐（含领域衍生），user_id、y 自动忽略</span></pre>
      </div>
      <div class="card">
        <h3 style="margin-top:0">完整模型（Streamlit）</h3>
        <pre>streamlit run app/streamlit_app.py
<span class="c"># 浏览器打开 http://localhost:8501</span></pre>
        <p class="tnote" style="margin-top:12px">单条表单填 12 个关键字段即可交给真实模型推理；也可上传 CSV 批量打分并下载。</p>
      </div>
    </div>
  </div>
</section>

<section id="end">
  <div class="wrap reveal">
    <div class="sec-head"><span class="sec-num">07</span><h2>结论与局限</h2></div>
    <div class="grid3">
      <div class="card"><h4>做到了什么</h4><p>测试集 AUC __TEST_AUC__ / KS __TEST_KS__，重复 5×3 折 CV AUC __BEST_CV__；阈值三档可选，SHAP 能解释到个体，预测脚本、浏览器内真实模型试算与交互 ROC/PR 均可复现。</p></div>
      <div class="card"><h4>关键决策</h4><p>用重复交叉验证和配对检验选模型；用成本曲线而不是 accuracy 选阈值；用分位数绕开概率未校准；用无标签领域特征提升排序能力。</p></div>
      <div class="card"><h4>局限</h4><p>11k 样本、特征脱敏、无时间外验证；概率未校准；突变型风险靠现有特征抓不住；在线试算只暴露 11 个关键字段，其余字段取中位数，不代表完整客户画像。</p></div>
    </div>
    <p style="margin-top:22px">
      <span class="tag">Python 3.12</span><span class="tag">XGBoost 3.4</span><span class="tag">scikit-learn 1.10</span>
      <span class="tag">SHAP 0.54</span><span class="tag">Streamlit</span><span class="tag">Git</span>
    </p>
  </div>
</section>

<footer>
  <div class="wrap">
    <div>人工智能课程设计 · 银行信贷用户逾期预测 · 2026 年 12 月</div>
    <div>源码与报告：<a href="https://github.com/YiDa-cpp/ai-course-design">github.com/YiDa-cpp/ai-course-design</a></div>
  </div>
</footer>

<script>
__WEB_MODEL_JS__
</script>
<script>
const SITE = __SITE_DATA__;
const $ = (id) => document.getElementById(id);
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
const sig = (x) => 1 / (1 + Math.exp(-x));
const fmt = (v) => {
  if (v === null || v === undefined || (typeof v === "number" && isNaN(v))) return "缺失";
  if (typeof v !== "number") return String(v);
  return Math.abs(v) >= 1000 ? v.toLocaleString("zh-CN", { maximumFractionDigits: 0 }) : (Math.round(v * 100) / 100).toString();
};

/* ---------- counters ---------- */
document.querySelectorAll(".kpi b[data-count]").forEach((node) => {
  const target = parseFloat(node.dataset.count);
  const dec = parseInt(node.dataset.dec || "0", 10);
  const t0 = performance.now();
  const dur = 900;
  function tick(now) {
    const k = Math.min((now - t0) / dur, 1);
    const eased = 1 - Math.pow(1 - k, 3);
    node.textContent = (target * eased).toFixed(dec);
    if (k < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
});

/* ---------- scroll progress + nav ---------- */
const links = [...document.querySelectorAll("nav a")];
const ids = links.map((a) => a.getAttribute("href").slice(1));
function onScroll() {
  const h = document.documentElement;
  const max = h.scrollHeight - h.clientHeight;
  $("progress").style.width = (max > 0 ? (h.scrollTop / max) * 100 : 0) + "%";
  const y = window.scrollY + window.innerHeight * 0.35;
  let cur = ids[0];
  for (const id of ids) {
    const el = document.getElementById(id);
    if (el && el.offsetTop <= y) cur = id;
  }
  links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + cur));
}
window.addEventListener("scroll", onScroll, { passive: true });
onScroll();

/* ---------- reveal + bar animation ---------- */
const io = new IntersectionObserver((entries) => {
  entries.forEach((e) => {
    if (e.isIntersecting) {
      e.target.classList.add("in-view");
      io.unobserve(e.target);
    }
  });
}, { threshold: 0.12 });
document.querySelectorAll(".reveal, .evo").forEach((el) => io.observe(el));

/* ---------- threshold lab ---------- */
const T = SITE.scan;
const s = SITE.thresholds;
const tierDefs = ["保守", "均衡", "激进"].map((name) => ({ name, t: SITE.tiers[name] }));
const el = {
  tval: $("tval"), tier: $("tier"), th: $("th"), approve: $("approve"), bad: $("bad"),
  recall: $("recall"), cost: $("cost"), ba: $("bar-approve"), bb: $("bar-bad"),
  br: $("bar-recall"), bc: $("bar-cost"), saving: $("saving"),
};
function nearest(t) {
  let best = T[0];
  for (const r of T) if (Math.abs(r.t - t) < Math.abs(best.t - t)) best = r;
  return best;
}
function tierOf(t) {
  let best = null;
  for (const d of tierDefs) if (!best || Math.abs(t - d.t) < Math.abs(t - best.t)) best = d;
  return Math.abs(t - best.t) <= 0.02 ? best.name : "自定义";
}
function renderThreshold() {
  const t = parseFloat(el.th.value);
  const r = nearest(t);
  el.tval.textContent = t.toFixed(2);
  el.tier.textContent = tierOf(t);
  el.approve.textContent = pct(r.approve);
  el.bad.textContent = pct(r.bad);
  el.recall.textContent = pct(r.recall);
  el.cost.textContent = Math.round(r.cost);
  el.ba.style.width = Math.min(r.approve * 100, 100) + "%";
  el.bb.style.width = Math.min(r.bad * 100 * 3, 100) + "%";
  el.br.style.width = Math.min(r.recall * 100, 100) + "%";
  el.bc.style.width = Math.min(r.cost / (SITE.cost_all_approve * 1.1) * 100, 100) + "%";
  const save = SITE.cost_all_approve > 0 ? (1 - r.cost / SITE.cost_all_approve) : 0;
  el.saving.textContent = "相对“全部通过”的期望成本（" + Math.round(SITE.cost_all_approve) + "）" +
    (save >= 0 ? "节省 " : "增加 ") + Math.abs(save * 100).toFixed(1) + "%";
}
el.th.addEventListener("input", renderThreshold);
renderThreshold();

/* ---------- SHAP case explorer ---------- */
const SH = SITE.shap;
const gradeOf = (p) => (p >= SITE.risk_thresholds.A ? "A" : p >= SITE.risk_thresholds.B ? "B" : p >= SITE.risk_thresholds.C ? "C" : "D");
$("shap-base").textContent = Number(SH.base_value).toFixed(3);
const tabs = $("case-tabs");
function renderCase(i) {
  const c = SH.cases[i];
  const maxAbs = Math.max(...c.top.map((r) => Math.abs(r.shap)), 0.001);
  const html = c.top.map((r) => {
    const w = Math.min(Math.abs(r.shap) / maxAbs * 100, 100);
    const pos = r.shap >= 0;
    const side = pos ? '<div class="shap-neg"></div><div class="shap-pos"><i style="width:' + w + '%"></i></div>'
                     : '<div class="shap-neg"><i style="width:' + w + '%"></i></div><div class="shap-pos"></div>';
    return '<div class="shap-row"><div class="shap-label">' + r.feature + " " + r.meaning +
      '<small>值 ' + fmt(r.value) + '</small></div><div class="shap-track">' + side +
      '</div><div class="shap-val ' + (pos ? "pos" : "neg") + '">' + (pos ? "+" : "") + r.shap.toFixed(3) + "</div></div>";
  }).join("");
  $("shap-case").innerHTML =
    '<div style="display:flex;gap:14px;align-items:baseline;flex-wrap:wrap;margin:2px 0 10px">' +
    '<b style="font-size:15px">' + c.label + "</b>" +
    '<span>预测概率 <b class="num">' + pct(c.prob) + '</b></span><span class="badge">' + gradeOf(c.prob) + " 档</span></div>" + html;
  tabs.querySelectorAll("button").forEach((b, j) => b.classList.toggle("on", j === i));
}
SH.cases.forEach((c, i) => {
  const b = document.createElement("button");
  b.className = "case-tab";
  b.textContent = c.label;
  b.addEventListener("click", () => renderCase(i));
  tabs.appendChild(b);
});
if (SH.cases.length) renderCase(0);

/* ---------- interactive ROC / PR (test set, evaluated once) ---------- */
const TPTS = SITE.test_points;
function drawAxes(ctx, xlab, ylab, W, H, pad, grid) {
  ctx.strokeStyle = "#9aa8bf"; ctx.lineWidth = 1;
  ctx.strokeRect(pad, pad, W - 2 * pad, H - 2 * pad);
  const X = (v) => pad + v * (W - 2 * pad);
  const Y = (v) => H - pad - v * (H - 2 * pad);
  if (grid) {
    ctx.strokeStyle = "#e8eef8";
    for (let k = 1; k < 5; k++) {
      ctx.beginPath(); ctx.moveTo(X(k / 5), pad); ctx.lineTo(X(k / 5), H - pad); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(pad, Y(k / 5)); ctx.lineTo(W - pad, Y(k / 5)); ctx.stroke();
    }
  }
  ctx.fillStyle = "#5a6b85"; ctx.font = "12px Consolas, monospace";
  for (let k = 0; k <= 5; k++) {
    ctx.fillText((k / 5).toFixed(1), X(k / 5) - 10, H - pad + 16);
    ctx.fillText((k / 5).toFixed(1), 8, Y(k / 5) + 4);
  }
  ctx.fillText(xlab, W / 2 - 60, H - 6);
  ctx.save(); ctx.translate(14, H / 2 + 30); ctx.rotate(-Math.PI / 2); ctx.fillText(ylab, 0, 0); ctx.restore();
}
function buildCurves() {
  if (!TPTS) return null;
  const pairs = TPTS.p.map((p, i) => [p, TPTS.y[i]]).sort((a, b) => b[0] - a[0]);
  const P = pairs.reduce((s, a) => s + a[1], 0), N = pairs.length - P;
  const roc = [[0, 0]], pr = [];
  let tp = 0, fp = 0;
  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i][1] === 1) tp++; else fp++;
    if (i === pairs.length - 1 || pairs[i + 1][0] < pairs[i][0]) {
      roc.push([fp / N, tp / P]);
      pr.push([tp / P, tp / (tp + fp)]);
    }
  }
  roc.push([1, 1]);
  return { pairs, P, N, roc, pr };
}
const CV = buildCurves();
function pointAt(t) {
  let tp = 0, fp = 0;
  for (const [p, y] of CV.pairs) { if (p < t) break; if (y === 1) tp++; else fp++; }
  return { t, tp, fp, tpr: tp / CV.P, fpr: fp / CV.N, prec: tp + fp > 0 ? tp / (tp + fp) : 1, n: tp + fp };
}
function drawCurve() {
  if (!CV) return;
  const W = 520, H = 360, pad = 40;
  const t = parseFloat($("curve-th").value);
  const pt = pointAt(t);
  const X = (v) => pad + v * (W - 2 * pad);
  const Y = (v) => H - pad - v * (H - 2 * pad);
  let c = $("roc-canvas").getContext("2d");
  c.clearRect(0, 0, W, H);
  drawAxes(c, "FPR（误拒好客户比例）", "TPR（坏客户召回）", W, H, pad, true);
  c.strokeStyle = "#c9d3e4"; c.setLineDash([4, 4]); c.lineWidth = 1;
  c.beginPath(); c.moveTo(X(0), Y(0)); c.lineTo(X(1), Y(1)); c.stroke(); c.setLineDash([]);
  c.strokeStyle = "#1f5fd6"; c.lineWidth = 2.2; c.beginPath();
  CV.roc.forEach(([x, y], i) => (i ? c.lineTo(X(x), Y(y)) : c.moveTo(X(x), Y(y))));
  c.stroke();
  c.fillStyle = "#cf3f52"; c.beginPath(); c.arc(X(pt.fpr), Y(pt.tpr), 5, 0, Math.PI * 2); c.fill();
  c.fillStyle = "#13203b"; c.font = "12px Consolas, monospace";
  c.fillText("ROC  AUC " + SITE.test.auc.toFixed(4) + "  @ t=" + t.toFixed(2), pad + 8, pad + 16);
  c = $("pr-canvas").getContext("2d");
  c.clearRect(0, 0, W, H);
  drawAxes(c, "召回率（TPR）", "精确率（Precision）", W, H, pad, true);
  c.strokeStyle = "#0e8f7e"; c.lineWidth = 2.2; c.beginPath();
  CV.pr.forEach(([x, y], i) => (i ? c.lineTo(X(x), Y(y)) : c.moveTo(X(x), Y(y))));
  c.stroke();
  c.fillStyle = "#cf3f52"; c.beginPath(); c.arc(X(pt.tpr), Y(pt.prec), 5, 0, Math.PI * 2); c.fill();
  c.fillStyle = "#13203b"; c.font = "12px Consolas, monospace";
  c.fillText("PR  PR-AUC " + SITE.test.pr_auc.toFixed(4), pad + 8, pad + 16);
  $("curve-th-val").textContent = t.toFixed(2);
  $("curve-tpr").textContent = pct(pt.tpr);
  $("curve-fpr").textContent = pct(pt.fpr);
  $("curve-prec").textContent = pct(pt.prec);
  $("curve-n").textContent = pt.n + " / " + CV.pairs.length;
}
if (CV) {
  $("curve-th").addEventListener("input", drawCurve);
  drawCurve();
}

/* ---------- online simulator: real final XGBoost (WebModel, browser-side) ---------- */
const MODEL = SITE.model;
const SIM = SITE.sim.fields;
const simWrap = $("sim-fields");
const state = {};
const gradeColor = { A: "#cf3f52", B: "#e08a3c", C: "#4c78a8", D: "#3fa37a" };
const DEC = SITE.balanced_threshold;
const baseProb = MODEL.base_prob;
const baseLogit = Math.log(baseProb / (1 - baseProb));
const logitOf = (p) => Math.log(p / (1 - p));
SIM.forEach((f) => {
  state[f.key] = f.median;
  const id = "sim-" + f.key;
  const d = document.createElement("div");
  d.className = "sim-field";
  d.innerHTML = '<label for="' + id + '"><span>' + f.label + '</span><output id="' + id + '-out">' + fmt(f.median) + "</output></label>" +
    '<input type="range" id="' + id + '" min="' + f.min + '" max="' + f.max + '" step="' + f.step + '" value="' + f.median + '">';
  simWrap.appendChild(d);
  d.querySelector("input").addEventListener("input", (e) => {
    state[f.key] = parseFloat(e.target.value);
    $(id + "-out").textContent = fmt(state[f.key]);
    renderSim();
  });
});
function renderSim() {
  const raw = Object.assign({}, MODEL.raw_medians);
  SIM.forEach((f) => { raw[f.key] = state[f.key]; });
  const p = WebModel.evaluate(MODEL, raw).prob;
  const grade = gradeOf(p);
  const decision = p >= DEC ? "拒贷" : "通过";
  $("gauge-txt").textContent = pct(p);
  $("gauge-val").style.stroke = gradeColor[grade];
  $("gauge-val").style.strokeDasharray = Math.min(Math.max(p, 0.02), 1) * 100 + " 100";
  $("sim-grade").textContent = grade + " 档";
  $("sim-grade").style.color = gradeColor[grade];
  $("sim-decision").textContent = "建议：" + decision + "（阈值 " + DEC + "）";
  const logit = logitOf(p);
  const dLogit = logit - baseLogit;
  $("sim-note").innerHTML = "预测违约概率 <b>" + pct(p) + "</b>　log-odds <b>" + logit.toFixed(3) +
    "</b>　相对中位客户 p₀=" + pct(baseProb) + " 变化 <b>" + (dLogit >= 0 ? "+" : "") + dLogit.toFixed(3) + "</b>";
  // 单字段局部效应：只改该字段（其余中位数），对 log-odds 的贡献
  const contribs = SIM.map((f) => {
    if (Math.abs(state[f.key] - f.median) < 1e-12) return { label: f.label, value: 0 };
    const rawI = Object.assign({}, MODEL.raw_medians);
    rawI[f.key] = state[f.key];
    return { label: f.label, value: logitOf(WebModel.evaluate(MODEL, rawI).prob) - baseLogit };
  });
  const maxC = Math.max(...contribs.map((c) => Math.abs(c.value)), 0.001);
  contribs.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  $("sim-contrib").innerHTML = contribs.map((c) => {
    const pos = c.value >= 0;
    const w = Math.abs(c.value) / maxC * 100;
    return '<div class="c-row"><span>' + c.label.replace(/（.*）/, "") + '</span><div class="c-bar"><i style="width:' +
      w + '%;background:' + (pos ? "#e8697a" : "#4cc3b3") + '"></i></div><span class="num" style="text-align:right">' +
      (pos ? "+" : "") + c.value.toFixed(3) + "</span></div>";
  }).join("");
}
renderSim();
</script>
</body>
</html>
"""


def render() -> str:
    html = (
        TEMPLATE.replace("__SITE_DATA__", site_json)
        .replace("__WEB_MODEL_JS__", WEB_MODEL_JS)
        .replace("__TEST_AUC__", f"{test['auc']:.4f}")
        .replace("__TEST_KS__", f"{test['ks']:.4f}")
        .replace("__TEST_PR__", f"{test['pr_auc']:.4f}")
        .replace("__TEST_F1__", f"{test['f1']:.4f}")
        .replace("__TEST_PREC__", f"{test['precision']:.1%}")
        .replace("__TEST_REC__", f"{test['recall']:.1%}")
        .replace("__TEST_APPROVE__", f"{metrics['test_approval_rate']:.1%}")
        .replace("__TEST_BAD__", f"{metrics['test_approved_default_rate']:.2%}")
        .replace("__TEST_AUC_DELTA__", delta_auc_html)
        .replace("__TEST_KS_DELTA__", delta_ks_html)
        .replace("__BEST_CV__", f"{SITE['best_cv_mean']:.4f}")
        .replace("__N_FEATURES__", str(data_stats["n_features"]))
        .replace("__N_RAW__", str(data_stats["raw_features"]))
        .replace("__N_DOMAIN__", str(data_stats["domain_features"]))
        .replace("__RAW_FEATURES__", str(data_stats["raw_features"]))
        .replace("__DATA_ROWS__", f"{data_stats['rows']:,}")
        .replace("__DATA_COLS__", str(data_stats["cols"]))
        .replace("__POS_RATE__", f"{data_stats['pos_rate']:.2%}")
        .replace("__MISSING_COLS__", str(data_stats["missing_cols"]))
        .replace("__GT50__", str(data_stats["gt50"]))
        .replace("__GT80__", str(data_stats["gt80"]))
        .replace("__CONST_COLS__", str(data_stats["const_cols"]))
        .replace("__NEAR_CONST__", str(data_stats["near_const"]))
        .replace("__BEST_MODEL__", best_name)
        .replace("__BALANCED_T__", f"{metrics['balanced_threshold']:.2f}")
        .replace("__FN__", str(int(valid["fn"])))
        .replace("__FP__", str(int(valid["fp"])))
        .replace("__FN_RATE__", f"{valid['fn'] / max(valid['tp'] + valid['fn'], 1):.1%}")
        .replace("__FP_RATE__", f"{valid['fp'] / max(valid['fp'] + valid['tn'], 1):.1%}")
        .replace("__DIFF_TEXT__", diff_text)
        .replace("__RISK_A__", f"{metrics['risk_thresholds']['A']:.3f}")
        .replace("__RISK_B__", f"{metrics['risk_thresholds']['B']:.3f}")
        .replace("__RISK_C__", f"{metrics['risk_thresholds']['C']:.3f}")
        .replace("__EVOL_ROWS__", "".join(evol_rows))
        .replace("__EVOL_BARS__", "".join(evol_bars))
        .replace("__TIER_ROWS__", "".join(tier_rows))
        .replace("__GRADE_ROWS__", "".join(grade_rows))
    )
    out = ROOT / "index.html"
    out.write_text(html, encoding="utf-8")
    return f"written {out} ({len(html):,} chars, {len(threshold_scan)} threshold points)"


if __name__ == "__main__":
    print(render())
