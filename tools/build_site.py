# -*- coding: utf-8 -*-
"""生成项目展示页 index.html（离线可用，GitHub Pages 可直接托管）。

数据来源：
    reports/tables/threshold_analysis.csv   阈值扫描曲线（交互滑块）
    reports/tables/final_metrics.json       测试集指标
    reports/figures/*.png                   图表

用法（仓库根目录）：
    python tools/build_site.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports" / "tables"

with open(TABLES / "threshold_analysis.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

data = [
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
test = metrics["test_metrics"]
valid = metrics["valid_metrics"]

TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>银行信贷用户逾期预测 · 课程设计</title>
<meta name="description" content="基于 LightGBM 的银行信贷逾期预测：数据、特征、模型、阈值、可解释性与演示。">
<style>
:root{
  --bg:#f5f7fb; --card:#ffffff; --ink:#14213d; --muted:#5a6b85; --line:#e3e8f1;
  --blue:#1f5fd6; --teal:#0e8f7e; --red:#cf3f52; --amber:#b7791f;
  --shadow:0 10px 30px rgba(20,33,61,.08);
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:"Microsoft YaHei","PingFang SC","Segoe UI",system-ui,sans-serif;
  line-height:1.7;-webkit-font-smoothing:antialiased}
a{color:var(--blue);text-decoration:none}
a:hover{text-decoration:underline}
.wrap{max-width:1120px;margin:0 auto;padding:0 24px}

/* ---------- nav ---------- */
nav{position:sticky;top:0;z-index:50;background:rgba(245,247,251,.92);
  backdrop-filter:blur(10px);border-bottom:1px solid var(--line)}
nav .wrap{display:flex;align-items:center;gap:24px;height:58px}
nav .brand{font-weight:700;letter-spacing:.02em;color:var(--ink)}
nav .brand span{color:var(--blue)}
nav ul{display:flex;gap:6px;list-style:none;margin:0 0 0 auto;padding:0;flex-wrap:wrap}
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
h1{font-size:clamp(32px,4.6vw,52px);line-height:1.15;margin:18px 0 10px;letter-spacing:-.01em}
.lede{font-size:clamp(16px,1.8vw,19px);color:var(--muted);max-width:720px;margin:0}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-top:38px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px 20px;box-shadow:var(--shadow)}
.kpi b{display:block;font-size:clamp(24px,3vw,34px);line-height:1.1;color:var(--ink)}
.kpi small{display:block;color:var(--muted);font-size:13px;margin-top:6px}
.kpi .up{color:var(--teal);font-size:13px;font-weight:600}

/* ---------- sections ---------- */
section{padding:64px 0;border-bottom:1px solid var(--line)}
section:last-of-type{border-bottom:0}
.sec-head{display:flex;align-items:baseline;gap:14px;margin-bottom:26px}
.sec-num{font-family:Consolas,monospace;color:var(--blue);font-weight:700;font-size:14px;
  background:#e8f0ff;border-radius:8px;padding:3px 8px}
h2{font-size:clamp(22px,2.6vw,30px);margin:0;letter-spacing:-.01em}
.sub{color:var(--muted);margin:-10px 0 28px;max-width:760px}
h3{font-size:18px;margin:30px 0 12px}
p{margin:10px 0}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:22px;align-items:start}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:20px;box-shadow:var(--shadow)}
.card h4{margin:0 0 8px;font-size:15px}
.card p{margin:0;color:var(--muted);font-size:14px}

/* ---------- pipeline ---------- */
.pipe{display:flex;gap:10px;flex-wrap:wrap;margin:8px 0 26px}
.step{flex:1 1 110px;min-width:110px;background:var(--card);border:1px solid var(--line);
  border-radius:14px;padding:14px;box-shadow:var(--shadow)}
.step i{font-style:normal;font-family:Consolas,monospace;color:var(--blue);font-size:12px;font-weight:700}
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

/* ---------- demo ---------- */
.demo{display:grid;grid-template-columns:1.1fr .9fr;gap:22px;align-items:start}
pre{background:#0f1b33;color:#e6edf8;border-radius:14px;padding:18px 20px;overflow:auto;
  font-family:Consolas,"Cascadia Mono",monospace;font-size:13.5px;line-height:1.65}
pre .c{color:#7f93b5}
pre .k{color:#7fd6c4}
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

/* ---------- responsive ---------- */
@media (max-width:900px){
  .kpis{grid-template-columns:repeat(2,1fr)}
  .grid2,.grid3,.lab,.demo{grid-template-columns:1fr}
  nav ul{display:none}
  table{display:block;overflow-x:auto;-webkit-overflow-scrolling:touch}
  .readouts{grid-template-columns:1fr 1fr}
  h1{font-size:32px}
  .wrap{padding:0 16px}
}
body{overflow-x:hidden}
@media print{
  nav{display:none} body{background:#fff} section{page-break-inside:avoid}
  .card,figure,table{box-shadow:none}
}
</style>
</head>
<body>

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
      <li><a href="#demo">演示</a></li>
      <li><a href="#end">结论</a></li>
    </ul>
  </div>
</nav>

<header id="overview">
  <div class="wrap">
    <span class="eyebrow">人工智能课程设计 · 第 2 题 · 结构化风控建模</span>
    <h1>银行信贷用户逾期预测</h1>
    <p class="lede">用 11,017 条信贷申请数据，预测借款人未来是否逾期。从数据清洗、特征工程到 LightGBM 集成、业务阈值与 SHAP 解释，走通一条可复现、可解释、可演示的风控建模链路。</p>
    <div class="kpis">
      <div class="kpi"><b>__TEST_AUC__</b><small>测试集 AUC（一次性评估）</small></div>
      <div class="kpi"><b>__TEST_KS__</b><small>测试集 KS</small></div>
      <div class="kpi"><b>11,017</b><small>样本量 · 201 列 · 逾期率 19.46%</small></div>
      <div class="kpi"><b>137</b><small>入模特征（199 → 137）</small></div>
    </div>
  </div>
</header>

<section id="data">
  <div class="wrap">
    <div class="sec-head"><span class="sec-num">01</span><h2>数据：先看清，再建模</h2></div>
    <p class="sub">天池「贷款违约预测」29157，脱敏后的 201 列。先做一份数据字典，再回答三个问题：哪类人更容易逾期、缺失是不是信息、哪些字段必须删。</p>
    <div class="grid3">
      <div class="card"><h4>11,017 行 × 201 列</h4><p><code class="inline">user_id</code> + 标签 <code class="inline">y</code> + 199 个脱敏特征，正样本 2,144 条。</p></div>
      <div class="card"><h4>161 个字段有缺失</h4><p>74 个字段缺失超过一半、51 个超过 80%；缺失本身与逾期强相关，不能简单删。</p></div>
      <div class="card"><h4>1 个常量字段</h4><p><code class="inline">x_012</code> 全样本只有 1 个取值；另有 27 个近常量字段，建模前剔除。</p></div>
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
  <div class="wrap">
    <div class="sec-head"><span class="sec-num">02</span><h2>方法：每一步都为“不泄漏”服务</h2></div>
    <p class="sub">先划分再拟合：所有清洗、分箱、缩放只在训练折上 fit；测试集从 D1 封存到 D7 才打开一次。</p>
    <div class="pipe">
      <div class="step"><i>D1</i><b>数据与字典</b><small>概况、字段含义、缺失画像</small></div>
      <div class="step"><i>D2</i><b>EDA</b><small>分布、目标关系、泄漏排查</small></div>
      <div class="step"><i>D3</i><b>特征工程</b><small>筛列、WOE/IV、缺失与不平衡</small></div>
      <div class="step"><i>D4</i><b>基线</b><small>Dummy / LR / 浅层树</small></div>
      <div class="step"><i>D5</i><b>集成与调参</b><small>LGBM / XGB / RF + 随机搜索</small></div>
      <div class="step"><i>D6</i><b>复核定型</b><small>重复 5×3 折、配对检验、投票</small></div>
      <div class="step"><i>D7</i><b>阈值与解释</b><small>成本扫描、分级、SHAP、错例</small></div>
      <div class="step"><i>D8</i><b>工程化</b><small>预测脚本、网页 Demo、测试</small></div>
    </div>
    <div class="grid2">
      <div class="card">
        <h4>特征策略：筛掉噪声，不筛掉信号</h4>
        <p>199 列 → 删 51 个缺失 ≥80% 的字段、再删 11 个近常量字段，保留 137 列。缺失指示对树模型没有收益（CV 反而降 0.003），最终不加入。</p>
      </div>
      <div class="card">
        <h4>不平衡：先调权重，不猛上 SMOTE</h4>
        <p>20% 正样本，类别权重与阈值调整已足够；3 折对比中不加权 0.7760 最高，SMOTE 0.7726，最终靠阈值而不是重采样控制召回。</p>
      </div>
    </div>
    <figure style="margin-top:22px"><img loading="lazy" src="reports/figures/08_feature_strategies.png" alt="特征策略对比"><figcaption><b>四种特征策略</b>：S4「删近常量 + 缺失指示」最好（0.7830），但增益很小，说明主要靠特征本身。</figcaption></figure>
  </div>
</section>

<section id="results">
  <div class="wrap">
    <div class="sec-head"><span class="sec-num">03</span><h2>结果：先怀疑过拟合，再相信提升</h2></div>
    <p class="sub">单次 5 折 CV 会骗人：D5 里随机森林领先，D6 用重复 5×3 折复核后被 LightGBM 反超（p=0.004）。最终模型按复核结果定，不按单次排名定。</p>
    <table>
      <thead><tr><th>模型</th><th class="num">CV AUC</th><th class="num">验证 AUC</th><th class="num">KS</th><th class="num">PR-AUC</th><th>说明</th></tr></thead>
      <tbody>
        <tr><td>Dummy</td><td class="num">0.5000</td><td class="num">0.5000</td><td class="num">0.035</td><td class="num">0.195</td><td>效果下限</td></tr>
        <tr><td>逻辑回归</td><td class="num">0.7657±0.017</td><td class="num">0.7481</td><td class="num">0.399</td><td class="num">0.382</td><td>可解释基线</td></tr>
        <tr><td>浅层决策树</td><td class="num">0.7437±0.013</td><td class="num">0.7280</td><td class="num">0.388</td><td class="num">0.349</td><td>弱于 LR</td></tr>
        <tr><td>RandomForest</td><td class="num">0.7855±0.016</td><td class="num">0.7667</td><td class="num">0.443</td><td class="num">0.409</td><td>D5 单次最优</td></tr>
        <tr><td>XGBoost</td><td class="num">0.7774±0.011</td><td class="num">0.7596</td><td class="num">0.401</td><td class="num">0.405</td><td>—</td></tr>
        <tr><td>LightGBM（默认）</td><td class="num">0.7639±0.013</td><td class="num">0.7542</td><td class="num">0.392</td><td class="num">0.409</td><td>默认参数偏保守</td></tr>
        <tr class="hl"><td>LightGBM（调参 · 最终）</td><td class="num">0.7902±0.016</td><td class="num">0.7685</td><td class="num">0.428</td><td class="num">0.411</td><td>重复 5×3 折复核</td></tr>
        <tr><td>投票 RF + LGBM</td><td class="num">0.7911±0.017</td><td class="num">—</td><td class="num">—</td><td class="num">—</td><td>+0.0009，p=0.169，未准入</td></tr>
      </tbody>
    </table>
    <p class="tnote">CV AUC 为 5 折（D4–D5）或重复 5×3 折（D6）；验证集 1,653 行，测试集另 1,653 行，只在 D7 打开一次。</p>
    <div class="grid2" style="margin-top:22px">
      <figure><img loading="lazy" src="reports/figures/12_gbm_roc_pr.png" alt="集成模型 ROC/PR"><figcaption><b>D5 集成对比</b>：RF 的单次验证最优，但复核后不成立。</figcaption></figure>
      <figure><img loading="lazy" src="reports/figures/13_repeated_cv.png" alt="重复交叉验证"><figcaption><b>D6 重复 5×3 折</b>：LightGBM 0.7902 显著优于 RF 0.7857。</figcaption></figure>
    </div>
    <div class="grid2" style="margin-top:22px">
      <figure><img loading="lazy" src="reports/figures/19_test_roc_pr.png" alt="测试集 ROC/PR"><figcaption><b>测试集（只评估一次）</b>：AUC 0.8028 / KS 0.4859 / PR-AUC 0.4605。</figcaption></figure>
      <div class="card">
        <h4>测试集指标</h4>
        <p style="margin:0 0 10px">阈值 0.15（验证集成本最低点，测试集未做任何调整）：</p>
        <ul class="clean">
          <li>AUC <b>0.8028</b>　KS <b>0.4859</b>　PR-AUC <b>0.4605</b></li>
          <li>F1 <b>0.5009</b>　精确率 35.9%　召回率 82.9%</li>
          <li>通过率 55.0%，通过样本逾期率 <b>6.05%</b>（全样本 19.5%）</li>
        </ul>
      </div>
    </div>
  </div>
</section>

<section id="threshold">
  <div class="wrap">
    <div class="sec-head"><span class="sec-num">04</span><h2>阈值决策：把模型翻译成业务语言</h2></div>
    <p class="sub">风控不是“越准越好”，而是“漏掉一个坏客户”和“误拒一个好客户”的代价怎么权衡。假设 FN : FP = 5 : 1，在验证集上扫阈值、选成本最低点，并给出三档口径。</p>
    <div class="lab">
      <div class="control">
        <div style="display:flex;align-items:baseline;gap:10px">
          <span class="tval" id="tval">0.15</span>
          <span class="badge" id="tier">均衡</span>
        </div>
        <input class="slider" id="th" type="range" min="0.05" max="0.90" step="0.01" value="0.15">
        <div class="ticks"><span>0.05 激进放贷</span><span>0.90 几乎全拒</span></div>

        <div class="readouts">
          <div class="ro"><small>通过率</small><b id="approve">—</b><div class="bar approve"><i id="bar-approve"></i></div></div>
          <div class="ro"><small>通过样本逾期率</small><b id="bad">—</b><div class="bar bad"><i id="bar-bad"></i></div></div>
          <div class="ro"><small>坏客户拦截率（召回）</small><b id="recall">—</b><div class="bar recall"><i id="bar-recall"></i></div></div>
          <div class="ro"><small>期望成本（5×FN+FP）</small><b id="cost">—</b><div class="bar cost"><i id="bar-cost"></i></div></div>
        </div>
        <p class="tnote">拖动滑块查看不同阈值下的业务结果；数据来自验证集 1,653 条（D7 阈值扫描）。</p>
      </div>
      <div>
        <table>
          <thead><tr><th>业务口径</th><th class="num">阈值</th><th class="num">通过率</th><th class="num">逾期率</th><th class="num">召回率</th><th class="num">成本</th></tr></thead>
          <tbody>
            <tr><td>保守（坏账 ≤ 5%）</td><td class="num">0.07</td><td class="num">35.0%</td><td class="num">4.8%</td><td class="num">91.3%</td><td class="num">920</td></tr>
            <tr class="hl"><td>均衡（成本最低）</td><td class="num">0.15</td><td class="num">55.3%</td><td class="num">7.4%</td><td class="num">78.9%</td><td class="num">825</td></tr>
            <tr><td>激进（坏账 ≤ 12%）</td><td class="num">0.29</td><td class="num">73.0%</td><td class="num">11.7%</td><td class="num">56.2%</td><td class="num">970</td></tr>
          </tbody>
        </table>
        <div class="card" style="margin-top:18px">
          <h4>为什么用分位数而不是固定概率？</h4>
          <p style="margin:0">LightGBM 的 <code class="inline">class_weight</code> 让概率整体偏高、没有校准，固定 0.5 之类的切点会失真。用分位数定义等级，等价于“相对排序”，对业务更稳。报告中明确写：<b>分级是相对排序，不是绝对违约概率</b>；需要绝对概率时先做 Platt / Isotonic 校准。</p>
        </div>
      </div>
    </div>
    <figure style="margin-top:24px"><img loading="lazy" src="reports/figures/14_threshold_cost.png" alt="阈值扫描"><figcaption><b>阈值扫描</b>：召回、通过率、期望成本随阈值变化；0.15 附近成本最低，越往右通过率越高但坏账也越高。</figcaption></figure>

    <div class="grid2" style="margin-top:22px">
      <figure><img loading="lazy" src="reports/figures/15_risk_grades.png" alt="风险分级"><figcaption><b>A/B/C/D 分级</b>：按验证集分位数切 5% / 15% / 30% / 50%，实际逾期率 50.6% / 39.9% / 24.7% / 7.0%，严格单调。</figcaption></figure>
      <div class="card">
        <h4>分级怎么用？</h4>
        <ul class="clean">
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
  <div class="wrap">
    <div class="sec-head"><span class="sec-num">05</span><h2>可解释：模型在看什么、为什么拒这个人</h2></div>
    <p class="sub">全局用 SHAP 看特征贡献，个体用 waterfall 回答“为什么这个人被判高风险”；错误分析回答“错在什么人身上”。</p>
    <div class="grid2">
      <figure><img loading="lazy" src="reports/figures/16_shap_global.png" alt="全局 SHAP"><figcaption><b>全局 Top15</b>：金融类交易月份数、金融消费均值/标准差、放款金额类字段是主信号，与 D2 的单变量结论一致。</figcaption></figure>
      <figure><img loading="lazy" src="reports/figures/17_shap_waterfall_high.png" alt="高风险个体 SHAP"><figcaption><b>A 档客户</b>：金融类交易 6 个月（+0.38）把风险推高；个体解释可直接给业务看。</figcaption></figure>
    </div>
    <div class="grid2" style="margin-top:22px">
      <figure><img loading="lazy" src="reports/figures/18_shap_waterfall_low.png" alt="低风险个体 SHAP"><figcaption><b>D 档客户</b>：交易月份只有 2 个月（−0.18）、消费金额低，整体被拉低。</figcaption></figure>
      <div class="card">
        <h4>错误分析（t = 0.15）</h4>
        <ul class="clean">
          <li>漏过 68 个坏客户（28.8%）：多为“历史行为正常、突然逾期”的样本。</li>
          <li>误拒 485 个好客户（36.4%）：集中在放款笔数高但还款正常的人群。</li>
          <li>结论写进报告 6.3 节：模型强在排序，弱在“突变型”风险，需要行为序列特征补足。</li>
        </ul>
      </div>
    </div>
  </div>
</section>

<section id="demo">
  <div class="wrap">
    <div class="sec-head"><span class="sec-num">06</span><h2>演示：从一条数据到一份拒贷建议</h2></div>
    <p class="sub">命令行和网页两个入口，共用同一个模型和同一套阈值；输入不需要 201 列全填，缺的字段按缺失值处理。</p>
    <div class="grid2">
      <div class="card">
        <h3 style="margin-top:0">命令行</h3>
        <pre><span class="c"># 激活环境后，批量打分</span>
python -m src.predict --input data/raw/train.csv --output reports/pred.csv

<span class="c"># 输出：probability / risk_grade / decision</span>
<span class="c"># 137 个特征自动对齐，user_id、y 自动忽略</span></pre>
      </div>
      <div class="card">
        <h3 style="margin-top:0">网页 Demo</h3>
        <pre>streamlit run app/streamlit_app.py
<span class="c"># 浏览器打开 http://localhost:8501</span></pre>
        <p class="tnote" style="margin-top:12px">单条表单填 12 个关键字段即可出结果；也可上传 CSV 批量打分并下载。</p>
      </div>
    </div>

    <div class="card" style="margin-top:22px">
      <h4>一次真实调用</h4>
      <p style="margin:8px 0">输入（节选）：年龄 35、无房、金融类交易 6 个月、消费 5,000、90 天放款 6 笔、30 天申请 2 家。</p>
      <p style="margin:8px 0">输出：<b>违约概率 17.3%</b>　等级 <b>C</b>　建议 <b>拒贷</b>（阈值 0.15）。</p>
      <p class="tnote" style="margin-top:12px">11 条单元测试覆盖分级边界、特征对齐、缺字段、阈值与回退逻辑：<code class="inline">python -m unittest discover -s tests -v</code></p>
    </div>
  </div>
</section>

<section id="end">
  <div class="wrap">
    <div class="sec-head"><span class="sec-num">07</span><h2>结论与局限</h2></div>
    <div class="grid3">
      <div class="card"><h4>做到了什么</h4><p>AUC 0.80 / KS 0.49，阈值三档可选，SHAP 能解释到个体，预测脚本与网页 Demo 可复现。</p></div>
      <div class="card"><h4>关键决策</h4><p>用重复交叉验证推翻单次排名；用成本曲线而不是 accuracy 选阈值；用分位数绕开概率未校准。</p></div>
      <div class="card"><h4>局限</h4><p>11k 样本、特征脱敏、无时间外验证；概率未校准；突变型风险靠现有特征抓不住。</p></div>
    </div>
    <p style="margin-top:22px">
      <span class="tag">Python 3.12</span><span class="tag">LightGBM 4.7</span><span class="tag">scikit-learn 1.10</span>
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
const T = __THRESHOLD_DATA__;
const $ = (id) => document.getElementById(id);
const pct = (x) => (x * 100).toFixed(1) + "%";
const el = { tval: $("tval"), tier: $("tier"), th: $("th"), approve: $("approve"), bad: $("bad"),
  recall: $("recall"), cost: $("cost"), ba: $("bar-approve"), bb: $("bar-bad"),
  br: $("bar-recall"), bc: $("bar-cost") };

function nearest(t) {
  let best = T[0];
  for (const r of T) if (Math.abs(r.t - t) < Math.abs(best.t - t)) best = r;
  return best;
}
function tierOf(t) {
  if (Math.abs(t - 0.07) < 0.02) return "保守";
  if (Math.abs(t - 0.15) < 0.02) return "均衡";
  if (Math.abs(t - 0.29) < 0.02) return "激进";
  return "自定义";
}
function render() {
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
  el.bc.style.width = Math.min(r.cost / 1700 * 100, 100) + "%";
}
el.th.addEventListener("input", render);
render();

// 导航高亮：按滚动位置取最近的已到顶部的 section
const links = [...document.querySelectorAll("nav a")];
const ids = links.map(a => a.getAttribute("href").slice(1));
function onScroll() {
  const y = window.scrollY + window.innerHeight * 0.35;
  let cur = ids[0];
  for (const id of ids) {
    const el = document.getElementById(id);
    if (el && el.offsetTop <= y) cur = id;
  }
  links.forEach(a => a.classList.toggle("active", a.getAttribute("href") === "#" + cur));
}
window.addEventListener("scroll", onScroll, { passive: true });
onScroll();
</script>
</body>
</html>
"""

html = (
    TEMPLATE.replace("__THRESHOLD_DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    .replace("__TEST_AUC__", f"{test['auc']:.4f}")
    .replace("__TEST_KS__", f"{test['ks']:.4f}")
)

out = ROOT / "index.html"
out.write_text(html, encoding="utf-8")
print(f"written {out} ({len(html):,} chars, {len(data)} threshold points)")
