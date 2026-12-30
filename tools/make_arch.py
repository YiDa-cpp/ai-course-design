# -*- coding: utf-8 -*-
"""生成报告用总体架构图 reports/figures/20_architecture.png。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "figures" / "20_architecture.png"

rows = [
    ("数据层", ["天池 29157\n11,017 × 201", "数据概况与字典\n缺失/重复/正样本率", "分层划分\n70% / 15% / 15%"]),
    ("特征层", ["清洗与异常处理\n中位数 / Unknown / 盖帽", "特征筛查\n删 ≥80% 缺失与近常量", "编码与防泄漏\nPipeline 折内 fit"]),
    ("模型层", ["基线模型\nLR / 决策树", "集成模型\nRF / XGBoost / LightGBM", "调参与复核\n随机搜索 + 5×3 折 CV"]),
    ("应用层", ["阈值与分级\n保守 / 均衡 / 激进", "可解释\nSHAP 全局 + 个体", "交付与展示\nCLI / Streamlit\n动态 Web / 静态页"]),
]

fig, ax = plt.subplots(figsize=(10.4, 6.4))
ax.set_xlim(0, 10)
ax.set_ylim(-0.5, 6.6)
ax.axis("off")

band_h = 1.45
box_w, box_h = 2.35, 0.92
colors = ["#4C78A8", "#59A14F", "#E28E2C", "#9D7660"]
text_colors = ["#FFFFFF", "#FFFFFF", "#FFFFFF", "#FFFFFF"]

for r, (name, boxes) in enumerate(rows):
    y = 5.55 - r * 1.55
    # 泳道背景
    ax.add_patch(
        FancyBboxPatch((0.15, y - 0.95), 9.7, 1.28, boxstyle="round,pad=0.02,rounding_size=0.08",
                       facecolor="#F4F6F8", edgecolor="#DDE3E9", linewidth=0.8)
    )
    ax.text(0.42, y - 0.31, name, ha="center", va="center", fontsize=11, color="#333333",
            fontweight="bold", rotation=90)
    xs = [1.15, 3.75, 6.35]
    for c, (x, label) in enumerate(zip(xs, boxes)):
        ax.add_patch(
            FancyBboxPatch((x, y - 0.72), box_w, box_h, boxstyle="round,pad=0.03,rounding_size=0.10",
                           facecolor=colors[r], edgecolor="none", alpha=0.95)
        )
        ax.text(x + box_w / 2, y - 0.26, label, ha="center", va="center", fontsize=8.6,
                color=text_colors[r], linespacing=1.35)
    # 行内箭头
    for x in (1.15 + box_w, 3.75 + box_w):
        ax.add_patch(FancyArrowPatch((x + 0.02, y - 0.26), (x + 0.22, y - 0.26),
                                     arrowstyle="-|>", mutation_scale=12, color="#888888", lw=1.2))
    # 行间箭头：统一从每行右端向下
    if r < len(rows) - 1:
        x_from = x_to = 6.35 + box_w / 2
        y_from = y - 0.72
        y_to = y - 1.55 + 0.62
        ax.add_patch(FancyArrowPatch((x_from, y_from - 0.02), (x_to, y_to),
                                     arrowstyle="-|>", mutation_scale=12, color="#888888", lw=1.2,
                                     connectionstyle="arc3,rad=0.0"))

ax.text(5.0, 6.22, "银行信贷逾期预测：项目总体架构", ha="center", va="center",
        fontsize=14, fontweight="bold", color="#1F2A36")
ax.text(5.0, -0.45, "数据 → 特征 → 模型 → 应用，每一步都有独立脚本与可复现产物",
        ha="center", va="bottom", fontsize=8.5, color="#666666")

fig.tight_layout()
fig.savefig(OUT, dpi=170)
print("saved", OUT)
