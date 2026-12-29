# -*- coding: utf-8 -*-
"""全局配置：路径、随机种子、划分比例、风险阈值。

所有脚本都从这里取路径和常量，避免相对路径跑飞。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
TABLE_DIR = REPORT_DIR / "tables"
CONFIG_DIR = ROOT / "configs"

# 标签列与主键列：换数据集时只改这里
TARGET_COL = "y"
ID_COL = "user_id"

SEED = 42
TEST_SIZE = 0.15          # 测试集占比
VALID_SIZE = 0.15         # 验证集占比（相对原始数据）

# 概率 → 风险等级（D7 验证集分位数：A 前 5%、B 5–20%、C 20–50%、D 50%；由 evaluate_final 写入）
RISK_THRESHOLDS = {"A": 0.519, "B": 0.344, "C": 0.124}

# 业务成本：漏判一个坏客户（FN）记 5，误拒一个好客户（FP）记 1
COST_FN = 5.0
COST_FP = 1.0

# 业务判定阈值（D7 均衡点，验证集成本最低：5:1 成本下 t=0.13）；predict.py 的默认值
DECISION_THRESHOLD = 0.13


def ensure_dirs():
    """创建运行时需要的目录（数据目录请你自己放数据）。"""
    for d in (RAW_DIR, PROCESSED_DIR, MODEL_DIR, FIGURE_DIR, TABLE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def read_config(path):
    """读取 YAML 配置（D5 之后的 LightGBM 参数等）。"""
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
