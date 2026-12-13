# -*- coding: utf-8 -*-
"""D1 数据概况：读原始数据并打印 shape、缺失率、正样本率、重复行。

用法（在仓库根目录）：
    python -m src.data --input data/raw/train.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from . import config as C


def load_raw(path=None):
    """读取原始 CSV。默认读 data/raw/train.csv。"""
    path = Path(path) if path else C.RAW_DIR / "train.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"没找到数据文件：{path}\n"
            "请先下载数据放到 data/raw/ 下（数据下载方式见 README）。"
        )
    return pd.read_csv(path)


def describe(df, target=None):
    """打印数据概况，返回指标字典（便于写进报告 4.1 节）。"""
    target = target or C.TARGET_COL

    print("=" * 64)
    print(f"样本数：{len(df):,}      字段数：{df.shape[1]}")
    print(f"重复行：{df.duplicated().sum():,}")

    miss = df.isna().mean().sort_values(ascending=False).head(10)
    print("\n缺失率 Top10：")
    for col, rate in miss.items():
        print(f"  {col:<30s}{rate:7.2%}")

    info = {"rows": int(len(df)), "cols": int(df.shape[1])}
    if target in df.columns:
        rate = float(df[target].mean())
        info["positive_rate"] = rate
        print(f"\n正样本率（{target}=1）：{rate:.4%}      正样本数：{int(df[target].sum()):,}")
        if rate < 0.10:
            print("  提示：正样本 < 10%，属于不平衡数据；禁用 accuracy，主看 AUC / KS / PR-AUC。")

    print("\n字段类型：")
    num_cols = df.select_dtypes(include="number").columns
    other_cols = [c for c in df.columns if c not in num_cols]
    print(f"  数值字段 {len(num_cols)} 个，非数值字段 {len(other_cols)} 个"
          + (f"（{'、'.join(other_cols)}）" if 0 < len(other_cols) <= 8 else ""))

    miss_cols = int((df.isna().mean() > 0).sum())
    const_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    print(f"  有缺失的字段 {miss_cols} 个，常量字段 {len(const_cols)} 个"
          + (f"（{'、'.join(const_cols[:8])}{'…' if len(const_cols) > 8 else ''}）" if const_cols else ""))
    info.update({"missing_cols": miss_cols, "constant_cols": len(const_cols)})
    print("=" * 64)
    return info


def main():
    ap = argparse.ArgumentParser(description="打印数据概况")
    ap.add_argument("--input", default=None, help="CSV 路径，默认 data/raw/train.csv")
    ap.add_argument("--target", default=C.TARGET_COL, help="标签列名")
    args = ap.parse_args()

    df = load_raw(args.input)
    describe(df, args.target)


if __name__ == "__main__":
    main()
