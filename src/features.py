# -*- coding: utf-8 -*-
"""D3 特征工程：划分、缺失处理、WOE/IV、预处理 Pipeline。

设计原则（规划文档里的“三条铁律”第 2 条）：
所有填充、编码、分箱、缩放都放进 Pipeline，只在训练折上 fit，验证/测试只 transform。
缺失率、IV 等统计量一律在训练集上算，验证集只用来选方案。
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C

HIGH_MISSING = 0.8      # 缺失率超过 80% 的列整列剔除
NEAR_CONSTANT = 0.99    # 众数占比超过 99% 视为近常量


# ---------------------------------------------------------------- 划分
def split_xy(df, target=C.TARGET_COL, id_col=C.ID_COL):
    """拆出特征矩阵 X 和标签 y，并丢掉主键列。"""
    drop = [c for c in (id_col, target) if c and c in df.columns]
    X = df.drop(columns=drop)
    y = df[target]
    return X, y


def split_data(df, target=C.TARGET_COL, seed=C.SEED,
               test_size=C.TEST_SIZE, valid_size=C.VALID_SIZE):
    """按 70 / 15 / 15 分层划分，返回 train / valid / test 三个 DataFrame。"""
    tmp, test = train_test_split(
        df, test_size=test_size, stratify=df[target], random_state=seed
    )
    valid_ratio = valid_size / (1.0 - test_size)
    train, valid = train_test_split(
        tmp, test_size=valid_ratio, stratify=tmp[target], random_state=seed
    )
    return (
        train.reset_index(drop=True),
        valid.reset_index(drop=True),
        test.reset_index(drop=True),
    )


# ---------------------------------------------------------------- 列筛选
def infer_columns(X):
    """按 dtype 把字段分成数值列 / 类别列。"""
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def high_missing_columns(df, threshold=HIGH_MISSING):
    """返回缺失率超过 threshold 的列（只在训练集上调用）。"""
    miss = df.isna().mean()
    return miss[miss > threshold].index.tolist()


def near_constant_columns(df, share=NEAR_CONSTANT):
    """返回众数占比超过 share 的列，含全常量列（NaN 也算一种取值）。"""
    cols = []
    for c in df.columns:
        vc = df[c].value_counts(dropna=False, normalize=True)
        if len(vc) and vc.iloc[0] > share:
            cols.append(c)
    return cols


def drop_columns(X, cols):
    return X.drop(columns=[c for c in cols if c in X.columns])


def select_feature_columns(X, missing_threshold=HIGH_MISSING, const_share=NEAR_CONSTANT):
    """按训练集统计量选列：先删高缺失，再删近常量，返回保留的列名列表。"""
    X1 = drop_columns(X, high_missing_columns(X, missing_threshold))
    keep = [c for c in X1.columns if c not in near_constant_columns(X1, const_share)]
    return keep


def basic_clean(df):
    """轻量清洗：去重、删常量列。缺失率筛选需要训练集统计量，在建模流程里做。"""
    out = df.drop_duplicates()
    return out.drop(columns=near_constant_columns(out))


# ---------------------------------------------------------------- 预处理
def build_preprocessor(numeric_cols, categorical_cols, scale=False, add_indicator=False):
    """构建预处理 Pipeline（缺失填充 + 编码 + 可选标准化）。

    add_indicator=True 时，每个有缺失的列额外生成一个 0/1 缺失指示列——
    本数据集的缺失是信息性的（见 01_eda），这一步是 D3 的关键改动。
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=add_indicator))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown",
                                  add_indicator=add_indicator)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01)),
    ])

    return ColumnTransformer(
        [
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )


# ---------------------------------------------------------------- WOE / IV
class WoEEncoder(BaseEstimator, TransformerMixin):
    """有监督分箱 + WOE 编码。

    - 数值列：按分位数切 10 箱（重复边界自动合并），单独一箱放缺失；
    - 类别列：每个取值一箱，缺失单独一箱；
    - WOE = ln(P(箱|好) / P(箱|坏))，值越大越安全；
    - IV = Σ (P(坏) - P(好)) · ln(P(坏)/P(好))，用于筛特征。

    fit 只看训练折的 y；transform 不用标签，所以放进 CV Pipeline 不会泄漏。
    """

    def __init__(self, bins=10, smoothing=0.5, min_iv=0.0):
        self.bins = bins
        self.smoothing = smoothing
        self.min_iv = min_iv

    def fit(self, X, y):
        X = pd.DataFrame(X)
        y = np.asarray(y).astype(int)
        n_bad = int(y.sum())
        n_good = len(y) - n_bad

        self.edges_ = {}
        self.woe_maps_ = {}
        self.iv_ = {}
        self.keep_ = []

        for col in X.columns:
            s = X[col]
            if pd.api.types.is_numeric_dtype(s):
                vals = s.dropna()
                try:
                    _, edges = pd.qcut(vals, self.bins, retbins=True, duplicates="drop")
                except ValueError:
                    edges = np.array([-np.inf, np.inf], dtype=float)
                edges = np.asarray(edges, dtype=float)
                edges[0], edges[-1] = -np.inf, np.inf
                edges = np.unique(edges)
                b = pd.cut(s, edges, include_lowest=True)
                if b.isna().any():
                    b = b.cat.add_categories(["__MISSING__"]).fillna("__MISSING__")
                self.edges_[col] = edges
            else:
                b = s.astype(object).where(s.notna(), "__MISSING__")
                self.edges_[col] = None

            g = (
                pd.DataFrame({"b": b, "y": y})
                .groupby("b", observed=False)["y"]
                .agg(["sum", "count"])
            )
            bad = g["sum"].to_numpy(dtype=float)
            good = g["count"].to_numpy(dtype=float) - bad
            dist_bad = (bad + self.smoothing) / (n_bad + 2 * self.smoothing)
            dist_good = (good + self.smoothing) / (n_good + 2 * self.smoothing)

            with np.errstate(divide="ignore", invalid="ignore"):
                woe = np.log(dist_good / dist_bad)
                contrib = (dist_bad - dist_good) * np.log(dist_bad / dist_good)
            woe = np.nan_to_num(woe, nan=0.0, posinf=0.0, neginf=0.0)
            iv = float(np.nansum(contrib))

            self.woe_maps_[col] = dict(zip(g.index, woe))
            self.iv_[col] = iv
            if iv >= self.min_iv:
                self.keep_.append(col)

        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = {}
        for col in self.keep_:
            if col not in X.columns:
                continue
            s = X[col]
            if self.edges_[col] is not None:
                b = pd.cut(s, self.edges_[col], include_lowest=True)
                if b.isna().any():
                    b = b.cat.add_categories(["__MISSING__"]).fillna("__MISSING__")
            else:
                b = s.astype(object).where(s.notna(), "__MISSING__")
            out[col] = (
                b.astype(object)
                .map(self.woe_maps_[col])
                .fillna(0.0)
                .astype(float)
            )
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.keep_, dtype=object)


def woe_table(X, y, bins=10):
    """在给定数据上拟合并返回 IV 表（只用于看特征、写报告，不参与 CV）。"""
    enc = WoEEncoder(bins=bins).fit(X, y)
    return pd.Series(enc.iv_, name="iv").sort_values(ascending=False)


def build_woe_pipeline(model, bins=10, min_iv=0.0, scale=True):
    """WOE + 标准化 + 模型，供逻辑回归这类线性模型使用。"""
    steps = [("woe", WoEEncoder(bins=bins, min_iv=min_iv))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", model))
    return Pipeline(steps)
