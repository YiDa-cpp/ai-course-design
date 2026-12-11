# -*- coding: utf-8 -*-
"""D3 特征工程：数据划分、基础清洗、预处理 Pipeline。

设计原则（规划文档里的“三条铁律”第 2 条）：
所有填充、编码、缩放都放进 Pipeline，只在训练折上 fit，验证/测试只 transform。
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


def split_xy(df, target=C.TARGET_COL, id_col=C.ID_COL):
    """拆出特征矩阵 X 和标签 y，并丢掉主键列。"""
    drop = [c for c in (id_col, target) if c and c in df.columns]
    X = df.drop(columns=drop)
    y = df[target]
    return X, y


def split_data(df, target=C.TARGET_COL, seed=C.SEED,
               test_size=C.TEST_SIZE, valid_size=C.VALID_SIZE):
    """按 70 / 15 / 15 分层划分，返回 train / valid / test 三个 DataFrame。

    写法要点：先切出 test，再从剩余部分切 valid；这样比例才准确。
    """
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


def infer_columns(X):
    """按 dtype 把字段分成数值列 / 类别列。"""
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def basic_clean(df):
    """TODO(D3)：清洗与泄漏字段处理，返回清洗后的表。

    需要在这里做的事（对照规划文档 2.3 节验收标准）：
      1. 删除 ID、时间戳、贷后还款 / 催收字段、与标签同源的字段；
      2. 缺失率 > 80% 的列直接删；
      3. 明显异常值（如年龄 0 / 150）按业务规则处理；
      4. 只在“训练集统计量”上做分箱 / 盖帽，绝不使用全量数据。
    先不要在这里做分箱和编码，那是 Pipeline 的活。
    """
    return df


def build_preprocessor(numeric_cols, categorical_cols, scale=False):
    """构建预处理 Pipeline（缺失填充 + 编码 + 可选标准化）。

    scale=True 时对数值列做 StandardScaler，逻辑回归需要；树模型不需要。
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01)),
    ])

    return ColumnTransformer(
        [
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )
