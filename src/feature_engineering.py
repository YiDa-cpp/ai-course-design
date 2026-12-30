# -*- coding: utf-8 -*-
"""领域特征工程（D3.5）：在筛选后的原始字段上派生可解释的业务特征。

设计原则：
- 只做「逐行、无标签」的确定性变换，不依赖目标列，因此训练 / 交叉验证 / 预测
  三个阶段可以复用同一份代码，不存在用未来信息或折外标签做编码的泄漏；
- 对缺失列自动跳过：原始特征经缺失率 / 近常量筛选后列会变少，且预测入口只传入
  部分字段，函数必须对任意列子集健壮；
- 分母为 0 统一转成 NaN，由 LightGBM 原生按缺失值处理；
- 命名统一以 ``fe_`` 前缀开头，方便区分原始特征与衍生特征。
"""
import numpy as np
import pandas as pd

from .features import select_feature_columns

DOMAIN_PREFIX = "fe_"

# 领域特征的中文说明（图表 / 展示页 / 预测解释共用）
FEATURE_DESCRIPTIONS = {
    "fe_missing_cnt": "缺失字段数",
    "fe_flag_sum": "标签类字段数量",
    "fe_insure_cnt": "保险类字段数量",
    "fe_invest_cnt": "理财类字段数量",
    "fe_cards_total": "卡片总数（借记卡+贷记卡）",
    "fe_bank_cards_total": "银行业卡片总数",
    "fe_bank_card_conc": "银行卡集中度",
    "fe_tx_amt_per_cnt": "平均单笔交易金额",
    "fe_night_share": "夜间交易金额占比",
    "fe_online_share": "线上交易金额占比",
    "fe_credit_share": "信用卡交易金额占比",
    "fe_remote_share": "远程交易金额占比",
    "fe_finance_share": "金融类消费占比",
    "fe_tx_fail_rate": "交易失败率",
    "fe_active_month_ratio": "活跃月份占比",
    "fe_credit_active_ratio": "信用卡活跃月份占比",
    "fe_finance_active_ratio": "金融类活跃月份占比",
    "fe_repay_credit_ratio": "信用卡还款占比",
    "fe_tx_amt_per_month": "月均交易金额",
    "fe_loan_amt_per_cnt_30": "30天平均单笔放款额",
    "fe_loan_amt_per_cnt_90": "90天平均单笔放款额",
    "fe_loan_amt_per_cnt_180": "180天平均单笔放款额",
    "fe_loan_amt_per_org_30": "30天单机构平均放款额",
    "fe_loan_amt_per_org_90": "90天单机构平均放款额",
    "fe_loan_amt_per_org_180": "180天单机构平均放款额",
    "fe_loan_cnt_ratio_90_30": "90天/30天放款笔数比",
    "fe_loan_amt_ratio_90_30": "90天/30天放款金额比",
    "fe_loan_cnt_ratio_180_90": "180天/90天放款笔数比",
    "fe_loan_amt_ratio_180_90": "180天/90天放款金额比",
    "fe_loan_org_ratio_90_30": "90天/30天放款机构数比",
    "fe_loan_org_ratio_180_90": "180天/90天放款机构数比",
    "fe_loan_max_min_30": "30天最大/最小放款额比",
    "fe_loan_max_min_90": "90天最大/最小放款额比",
    "fe_loan_max_min_180": "180天最大/最小放款额比",
    "fe_latest_loan_ratio_30": "最近放款/30天放款总额比",
    "fe_loan_cnt_per_org_180": "180天单机构放款笔数",
    "fe_repay_fail_rate_30": "30天还款失败率",
    "fe_repay_fail_rate_90": "90天还款失败率",
    "fe_repay_fail_rate_180": "180天还款失败率",
    "fe_repay_insuff_rate_30": "30天余额不足失败率",
    "fe_repay_insuff_rate_90": "90天余额不足失败率",
    "fe_repay_insuff_rate_180": "180天余额不足失败率",
    "fe_repay_fail_org_rate_30": "30天还款失败机构占比",
    "fe_repay_fail_org_rate_90": "90天还款失败机构占比",
    "fe_repay_fail_org_rate_180": "180天还款失败机构占比",
    "fe_repay_insuff_org_rate_180": "180天余额不足失败机构占比",
    "fe_repay_success_rate_180": "180天还款成功率",
    "fe_repay_amt_loan_ratio_180": "180天还款额/放款额",
    "fe_repay_cnt_loan_ratio_180": "180天还款笔数/放款笔数",
    "fe_repay_dedup_ratio_90": "90天去重还款笔数占比",
    "fe_repay_amt_per_success_180": "180天平均单笔成功还款额",
    "fe_repay_fail_trend": "30天-90天还款失败率差",
    "fe_repay_fail_trend2": "90天-180天还款失败率差",
    "fe_repay_insuff_trend": "30天-90天余额不足失败率差",
    "fe_apply_succ_org_rate_30": "30天申请机构成功率",
    "fe_apply_succ_org_rate_90": "90天申请机构成功率",
    "fe_apply_succ_org_rate_180": "180天申请机构成功率",
    "fe_apply_succ_cnt_rate_30": "30天申请笔数成功率",
    "fe_apply_succ_cnt_rate_90": "90天申请笔数成功率",
    "fe_apply_succ_cnt_rate_180": "180天申请笔数成功率",
    "fe_apply_per_org_30": "30天单机构申请笔数",
    "fe_apply_per_org_90": "90天单机构申请笔数",
    "fe_apply_per_org_180": "180天单机构申请笔数",
    "fe_apply_org_ratio_90_30": "90天/30天申请机构数比",
    "fe_apply_org_ratio_180_90": "180天/90天申请机构数比",
    "fe_apply_cnt_ratio_90_30": "90天/30天申请笔数比",
    "fe_apply_cnt_ratio_180_90": "180天/90天申请笔数比",
    "fe_apply_reject_org_ratio_30": "30天申请被拒机构占比",
    "fe_apply_reject_org_ratio_90": "90天申请被拒机构占比",
    "fe_apply_reject_org_ratio_180": "180天申请被拒机构占比",
    "fe_loan_cnt_apply_cnt_180": "180天放款/申请笔数比",
    "fe_loan_org_apply_org_180": "180天放款/申请机构数比",
    "fe_repay_cnt_loan_cnt_180": "180天还款/放款笔数比",
}

# 领域特征公式规格（行业展示页 / JS 端复算也直接读取这份规格，保证与训练完全一致）
FE_SUMS = [
    ["fe_flag_sum", [f"x_{i:03d}" for i in range(6, 20)]],
    ["fe_insure_cnt", [f"x_{i:03d}" for i in range(9, 14)]],
    ["fe_invest_cnt", [f"x_{i:03d}" for i in range(14, 19)]],
    ["fe_cards_total", ["x_020", "x_021"]],
    ["fe_bank_cards_total", [f"x_{i:03d}" for i in range(34, 41)]],
]
FE_BANKS = [f"x_{i:03d}" for i in range(34, 41)]
FE_RATIOS = [
    ["fe_tx_amt_per_cnt", "x_045", "x_041"],
    ["fe_night_share", "x_067", "x_045"],
    ["fe_online_share", "x_078", "x_045"],
    ["fe_credit_share", "x_052", "x_045"],
    ["fe_remote_share", "x_059", "x_045"],
    ["fe_finance_share", "x_125", "x_045"],
    ["fe_tx_fail_rate", "x_088", "x_041"],
    ["fe_active_month_ratio", "x_042", "x_041"],
    ["fe_credit_active_ratio", "x_049", "x_041"],
    ["fe_finance_active_ratio", "x_122", "x_041"],
    ["fe_repay_credit_ratio", "x_064", "x_052"],
    ["fe_tx_amt_per_month", "x_046", "x_042"],
    ["fe_loan_amt_per_cnt_30", "x_133", "x_134"],
    ["fe_loan_amt_per_cnt_90", "x_138", "x_139"],
    ["fe_loan_amt_per_cnt_180", "x_143", "x_144"],
    ["fe_loan_amt_per_org_30", "x_133", "x_132"],
    ["fe_loan_amt_per_org_90", "x_138", "x_137"],
    ["fe_loan_amt_per_org_180", "x_143", "x_142"],
    ["fe_loan_cnt_ratio_90_30", "x_139", "x_134"],
    ["fe_loan_amt_ratio_90_30", "x_138", "x_133"],
    ["fe_loan_cnt_ratio_180_90", "x_144", "x_139"],
    ["fe_loan_amt_ratio_180_90", "x_143", "x_138"],
    ["fe_loan_org_ratio_90_30", "x_137", "x_132"],
    ["fe_loan_org_ratio_180_90", "x_142", "x_137"],
    ["fe_loan_max_min_30", "x_135", "x_136"],
    ["fe_loan_max_min_90", "x_140", "x_141"],
    ["fe_loan_max_min_180", "x_145", "x_146"],
    ["fe_latest_loan_ratio_30", "x_131", "x_133"],
    ["fe_loan_cnt_per_org_180", "x_144", "x_142"],
    ["fe_repay_fail_rate_30", "x_155", "x_153"],
    ["fe_repay_fail_rate_90", "x_168", "x_166"],
    ["fe_repay_fail_rate_180", "x_181", "x_179"],
    ["fe_repay_insuff_rate_30", "x_157", "x_153"],
    ["fe_repay_insuff_rate_90", "x_170", "x_166"],
    ["fe_repay_insuff_rate_180", "x_183", "x_179"],
    ["fe_repay_fail_org_rate_30", "x_151", "x_149"],
    ["fe_repay_fail_org_rate_90", "x_164", "x_162"],
    ["fe_repay_fail_org_rate_180", "x_177", "x_175"],
    ["fe_repay_insuff_org_rate_180", "x_178", "x_175"],
    ["fe_repay_success_rate_180", "x_180", "x_179"],
    ["fe_repay_amt_loan_ratio_180", "x_185", "x_143"],
    ["fe_repay_cnt_loan_ratio_180", "x_179", "x_144"],
    ["fe_repay_dedup_ratio_90", "x_169", "x_168"],
    ["fe_repay_amt_per_success_180", "x_185", "x_180"],
    ["fe_apply_succ_org_rate_30", "x_189", "x_188"],
    ["fe_apply_succ_org_rate_90", "x_193", "x_192"],
    ["fe_apply_succ_org_rate_180", "x_197", "x_196"],
    ["fe_apply_succ_cnt_rate_30", "x_191", "x_190"],
    ["fe_apply_succ_cnt_rate_90", "x_195", "x_194"],
    ["fe_apply_succ_cnt_rate_180", "x_199", "x_198"],
    ["fe_apply_per_org_30", "x_190", "x_188"],
    ["fe_apply_per_org_90", "x_194", "x_192"],
    ["fe_apply_per_org_180", "x_198", "x_196"],
    ["fe_apply_org_ratio_90_30", "x_192", "x_188"],
    ["fe_apply_org_ratio_180_90", "x_196", "x_192"],
    ["fe_apply_cnt_ratio_90_30", "x_194", "x_190"],
    ["fe_apply_cnt_ratio_180_90", "x_198", "x_194"],
    ["fe_apply_reject_org_ratio_30", "x_188", "x_189"],
    ["fe_apply_reject_org_ratio_90", "x_192", "x_193"],
    ["fe_apply_reject_org_ratio_180", "x_196", "x_197"],
    ["fe_loan_cnt_apply_cnt_180", "x_144", "x_198"],
    ["fe_loan_org_apply_org_180", "x_142", "x_196"],
    ["fe_repay_cnt_loan_cnt_180", "x_179", "x_144"],
]
FE_TRENDS = [
    ["fe_repay_fail_trend", "fe_repay_fail_rate_30", "fe_repay_fail_rate_90"],
    ["fe_repay_fail_trend2", "fe_repay_fail_rate_90", "fe_repay_fail_rate_180"],
    ["fe_repay_insuff_trend", "fe_repay_insuff_rate_30", "fe_repay_insuff_rate_90"],
]


def add_domain_features(X: pd.DataFrame) -> pd.DataFrame:
    """返回追加了领域特征的新 DataFrame（不修改入参，可重复调用）。"""
    existing = X.copy()
    out = pd.DataFrame(index=X.index)

    # 缺失画像
    out["fe_missing_cnt"] = X.isna().sum(axis=1)

    # 标签类 / 卡片类
    for name, cols in FE_SUMS:
        cs = [X[c] for c in cols if c in X.columns]
        if cs:
            out[name] = pd.concat(cs, axis=1).sum(axis=1, min_count=1)
    banks = [X[c] for c in FE_BANKS if c in X.columns]
    if banks and "fe_bank_cards_total" in out.columns:
        bm = pd.concat(banks, axis=1).max(axis=1)
        out["fe_bank_card_conc"] = bm / out["fe_bank_cards_total"].replace(0, np.nan)

    # 交易结构：金额/笔数、各类交易占比、活跃月比例、失败率
    for name, num, den in FE_RATIOS:
        if num in X.columns and den in X.columns:
            out[name] = X[num] / X[den].replace(0, np.nan)
        if name == "fe_repay_amt_per_success_180":
            for tname, a, b in FE_TRENDS:
                if a in out.columns and b in out.columns:
                    out[tname] = out[a] - out[b]

    # 趋势差：30/90/180 天失败率之差
    for name, a, b in FE_TRENDS:
        if name not in out.columns and a in out.columns and b in out.columns:
            out[name] = out[a] - out[b]

    out = out.replace([np.inf, -np.inf], np.nan)
    new_cols = [c for c in out.columns if c not in existing.columns]
    return pd.concat([existing, out[new_cols]], axis=1)


def fit_feature_set(X_train: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    """在训练集上确定最终入模列：筛选原始列 → 追加领域特征 → 删除全空列。

    领域特征在**全量原始字段**上计算（与 transform_feature_set 完全一致），
    再按筛选后的原始列 + 全部有效领域特征取列。返回 (列名列表, 训练矩阵)。
    """
    keep = select_feature_columns(X_train)
    full = add_domain_features(X_train)
    fe_cols = [c for c in full.columns if c.startswith(DOMAIN_PREFIX) and not full[c].isna().all()]
    cols = list(keep) + fe_cols
    return cols, full[cols]


def transform_feature_set(X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """把任意原始表（验证 / 测试 / 在线输入）变换成与训练一致的列集合与顺序。"""
    return add_domain_features(X).reindex(columns=columns)
