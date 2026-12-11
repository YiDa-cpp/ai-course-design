# -*- coding: utf-8 -*-
"""银行贷款逾期预测：课程设计项目包。

模块划分：
    config.py     路径、种子、阈值等全局配置
    data.py       读取数据、打印概况（D1）
    features.py   划分、清洗、预处理 Pipeline（D2–D3）
    evaluate.py   AUC / KS / PR-AUC / 阈值分析（D4）
    train.py      基线训练入口（D4），后续接 LightGBM（D5–D6）
    predict.py    批量预测与风险分级（D8）
"""
