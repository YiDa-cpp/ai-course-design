# 银行贷款逾期预测

人工智能课程设计 · 第 2 题：基于集成学习的二分类风控建模。

给定借款人的申请信息与历史还款行为，预测其未来是否发生严重逾期，输出违约概率与 A/B/C/D 风险等级。

> 当前进度：**D3 特征工程完成**。`notebooks/02_features.ipynb` 已执行：删掉 51 个高缺失字段和 11 个近常量字段后保留 137 个特征，S1–S4 策略对比（最佳 CV AUC 0.783）、WOE/IV、不平衡策略都在里面；`src/features.py` 提供可复用的 Pipeline 与 `WoEEncoder`。D2 的 `01_eda.ipynb` 与基线（3 折 CV AUC 0.751）仍可用。

## 目录结构

```
.
├── app/
│   └── streamlit_app.py      # 可选：演示界面（D8）
├── configs/
│   └── lgbm.yaml             # LightGBM 参数与调参网格（D5–D6）
├── data/                     # 数据（被 .gitignore 忽略，不进仓库）
│   ├── README.md             # 数据来源与放置说明
│   ├── raw/                  # 原始数据，只读
│   └── processed/            # 清洗后的中间数据
├── notebooks/
│   ├── 01_eda.ipynb          # D2 探索性分析
│   ├── 02_features.ipynb     # D3 特征工程
│   ├── 03_models.ipynb       # D4–D6 模型对比与调参
│   └── 04_evaluation.ipynb   # D7 评估、阈值、SHAP
├── reports/
│   ├── figures/              # 报告插图（PNG）
│   └── tables/               # 指标 JSON、实验记录表
├── src/
│   ├── config.py             # 路径、种子、划分比例、风险阈值
│   ├── data.py               # 读数据 + 打印概况
│   ├── features.py           # 划分、清洗、预处理 Pipeline
│   ├── evaluate.py           # AUC / KS / PR-AUC / 阈值分析
│   ├── train.py              # 基线训练（Dummy / LR）
│   └── predict.py            # 批量预测 + 风险分级
├── tests/
│   └── test_predict.py       # 冒烟测试（无需数据）
├── data_dictionary.md        # D1 数据字典：201 个字段的含义、类型、缺失率
├── requirements.txt
└── README.md
```

## 快速开始

```bash
# 1. 建虚拟环境（Python 3.10–3.12，本机用 3.12）
py -3.12 -m venv .venv
.venv\Scripts\activate

# 2. 装依赖（慢的话加清华源：-i https://pypi.tuna.tsinghua.edu.cn/simple）
pip install -r requirements.txt

# 3. 放数据：把下载的 CSV 放到 data/raw/train.csv（来源见 data/README.md）
```

三条命令跑通：

```bash
python -m src.data --input data/raw/train.csv          # 看数据概况
python -m src.train --folds 5                          # 训练基线（Dummy + LR）
python -m src.predict --model models/baseline_lr.joblib \
    --input data/raw/sample.csv --output reports/pred.csv
```

跑测试：

```bash
python -m unittest discover -s tests -v
```

## 代码完成度

| 模块 | 状态 | 对应计划 |
|---|---|---|
| `notebooks/01_eda.ipynb` | ✅ 已执行（7 图 + 5 条结论） | D2 |
| `notebooks/02_features.ipynb` | ✅ 已执行（3 图 + 特征清单 / IV / 不平衡表） | D3 |
| `src/data.py` | ✅ 可运行 | D1 |
| `src/config.py` | ✅ 可运行（改阈值、列名、种子都在这里） | — |
| `src/features.py` | ✅ 划分 / 清洗 / Pipeline / WOE / IV 全部可用 | D3 |
| `src/evaluate.py` | ✅ AUC / KS / PR-AUC / 阈值扫描 / 业务成本阈值 | D4 |
| `src/train.py` | ✅ 基线可运行（真实数据 3 折 CV AUC 0.751，验证集 0.741）；LightGBM / 调参待接入（见文件末尾 TODO） | D4–D6 |
| `src/predict.py` | ✅ 批量预测 + A/B/C/D 风险分级 | D8 |
| `app/streamlit_app.py` | 🟡 页面已搭好，表单字段待替换为真实字段 | D8 |

## 数据来源

当前数据已就位：天池 29157 的 `train.csv`，11,017 行 × 201 列（`user_id` + `y` + `x_001`–`x_199`），正样本率 19.46%。字段含义与缺失率见 `data_dictionary.md`，数据说明见 `data/README.md`。

换数据集时只改 `src/config.py` 里的 `TARGET_COL` 和 `ID_COL`。

1. **首选**：天池数据集 29157 —— https://tianchi.aliyun.com/dataset/29157
2. **备选**：UCI Default of Credit Card Clients —— https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

## 实验记录

每次实验在 `reports/tables/` 留一份 JSON（或汇总成 `experiments.csv`），字段：实验 ID、日期、数据版本、特征版本、模型、关键参数、CV AUC、KS、备注。评估口径统一走 `src/evaluate.py`，不要各写各的。

## 约定

- **只提交代码**：数据（`data/`、`*.csv`）、模型（`models/`、`*.joblib`）、环境（`.venv/`）、IDE 配置都不进 Git，规则见 `.gitignore`。
- **测试集只碰一次**：调参和阈值都在验证集完成，D7 才打开测试集。
- **先划分再 fit**：所有预处理进 Pipeline，禁止全量 fit 后再划分。

## 已知问题

- **中文路径 + joblib 并行**：路径含中文时 `n_jobs=-1` 会让 joblib 的 loky 报 `UnicodeEncodeError`（resource_tracker 用 ASCII 编码路径）。`src/train.py` 已固定 `n_jobs=1`；D5–D6 要并行调参时，先设 `JOBLIB_TEMP_FOLDER=C:\Temp\joblib` 再开多进程。
- **类别权重让概率偏高**：基线 LR 用了 `class_weight="balanced"`，概率整体偏大（0.3 阈值下 58% 判拒贷），D7 做阈值选择与概率校准后才是业务可用口径。
- **HTTP 代理/镜像**：本机 pip 直连 pypi 会卡住，装依赖用 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。
