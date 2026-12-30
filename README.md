# 银行贷款逾期预测

人工智能课程设计 · 第 2 题：基于集成学习的二分类风控建模。

给定借款人的申请信息与历史还款行为，预测其未来是否发生严重逾期，输出违约概率与 A/B/C/D 风险等级。

> 当前进度：**D1–D10 全部完成**。最终模型 XGBoost（调参 + 73 个领域特征，210 列入模；重复 5×3 折 AUC 0.7943，相对旧版基线 p=3.5×10⁻⁵；测试集一次性 AUC 0.8055 / KS 0.4887），均衡阈值 0.13，A/B/C/D 按验证集分位数（A≥0.519 / B≥0.344 / C≥0.124）分级；`python -m src.predict`、**动态 Web 指挥舱（webapp.py）**、Streamlit 演示页、内置真实模型的静态展示页、课程设计报告与操作手册均已交付，11 条测试通过。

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
│   └── 02_features.ipynb     # D3 特征工程
├── reports/
│   ├── figures/              # 报告插图（PNG）
│   └── tables/               # 指标 JSON、实验记录表
├── src/
│   ├── config.py             # 路径、种子、划分比例、风险阈值
│   ├── data.py               # 读数据 + 打印概况
│   ├── features.py           # 划分、清洗、预处理 Pipeline
│   ├── feature_engineering.py # 73 个领域衍生特征（训练/推理共用）
│   ├── ensemble.py           # 多种子平均 / 软投票封装
│   ├── evaluate.py           # AUC / KS / PR-AUC / 阈值分析
│   ├── train.py              # 基线训练（Dummy / LR / 浅层树）
│   ├── train_gbm.py          # 集成模型对比 + LightGBM 随机搜索
│   ├── compare_models.py     # 6 候选重复 CV、配对检验、软投票准入
│   └── predict.py            # 批量预测 + 风险分级（自动派生领域特征）
├── tools/
│   ├── build_site.py         # 生成 index.html（内联真实模型推理 + 测试台）
│   ├── export_web_model.py   # 导出最终 XGBoost 与 30 条测试台样本
│   ├── web_model.js          # 浏览器/Node 共用的离线推理实现
│   ├── _verify_web_model.mjs # JS 与 Python 对拍
│   ├── build_report.py       # 生成课程设计报告 docx
│   └── build_manual.py       # 生成操作手册 docx
├── app.py                    # Streamlit 单笔实时预测（11 字段 + 单特征 SHAP）
├── webapp.py                 # 动态 Web 服务：实时预测 / SHAP / 测试台 / 阈值实验室 / CSV 批量
├── webapp.html               # 动态 Web 指挥舱前端（深色风控大屏，fetch 调用 webapp.py）
├── start.py                  # 一键启动器（菜单 / 演示 / 自检 / 重跑全流程）
├── 启动项目.bat               # Windows 双击入口（等同 python start.py）
├── tests/
│   └── test_predict.py       # 冒烟测试（无需数据）
├── data_dictionary.md        # D1 数据字典：201 个字段的含义、类型、缺失率
├── index.html                # 一页式静态展示页（阈值滑块 + 真实模型试算 + 测试台）
├── 模型测试指南.md            # 5 层测试方法与通过标准
├── 使用教程.md                # 启动器与四种使用方式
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
python -m src.compare_models                           # 6 候选重复 CV 选型
python -m src.evaluate_final                           # 全量重训 + 测试集评估
python tools/export_web_model.py                       # 导出浏览器端模型
python tools/build_site.py                             # 刷新展示页
python -m src.predict --input data/raw/train.csv --output reports/pred.csv
```

跑测试：

```bash
python -m unittest discover -s tests -v
```

## 一键启动（推荐）

不想记命令时，直接双击项目根目录的 **`启动项目.bat`**（或在终端执行 `python start.py`），会弹出菜单：

1. **启动动态 Web 指挥舱（推荐）**：`http://127.0.0.1:8600`，实时预测 + SHAP + 真实样本测试台 + 阈值实验室 + CSV 批量打分
2. 启动完整演示：静态展示页 + `app.py`（11 字段 + 单特征 SHAP）
3. 启动完整演示：静态展示页 + `app/streamlit_app.py`（单条 + 批量上传）
4. 只打开静态展示页 `index.html`
5. 重跑完整训练 / 评估 / 文档流程（约 20–30 分钟，会先确认）
6. 环境与产物自检（关键文件、依赖、单元测试）

也可以跳过菜单直接传参：

```bash
python start.py web                  # 动态 Web 指挥舱（8600 起自动选空闲端口）
python start.py demo                 # 静态页 + app.py
python start.py demo --app full      # 静态页 + app/streamlit_app.py
python start.py site                 # 只打开 index.html
python start.py app --port 8502      # 只启动 app.py
python start.py full --yes           # 重跑全流程（不询问）
python start.py check                # 自检
```

脚本会自动使用 `.venv` 里的 Python；8501（Streamlit）/ 8600（动态 Web）端口被占用时自动换下一个空闲端口（也可用 `--port` 指定）。启动后在终端按 `Ctrl+C` 或直接关闭窗口即可停止服务。

## 在线展示页

`index.html` 是一页式展示：动态 Web 指挥舱入口 → 数据 → 方法 → 结果 → 阈值决策（可拖动滑块）→ 可解释 → 在线试算 → 模型测试台 → 结论。适合答辩时直接投屏，也可以发给老师看。页面内嵌 730 KB 的真实 XGBoost 模型（`reports/tables/web_model.json`）：「在线试算」可套用 4 个真实客户画像或拖动 11 个字段，支持自动演示；「模型测试台」从测试划分中抽 30 条真实样本（正负各 15），现场打分并与真实标签对照，可一键批量统计混淆矩阵；ROC/PR 曲线由测试集真实预测绘制。

## 动态 Web 指挥舱（推荐演示方式）

`webapp.py` 是一个**标准库实现的本地 HTTP 服务**（无需额外依赖），加载最终 `models/final_model_full.joblib`（210 特征 XGBoost），打开 `webapp.html` 即得到深色实时演示大屏：

- **实时预测**：页面直接调用后端 `/api/predict`，约 70 ms 返回违约概率、A/B/C/D 风险等级、审批建议与 Top8 SHAP 贡献（红推高 / 绿拉低）。
- **真实样本测试台**：从 30 条测试集样本中抽取（正负各 15），先隐藏标签再揭示，可与线上模型参考概率对拍；支持一键批量测完 30 条。
- **阈值实验室**：拖动阈值实时看通过率 / 通过样本逾期率 / 召回 / 期望成本（数据来自全量测试点），主预测与测试台同步。
- **CSV 批量打分**：上传含 199 原始列的 CSV，下载带概率 / 等级 / 决策结果的 CSV。
- **启动方式**：双击 `启动项目.bat` 选 1，或 `.venv\Scripts\python.exe start.py web`；默认 `http://127.0.0.1:8600`（`--port` 可指定）。
- 测试步骤与通过标准见 `模型测试指南.md`（第 1 节「动态 Web 指挥舱」），界面与接口说明见 `使用教程.md`。

- 本地查看：双击 `index.html` 即可（不需要装 Python，图片与脚本都在仓库里）
- 部署到 GitHub Pages：仓库 **Settings → Pages → Source 选 Deploy from a branch**，Branch 选 `main`、目录选 `/ (root)`，保存后访问 `https://YiDa-cpp.github.io/ai-course-design/`
- 重新生成：`python tools/build_site.py`（会重新读取 `reports/tables/` 的阈值表与指标，保证页面和最新结果一致）

## 课程设计报告

- 正文：`银行信贷逾期预测_课程设计报告.docx`，按课程模板的十章结构撰写（摘要、绪论、环境与原理、数据与设计、实现、实验、测试、总结、参考文献、附录）。
- 仅保留 docx（可编辑，提交前直接补封面信息；不再保留 PDF 副本，如学校要求 PDF 可用 Word 另存为）。
- 重新生成：`python tools/build_report.py`；图表来自 `reports/figures/`，数值来自 `reports/tables/`，改完实验重跑脚本即可同步。
- 提交前只需补封面姓名、学号、班级与指导教师。

## 操作手册

- 正文：`银行信贷逾期预测_操作手册.docx`，含环境安装、五种使用方式（**动态 Web 指挥舱 `webapp.py`** / `index.html` / `app.py` / `app/streamlit_app.py` / `python -m src.predict`）、全流程复现命令、关键参数、产物清单、故障排查与演示流程。
- 仅保留 docx（不再保留 PDF 副本）。
- 重新生成：`python tools/build_manual.py`。

## 模型测试指南

- 正文：`模型测试指南.md`，覆盖动态 Web 指挥舱（实时预测 / 测试台 / 阈值实验室 / CSV 上传的验证步骤）、11 条单元测试、全量评估口径、5×3 折对比、阈值方案、浏览器内模型对拍（误差 3.66×10⁻⁷）与网页测试台 30 条样本（准确率 80.0%，TP13/FN2/FP4/TN11），以及各演示入口的验证步骤与通过标准。
- 一键自检：`python start.py check`。

## 代码完成度

| 模块 | 状态 | 对应计划 |
|---|---|---|
| `notebooks/01_eda.ipynb` | ✅ 已执行（7 图 + 5 条结论） | D2 |
| `notebooks/02_features.ipynb` | ✅ 已执行（3 图 + 特征清单 / IV / 不平衡表） | D3 |
| `src/data.py` | ✅ 可运行 | D1 |
| `src/config.py` | ✅ 可运行（改阈值、列名、种子都在这里） | — |
| `src/features.py` | ✅ 划分 / 清洗 / Pipeline / WOE / IV 全部可用 | D3 |
| `src/feature_engineering.py` | ✅ 73 个领域特征（交易/放款/申请/持卡/趋势） | D3 增强 |
| `src/evaluate.py` | ✅ AUC / KS / PR-AUC / 阈值扫描 / 业务成本阈值 | D4 |
| `src/train.py` | ✅ 基线三件套（Dummy / LR / 决策树），统一评估 | D4 |
| `src/train_gbm.py` | ✅ LightGBM / XGBoost / 随机森林对比，随机搜索 + 早停 | D5 |
| `src/compare_models.py` | ✅ 6 候选重复 5×3 折 CV、配对 t 检验、软投票准入、自动选型 | D6 |
| `src/evaluate_final.py` | ✅ 阈值扫描 / 风险分级 / SHAP / 错误分析 / 测试集一次性评估（支持 XGBoost） | D7 |
| `src/predict.py` | ✅ 真实模型 + 领域特征派生 + 特征名对齐 + A/B/C/D 分级（默认阈值 0.13） | D8 |
| `app.py` | ✅ 单条表单（11 个真实字段）+ 单特征 SHAP 解释 | D8 |
| `app/streamlit_app.py` | ✅ 单条表单（12 个真实字段）+ 批量上传 + 结果下载 | D8 |
| `webapp.py` / `webapp.html` | ✅ 动态 Web 指挥舱：实时预测 + SHAP + 测试台 + 阈值实验室 + CSV 批量 | D8 增强 |

## 基线结果（D4）

137 个特征、7,711 行训练、1,653 行验证，5 折 CV；测试集未动。

| 模型 | CV AUC | 验证 AUC | KS | PR-AUC | F1 / Precision / Recall |
|---|---|---|---|---|---|
| Dummy（先验） | 0.5000 ± 0.0000 | 0.5000 | 0.035 | 0.195 | 0 / 0 / 0 |
| 逻辑回归（balanced） | 0.7657 ± 0.0170 | 0.7481 | 0.399 | 0.382 | 0.465 / 0.365 / 0.640 |
| 决策树（depth=4） | 0.7437 ± 0.0134 | 0.7280 | 0.388 | 0.349 | 0.460 / 0.328 / 0.770 |

图见 `reports/figures/11_baseline_roc_pr.png`，表见 `reports/tables/baseline_results.csv`。浅层树没有赢过线性模型，说明当前特征与标签的关系以单调/线性为主；D5 的 LightGBM 要验证的是「非线性交互 + 缺失原生处理」能不能把 AUC 再抬一档。

## 集成模型结果（D5）

同一套 137 特征、同一个验证集；LightGBM / XGBoost 原生处理缺失，随机森林用中位数填充。固定模型 5 折 CV，调参用 3 折随机搜索 20 组。

| 模型 | CV AUC | 验证 AUC | KS | PR-AUC |
|---|---|---|---|---|
| LightGBM（固定参数） | 0.7639 ± 0.0130 | 0.7542 | 0.392 | 0.409 |
| XGBoost（固定参数） | 0.7774 ± 0.0112 | 0.7596 | 0.401 | 0.405 |
| 随机森林（depth=10） | 0.7855 ± 0.0155 | **0.7667** | **0.443** | 0.409 |
| LightGBM（调参 + 早停 396 棵） | 0.7854 ± 0.0101 | 0.7653 | 0.418 | 0.406 |

- 集成模型整体比 D4 的 LR 基线（0.748）高 1–2 个点，说明非线性交互确实存在，只是幅度不大。
- 随机森林的 KS 0.443 最高，排序能力最强；LightGBM 调参后 KS 0.418，已经追近。
- 调参把 LightGBM 从 0.754 抬到 0.765（+1.1 个点），最佳参数：`num_leaves=63, learning_rate=0.02, min_child_samples=200, colsample_bytree=0.6, subsample=0.8, reg_lambda=20`，早停得到 396 棵树。
- 差距在噪声范围内：训练集只有 7.7k 行，验证集 1.6k 行，AUC 差 0.002 没有统计意义，D6 会用重复交叉验证复核。
- 产出：`reports/tables/gbm_metrics.json`、`reports/tables/experiments.csv`、`reports/figures/12_gbm_roc_pr.png`、`models/lgbm_tuned.joblib`。

## 模型复核与定型（D6）

用 `RepeatedStratifiedKFold(5 折 × 3 次)` 在同一组 15 个折上复核 6 个候选：旧版 137 特征 LightGBM 基线、LightGBM（原参数/调参 + 领域特征）、XGBoost（调参 + 领域特征）、多种子平均 LightGBM、LGBM+XGBoost 软投票。领域特征由 `src/feature_engineering.py` 在划分之后派生，训练与推理共用同一份代码。

| 模型（入模 210 特征，旧基线 137） | 重复 CV AUC（15 折） | 与最佳单模型配对 p 值 | 说明 |
|---|---|---|---|
| 软投票 LGBM+XGB | 0.7948 ± 0.0156 | 0.236 | 最高但未过准入（需 Δ≥0.002 且 p<0.05） |
| **XGBoost（调参 + 领域特征）** | **0.7943 ± 0.0155** | 基准 | **最终模型** |
| 多种子平均 LightGBM | 0.7941 ± 0.0154 | 0.636 | 5 个随机种子概率平均 |
| LightGBM（原参数 + 领域特征） | 0.7938 ± 0.0156 | 0.277 | 领域特征增益 |
| LightGBM（调参 + 领域特征） | 0.7932 ± 0.0158 | 0.149 | 特征工程 + 调参 |
| 旧版基线 LightGBM（137 特征） | 0.7902 ± 0.0162 | 3.5×10⁻⁵ | v1 口径，对照 |

- 对比旧版基线，加入领域特征后默认 LightGBM 提升到 0.7938（+0.0036，p≈0.0003），增益主要来自领域特征而不是调参；**XGBoost 调参 + 领域特征成为最佳单模型**（0.7943），相对旧版基线 p=3.5×10⁻⁵。
- 软投票（LGBM+XGB）平均最高 0.7948，但只比 XGB 高 0.0005、配对 p=0.236；按「Δ ≥ 0.002 且 p < 0.05」的准入规则不保留，避免为了小数点后第四位增加推理成本与解释难度。
- 最终 XGBoost 参数：`max_depth=5, learning_rate=0.015, n_estimators=700, subsample=0.7, colsample_bytree=0.5, min_child_weight=10, reg_lambda=50, gamma=0.5`；验证集 AUC 0.7725 / KS 0.4477。
- 重复 CV 比单次验证高约 0.02，说明验证集这一折偏难；报告里以重复 CV 为主、验证集为辅，两个口径都写。
- 产出：`reports/tables/model_comparison.csv`、`reports/tables/model_comparison.json`、`reports/figures/13_repeated_cv.png`、`models/final_model.joblib`。

## 评估、阈值与解释（D7）

阈值、分级、SHAP 全部在验证集上完成；测试集只打开一次，只看结果、不再调整。最终模型为 XGBoost（210 特征），由 D6 选出后在全量重训前先在训练集拟合评估。

验证集 1,653 行（违约率 19.5%），成本按「漏判坏客户 = 5、误拒好客户 = 1」计：

| 业务口径 | 阈值 | 通过率 | 通过样本逾期率 | 召回率 | 精确率 | 期望成本 |
|---|---|---|---|---|---|---|
| 保守（坏账 ≤ 5%） | 0.07 | 35.3% | 4.45% | 91.9% | 27.7% | 903 |
| **均衡（成本最低）** | **0.13** | **51.0%** | **5.93%** | **84.5%** | **33.6%** | **788** |
| 激进（坏账 ≤ 12%） | 0.29 | 73.4% | 11.70% | 55.9% | 41.0% | 969 |

- 均衡阈值 0.13 的成本 788，比保守低 115、比激进低 181；三档都写进报告，让业务方按风险偏好选，而不是只给一个数字。
- 风险分级按验证集分位数：A ≥ 0.519（占 5%，实际逾期 **47.0%**）、B ≥ 0.344（15%，41.9%）、C ≥ 0.124（30%，26.4%）、D（50%，5.8%），等级与逾期率严格单调。
- 全局 SHAP Top5：`fe_tx_amt_per_cnt` 平均单笔交易金额、`fe_loan_amt_per_cnt_180` 180 天平均每笔放款金额、`x_122` 金融类交易月份数、`x_127` 金融类消费金额均值/标准差、`x_146` 180 天最大单笔放款金额——领域汇总特征跃升前二，「单笔金额异常放大 + 多头借贷 + 金融消费活跃」是主信号。
- 个体解释：`17_shap_waterfall_high.png`、`18_shap_waterfall_low.png`，并在 `reports/tables/shap_demo.json` 保存 5 个示范客户的前 8 个贡献特征，供 `app.py` 与展示页离线调用。
- 错误分析（t=0.13）：验证集漏过 50 个坏客户（15.5%）、误拒 538 个好客户（36.5%）；明细见 `reports/tables/error_cases.csv`，报告 6.3 节据此写「错在什么人身上」。
- 测试集一次性评估：AUC **0.8055** / KS **0.4887** / PR-AUC **0.4611** / F1 **0.4956**（t=0.13），通过率 51.1%，通过样本逾期率 **4.97%**（全样本 19.5%）。测试集比验证集高 3 个点，属于这一折偏易，不是调参痕迹——阈值在测试集上没有任何调整。
- 树模型概率没有校准（类别权重让它整体偏高），A/B/C/D 用分位数定义恰好绕开这个问题；报告里说明「分级是相对排序，不是绝对违约概率」。
- 产出：`reports/figures/14_threshold_cost.png`–`20_feature_importance.png`、`reports/tables/{threshold_analysis,risk_grades,shap_top_features,error_cases}.csv`、`reports/tables/final_metrics.json`、`models/final_model_full.joblib`、`reports/tables/web_model.json`。

## 工程化与演示（D8）

- 预测入口 `python -m src.predict`：默认加载 `models/final_model_full.joblib`；按模型 `feature_name_` 对齐输入列，缺字段补 NaN（XGBoost 原生支持），多余的 `user_id`/`y` 自动忽略，并在推理时自动派生可用原始字段对应的领域特征。实跑 11,017 行：模型特征 210 个、拒贷 49.21%（5,421 条），A/B/C/D = 781 / 1450 / 3307 / 5479。
- 单笔实时预测 Demo：根目录 `app.py`（11 个核心字段、中位数补齐 210 特征、默认阈值 0.13、单特征 SHAP 解释），运行 `streamlit run app.py`。实测默认参数概率 21.82%（C 档、拒贷）。
- **动态 Web 指挥舱**：`webapp.py` + `webapp.html`，标准库 HTTP 服务直接加载 `final_model_full.joblib`，实时返回概率 / 等级 / 决策 / Top8 SHAP，并提供真实样本测试台、阈值实验室与 CSV 批量打分；`start.py web` 一键启动到 `http://127.0.0.1:8600`。
- 演示页面（可选加分项）：`pip install streamlit` 后运行 `streamlit run app/streamlit_app.py`。单条表单 12 个真实字段（年龄、房产、卡等级、金融交易月份/金额、放款金额与笔数、失败还款机构数、申请机构数等），其余字段留空自动按缺失处理；侧边栏可切换阈值，批量上传 CSV 可下载打分结果。
- 静态展示页：`index.html` 由 `tools/build_site.py` 生成，阈值滑块数据来自 `threshold_analysis.csv`，ROC/PR 曲线来自测试集预测，内置 `web_model.json` 的纯 JavaScript 推理（与 Python 对拍最大误差 3.66×10⁻⁷），可离线演示。
- 测试：`python -m unittest discover -s tests -v` 共 **11** 条，覆盖分级边界/单调/NaN、概率输出、缺字段补齐、多余列忽略、列序对齐、阈值覆盖、默认阈值取 config、无 `feature_name_` 模型的回退、输入表不被修改、领域特征派生。
- 验收三条命令（全新环境）：`python -m src.data --input data/raw/train.csv` → `python -m src.evaluate_final` → `python -m src.predict --input data/raw/train.csv`；演示页用 Streamlit `AppTest` 无头跑通，0 异常。
- 产出：`src/predict.py`、`src/feature_engineering.py`、`app.py`、`app/streamlit_app.py`、`tools/export_web_model.py`、`tools/web_model.js`、`tests/test_predict.py`。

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
- **类别权重让概率偏高**：基线 LR 与树模型用了 `class_weight/scale_pos_weight`，概率整体偏大，D7 采用分位数分级与阈值选择规避，若要精确期望损失仍需概率校准。
- **HTTP 代理/镜像**：本机 pip 直连 pypi 会卡住，装依赖用 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。
