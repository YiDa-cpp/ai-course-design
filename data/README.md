# 数据集说明

数据文件不进 Git（`.csv` 等在 `.gitignore` 中），本地目录结构：

```
data/
├── raw/          原始数据，只读，不要改动
│   ├── train.csv
│   └── 字段解释.xlsx
└── processed/    清洗 / 特征工程后的中间数据
```

## 当前数据集

- 来源：天池「贷款违约预测」29157，<https://tianchi.aliyun.com/dataset/29157>
- `train.csv`：11,017 行 × 201 列，只读
- 结构：`user_id`（样本唯一标识）、`y`（0 未逾期 / 1 逾期）、`x_001`–`x_199`（脱敏特征）
- 正样本率：19.46%（2,144 逾期 / 8,873 未逾期）
- 验模数据：与训练集同结构，去掉 `y` 列；提交结果时用 `user_id` 对齐
- 字段含义：见根目录 [`data_dictionary.md`](../data_dictionary.md)，原始说明在 `raw/字段解释.xlsx`

## 拿到数据后的第一件事

```bash
python -m src.data --input data/raw/train.csv
```

会打印 shape、重复行、缺失 Top10、正样本率与字段类型，用来确认数据没下载错。

## 备选数据（不要和当前数据混用）

- UCI 信用卡违约：<https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients>
