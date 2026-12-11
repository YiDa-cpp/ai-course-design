# 数据集说明
#
# 这个目录被 .gitignore 忽略，数据集不会进仓库（.csv 也在忽略列表里）。
# 本地目录结构：
#
#   data/
#   ├── raw/         原始数据，只读，不要改动
#   │   └── train.csv
#   └── processed/   清洗 / 特征工程后的中间数据
#
# 数据来源（二选一）：
#   1. 天池 29157（指南指定）：https://tianchi.aliyun.com/dataset/29157
#   2. 备选 UCI 信用卡违约：https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
#
# 拿到数据后，第一件事是运行：
#   python -m src.data --input data/raw/train.csv
