# -*- coding: utf-8 -*-
"""多随机种子平均的 LightGBM 包装器：降低单次训练的方差，推理时对概率取平均。

与 sklearn 的 BaseEstimator 协议兼容（可 clone / get_params / set_params），
可直接 joblib 保存，predict_frame / Streamlit 应用无需感知内部结构。
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

SEEDS = (42, 202, 777, 1234, 2025)


class SeedAveragedClassifier(BaseEstimator, ClassifierMixin):
    """固定多个种子的同构分类器，预测概率取平均。"""

    def __init__(self, estimator=None, seeds=SEEDS):
        self.estimator = estimator
        self.seeds = seeds

    def fit(self, X, y, **kwargs):
        self.models_ = []
        for s in self.seeds:
            m = clone(self.estimator)
            m.set_params(random_state=int(s))
            m.fit(X, y, **kwargs)
            self.models_.append(m)
        self.classes_ = self.models_[0].classes_
        self.feature_name_ = model_feature_names(self.models_[0]) or list(getattr(X, "columns", []))
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models_], axis=0)

    def decision_function(self, X):
        # 让 roc_auc 等打分器按 1 维得分工作；与概率严格单调等价（logit）
        p = np.clip(self.predict_proba(X)[:, 1], 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def model_feature_names(model):
    """取模型的训练输入列名。"""
    if model is None:
        return None
    if hasattr(model, "feature_name_"):
        return list(model.feature_name_)
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    if hasattr(model, "models_") and model.models_:
        return model_feature_names(model.models_[0])
    if hasattr(model, "named_estimators_"):
        return model_feature_names(next(iter(model.named_estimators_.values()), None))
    return None
