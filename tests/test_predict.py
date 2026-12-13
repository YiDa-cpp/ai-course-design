# -*- coding: utf-8 -*-
"""D8 冒烟测试：风险分级、特征对齐、阈值判定（不依赖真实模型/数据）。

运行（仓库根目录）：
    python -m unittest discover -s tests -v
"""
import unittest

import numpy as np
import pandas as pd

from src import config as C
from src.predict import predict_frame, risk_grade


class FakeModel:
    """最小可用的假模型：按 a 列当概率，要求列顺序与训练一致。"""

    feature_name_ = ["a", "b", "c"]

    def predict_proba(self, X):
        assert list(X.columns) == self.feature_name_, f"列不对齐：{list(X.columns)}"
        p = np.clip(X["a"].fillna(0.5).to_numpy(dtype=float), 0.0, 1.0)
        return np.c_[1 - p, p]


class FakeModelNoNames:
    """没有 feature_name_ 的模型（模拟老版本/自定义模型）。"""

    def predict_proba(self, X):
        p = np.full(len(X), 0.3)
        return np.c_[1 - p, p]


class TestRiskGrade(unittest.TestCase):
    def test_bucket_boundaries(self):
        t = C.RISK_THRESHOLDS
        self.assertEqual(risk_grade(t["A"]), "A")
        self.assertEqual(risk_grade(t["A"] - 1e-6), "B")
        self.assertEqual(risk_grade(t["B"]), "B")
        self.assertEqual(risk_grade(t["B"] - 1e-6), "C")
        self.assertEqual(risk_grade(t["C"]), "C")
        self.assertEqual(risk_grade(t["C"] - 1e-6), "D")
        self.assertEqual(risk_grade(1.0), "A")
        self.assertEqual(risk_grade(0.0), "D")

    def test_monotonic(self):
        t = C.RISK_THRESHOLDS
        probs = (t["C"] - 0.05, t["C"] + 0.05, t["B"] + 0.05, t["A"] + 0.05)
        grades = [risk_grade(p) for p in probs]
        self.assertEqual(grades, ["D", "C", "B", "A"])

    def test_nan_grade_is_d(self):
        self.assertEqual(risk_grade(float("nan")), "D")


class TestPredictFrame(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"a": [0.9, 0.2], "b": [1.0, np.nan], "c": [2.0, 3.0]})

    def test_probability_and_columns(self):
        out = predict_frame(FakeModel(), self.df, threshold=0.5)
        self.assertEqual(list(out["probability"]), [0.9, 0.2])
        for col in ("probability", "risk_grade", "decision"):
            self.assertIn(col, out.columns)
        self.assertEqual(list(out["decision"]), ["拒贷", "通过"])

    def test_missing_features_filled(self):
        df = pd.DataFrame({"a": [0.6]})
        out = predict_frame(FakeModel(), df, threshold=0.5)
        self.assertEqual(out.attrs["missing_features"], ["b", "c"])
        self.assertEqual(out.attrs["n_model_features"], 3)
        self.assertAlmostEqual(float(out.loc[0, "probability"]), 0.6)

    def test_extra_columns_ignored(self):
        df = self.df.assign(noise=[9, 9], user_id=["u1", "u2"], y=[0, 1])
        out = predict_frame(FakeModel(), df, threshold=0.5)
        self.assertAlmostEqual(float(out.loc[0, "probability"]), 0.9)
        self.assertIn("noise", out.columns)  # 原表保留，但不进模型
        self.assertIn("user_id", out.columns)

    def test_threshold_override(self):
        out = predict_frame(FakeModel(), self.df, threshold=0.95)
        self.assertEqual(list(out["decision"]), ["通过", "通过"])

    def test_default_threshold_from_config(self):
        df = pd.DataFrame({"a": [C.DECISION_THRESHOLD - 0.05, C.DECISION_THRESHOLD + 0.05], "b": [0, 0], "c": [0, 0]})
        out = predict_frame(FakeModel(), df)
        self.assertEqual(list(out["decision"]), ["通过", "拒贷"])

    def test_feature_order_alignment(self):
        df = self.df[["c", "a", "b"]]  # 输入列序颠倒
        out = predict_frame(FakeModel(), df, threshold=0.5)
        self.assertAlmostEqual(float(out.loc[0, "probability"]), 0.9)

    def test_model_without_feature_names(self):
        out = predict_frame(FakeModelNoNames(), self.df, threshold=0.5)
        self.assertAlmostEqual(float(out.loc[0, "probability"]), 0.3)
        self.assertEqual(out.attrs["missing_features"], [])

    def test_input_not_mutated(self):
        before = self.df.copy()
        predict_frame(FakeModel(), self.df, threshold=0.5)
        pd.testing.assert_frame_equal(self.df, before)


if __name__ == "__main__":
    unittest.main()
