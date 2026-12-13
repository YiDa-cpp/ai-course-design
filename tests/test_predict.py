# -*- coding: utf-8 -*-
"""冒烟测试：风险分级与阈值逻辑（不依赖真实数据）。

运行（仓库根目录）：
    python -m unittest discover -s tests -v
"""
import unittest

from src import config as C
from src.predict import risk_grade


class TestRiskGrade(unittest.TestCase):
    def test_bucket_boundaries(self):
        t = C.RISK_THRESHOLDS
        self.assertEqual(risk_grade(t["A"]), "A")
        self.assertEqual(risk_grade(t["A"] - 1e-6), "B")
        self.assertEqual(risk_grade(t["B"]), "B")
        self.assertEqual(risk_grade(t["C"]), "C")
        self.assertEqual(risk_grade(0.0), "D")
        self.assertEqual(risk_grade(1.0), "A")

    def test_monotonic(self):
        t = C.RISK_THRESHOLDS
        probs = (t["C"] - 0.05, t["C"] + 0.05, t["B"] + 0.05, t["A"] + 0.05)
        grades = [risk_grade(p) for p in probs]
        self.assertEqual(grades, ["D", "C", "B", "A"])


if __name__ == "__main__":
    unittest.main()
