#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""动态 Web 服务：信贷风控指挥舱（只依赖标准库 + 项目已装依赖）。

启动（仓库根目录）：
    python webapp.py                 # http://127.0.0.1:8600
    python webapp.py --port 8610     # 指定端口
    python start.py web              # 通过项目启动器启动

与静态 index.html 的区别：所有预测、SHAP 归因、阈值重算、批量打分都由 Python
后端实时计算并经 HTTP 返回；前端只负责交互与展示。

接口：
    GET  /api/health              健康检查
    GET  /api/meta                模型指标、字段、预设、测试样本元数据
    POST /api/predict             {base, values, threshold} → 概率/等级/建议/SHAP
    GET  /api/threshold?t=0.13    在测试集上实时重算阈值指标
    POST /api/test/draw           抽一条真实测试样本（隐藏标签）
    POST /api/test/reveal         翻开某条样本的真实标签
    POST /api/test/run            服务端批量测完 30 条真实样本
    POST /api/upload              上传 CSV 文本 → 批量打分（可下载结果）
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src.feature_engineering import FEATURE_DESCRIPTIONS, add_domain_features  # noqa: E402
from src.predict import load_model, model_features, predict_frame  # noqa: E402

TABLES = ROOT / "reports" / "tables"
WEBAPP_HTML = ROOT / "webapp.html"
INDEX_HTML = ROOT / "index.html"

SIM_FIELDS = [
    ("x_002", "年龄（岁）", 18, 70, 1),
    ("x_003", "名下是否有房（0 无 / 1 有）", 0, 1, 1),
    ("x_122", "近 6 月金融类交易月份数", 0, 6, 1),
    ("x_127", "金融类消费金额均值/标准差", 0, 60, 0.5),
    ("x_125", "近 6 月金融类消费金额（元）", 0, 200000, 1000),
    ("x_139", "近 90 天放款总笔数", 0, 30, 1),
    ("x_142", "近 180 天放款机构数", 0, 20, 1),
    ("x_146", "近 180 天最小单笔放款金额（元）", 0, 300000, 1000),
    ("x_152", "近 30 天余额不足失败还款机构数", 0, 10, 1),
    ("x_188", "近 30 天申请贷款机构数", 0, 20, 1),
    ("x_035", "全国股份制商业银行卡片数", 0, 20, 1),
]
SIM_LABELS = {k: label for k, label, *_ in SIM_FIELDS}

PRESET_DEFS = [
    ("优质客户", "D 档 · 通过", 0.0223,
     {"x_002": 27, "x_003": 0, "x_122": 0, "x_127": 2.5, "x_125": 1000, "x_139": 0,
      "x_142": 0, "x_146": 0, "x_152": 0, "x_188": 0, "x_035": 3}),
    ("边缘客户", "C 档 · 拒贷", 0.3193,
     {"x_002": 27, "x_003": 1, "x_122": 5, "x_127": 7.0, "x_125": 9000, "x_139": 0,
      "x_142": 1, "x_146": 3000, "x_152": 1, "x_188": 0, "x_035": 2}),
    ("高风险客户", "B 档 · 拒贷", 0.4522,
     {"x_002": 29, "x_003": 0, "x_122": 6, "x_127": 12.5, "x_125": 48000, "x_139": 11,
      "x_142": 9, "x_146": 0, "x_152": 0, "x_188": 8, "x_035": 5}),
    ("极高风险客户", "A 档 · 拒贷", 0.6927,
     {"x_002": 27, "x_003": 0, "x_122": 6, "x_127": 7.5, "x_125": 23000, "x_139": 9,
      "x_142": 3, "x_146": 1000, "x_152": 2, "x_188": 1, "x_035": 4}),
]


def _num(v, digits=4):
    """把 numpy / NaN 转成可 JSON 序列化的值。"""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    if np.isnan(f) or np.isinf(f):
        return None
    return round(f, digits)


def _pp(p, digits=4):
    return _num(p, digits)


def _clean_raw(raw):
    """把产物 JSON 里的 null 还原成 NaN，避免 XGBoost 收到 object 列。"""
    out = {}
    for k, v in raw.items():
        if v is None or v == "":
            out[k] = np.nan
            continue
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            out[k] = np.nan
    return out


def threshold_metrics(y, probs, threshold):
    """在给定阈值下计算业务指标（与 src.evaluate_final 的口径一致）。

    拒贷：prob >= threshold；通过：prob < threshold。
    通过率 = (TN + FN) / N；通过样本逾期率 = FN / (TN + FN)；
    成本 = COST_FN * FN + COST_FP * FP。
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(probs, dtype=float)
    t = float(threshold)
    pred = (p >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    n = int(len(y))
    approved = tn + fn
    rejected = tp + fp
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    cost = float(C.COST_FN * fn + C.COST_FP * fp)
    return {
        "t": round(t, 4),
        "n": n,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "approve_rate": round(approved / n, 6) if n else 0.0,
        "reject_rate": round(rejected / n, 6) if n else 0.0,
        "bad_rate": round(fn / approved, 6) if approved else 0.0,
        "recall": round(recall, 6),
        "precision": round(precision, 6),
        "f1": round(f1, 6),
        "cost": round(cost, 2),
    }


def _merge_values(raw, values, allowed):
    """把前端传入的字段值安全地合并进基础画像，忽略未知字段与空值。"""
    out = dict(raw)
    if not isinstance(values, dict):
        return out
    for k, v in values.items():
        if k not in allowed or v is None or v == "":
            continue
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            continue
    return out


class Service:
    """加载模型与报告产物；所有 API 共用同一实例。"""

    def __init__(self):
        self.started = time.time()
        self.predict_lock = threading.Lock()
        self.explain_lock = threading.Lock()
        self.explainer = None
        self.model = load_model()
        self.model_name = self.model.__class__.__name__
        self.features = [str(f) for f in model_features(self.model)]
        self._load_products()
        self._build_fields()
        self._warmup()

    def _warmup(self):
        """预热 SHAP 解释器与模型，避免首次交互卡顿。"""
        try:
            raw = _clean_raw(dict(self.raw_medians))
            df = pd.DataFrame([raw])
            X = add_domain_features(df).reindex(columns=self.features)
            with self.predict_lock:
                predict_frame(self.model, df, threshold=self.balanced)
            self._shap_top(df, X, k=8)
        except Exception:  # noqa: BLE001 - 预热失败不影响服务
            pass

    # ---------- 产物加载 ----------
    def _load_products(self):
        self.metrics = json.loads((TABLES / "final_metrics.json").read_text(encoding="utf-8"))
        self.mc = json.loads((TABLES / "model_comparison.json").read_text(encoding="utf-8"))
        self.web_model = json.loads((TABLES / "web_model.json").read_text(encoding="utf-8"))
        self.raw_medians = dict(self.web_model["raw_medians"])
        self.cases_payload = json.loads((TABLES / "web_test_cases.json").read_text(encoding="utf-8"))
        self.cases = self.cases_payload["cases"]
        self.case_by_id = {int(c["id"]): c for c in self.cases}
        self.risk = self.metrics["risk_thresholds"]
        self.balanced = float(self.metrics["balanced_threshold"])
        self.test = self.metrics["test_metrics"]
        self.valid = self.metrics["valid_metrics"]
        # 测试台参考概率：用线上模型（final_model_full）对 30 条样本重算，
        # 与 web_test_cases.json 里由 final_model 生成的 py_prob 区分开。
        self.case_prob = {}
        try:
            df_cases = pd.DataFrame([_clean_raw(c["raw"]) for c in self.cases])
            probs = predict_frame(self.model, df_cases, threshold=self.balanced)["probability"]
            self.case_prob = {int(c["id"]): float(p) for c, p in zip(self.cases, probs)}
        except Exception:  # noqa: BLE001
            self.case_prob = {}

        tp = pd.read_csv(TABLES / "test_predictions.csv", encoding="utf-8-sig")
        self.test_y = [int(v) for v in tp["y"].tolist()]
        self.test_p = [round(float(v), 6) for v in tp["prob"].tolist()]

        self.scan = []
        with open(TABLES / "threshold_analysis.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                self.scan.append({
                    "t": round(float(r["阈值"]), 2),
                    "approve": round(float(r["通过率"]), 4),
                    "bad": round(float(r["通过样本逾期率"]), 4),
                    "recall": round(float(r["召回率"]), 4),
                    "precision": round(float(r["精确率"]), 4),
                    "cost": round(float(r["成本"]), 1),
                })

        # 特征中文名：shap_top_features.csv 的“特征”列是「特征名 中文含义」
        self.labels = dict(SIM_LABELS)
        self.labels.update(FEATURE_DESCRIPTIONS)
        try:
            stf = pd.read_csv(TABLES / "shap_top_features.csv", encoding="utf-8-sig")
            for _, r in stf.iterrows():
                name = str(r["特征名"])
                text = str(r["特征"])
                meaning = text[len(name):].strip() if text.startswith(name) else text
                if meaning:
                    self.labels[name] = meaning
        except Exception:  # noqa: BLE001 - 标签只是锦上添花
            pass

    def _build_fields(self):
        self.fields = []
        for key, label, lo, hi, step in SIM_FIELDS:
            if key not in self.raw_medians:
                continue
            default = self.raw_medians[key]
            default = 0.0 if default is None else float(default)
            if step >= 1:
                default = float(round(default))
            self.fields.append({
                "key": key, "label": label, "min": lo, "max": hi, "step": step, "median": default,
            })

        self.presets = []
        for name, tag, target, vals in PRESET_DEFS:
            case = min(self.cases, key=lambda c: abs(float(c["py_prob"]) - target)) if self.cases else None
            if case is None:
                continue
            merged = dict(case["raw"])
            merged.update(vals)
            self.presets.append({"name": name, "tag": tag, "values": vals, "raw": merged})
        self.allowed_keys = set(self.raw_medians)

    # ---------- 业务方法 ----------
    def base_raw(self, base):
        base = base or "median"
        if base == "median":
            return dict(self.raw_medians)
        if base.startswith("preset:"):
            name = base[len("preset:"):]
            for pr in self.presets:
                if pr["name"] == name:
                    return dict(pr["raw"])
            raise ValueError(f"未知画像：{name}")
        if base.startswith("case:"):
            try:
                cid = int(base[len("case:"):])
            except ValueError as exc:
                raise ValueError("样本编号非法") from exc
            case = self.case_by_id.get(cid)
            if case is None:
                raise ValueError(f"未知测试样本：{cid}")
            return dict(case["raw"])
        raise ValueError(f"未知的 base：{base}")

    def _shap_top(self, raw_frame, X, k=8):
        import shap

        with self.explain_lock:
            if self.explainer is None:
                self.explainer = shap.TreeExplainer(self.model)
            explainer = self.explainer
            sv = explainer.shap_values(X)
            base_value = explainer.expected_value
        arr = np.asarray(sv, dtype=float)
        if arr.ndim == 3:
            arr = arr[0, :, -1]
        elif arr.ndim == 2:
            arr = arr[0]
        elif arr.ndim != 1:
            arr = arr.reshape(-1)
        if isinstance(base_value, (list, tuple, np.ndarray)):
            b = np.asarray(base_value, dtype=float).reshape(-1)
            base_logit = float(b[-1])
        else:
            base_logit = float(base_value)
        order = np.argsort(-np.abs(arr))[:k]
        top = []
        for j in order:
            j = int(j)
            feat = self.features[j]
            val = X.iloc[0, j]
            top.append({
                "feature": feat,
                "label": self.labels.get(feat, ""),
                "value": _num(val, 4),
                "shap": _num(arr[j], 4),
            })
        return top, round(base_logit, 4)

    def predict(self, base="median", values=None, threshold=None):
        t0 = time.perf_counter()
        thr = self.balanced if threshold is None else float(threshold)
        thr = min(max(thr, 0.001), 0.999)
        raw = _clean_raw(self.base_raw(base))
        raw = _merge_values(raw, values, self.allowed_keys)
        df = pd.DataFrame([raw])
        with self.predict_lock:
            out = predict_frame(self.model, df, threshold=thr)
            p = float(out["probability"].iloc[0])
            grade = str(out["risk_grade"].iloc[0])
            decision = str(out["decision"].iloc[0])
            X = add_domain_features(df).reindex(columns=self.features)
            try:
                top, base_logit = self._shap_top(df, X, k=8)
                shap_error = None
            except Exception as exc:  # noqa: BLE001 - SHAP 失败不影响主预测
                top, base_logit, shap_error = [], None, f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - t0) * 1000
        return {
            "prob": round(p, 6),
            "grade": grade,
            "decision": decision,
            "threshold": round(thr, 4),
            "logit": round(float(np.log(p / (1 - p))), 4) if 0 < p < 1 else None,
            "base_value": base_logit,
            "top": top,
            "shap_error": shap_error,
            "values": {
                f["key"]: (_num(raw.get(f["key"]), 4)
                           if _num(raw.get(f["key"]), 4) is not None else f["median"])
                for f in self.fields
            },
            "model": self.model_name,
            "latency_ms": round(latency_ms, 2),
        }

    def threshold_at(self, t):
        t = min(max(float(t), 0.0), 1.0)
        test = threshold_metrics(self.test_y, self.test_p, t)
        ref = min(self.scan, key=lambda r: abs(r["t"] - t)) if self.scan else None
        return {"t": round(t, 4), "test": test, "valid_ref": ref}

    def draw_case(self, exclude=None):
        ids = [int(c["id"]) for c in self.cases]
        if exclude is not None:
            rest = [i for i in ids if i != int(exclude)]
            if rest:
                ids = rest
        cid = random.choice(ids)
        case = self.case_by_id[cid]
        return {
            "id": cid,
            "fields": {f["key"]: _num(case["raw"].get(f["key"]), 4) for f in self.fields},
            "n": len(self.cases),
        }

    def reveal_case(self, cid):
        case = self.case_by_id.get(int(cid))
        if case is None:
            raise ValueError(f"未知测试样本：{cid}")
        y = int(case["y"])
        return {
            "id": int(cid), "y": y,
            "truth": "逾期客户（坏）" if y else "正常客户（好）",
            "py_prob": round(float(self.case_prob.get(int(cid), case["py_prob"])), 6),
        }

    def run_cases(self, threshold=None):
        t0 = time.perf_counter()
        thr = self.balanced if threshold is None else float(threshold)
        rows, summary = [], {"n": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "acc": 0.0}
        max_diff = 0.0
        for c in self.cases:
            df = pd.DataFrame([_clean_raw(c["raw"])])
            with self.predict_lock:
                out = predict_frame(self.model, df, threshold=thr)
            p = float(out["probability"].iloc[0])
            pred = 1 if p >= thr else 0
            y = int(c["y"])
            ok = pred == y
            if pred == 1 and y == 1:
                summary["tp"] += 1
            elif pred == 1 and y == 0:
                summary["fp"] += 1
            elif pred == 0 and y == 1:
                summary["fn"] += 1
            else:
                summary["tn"] += 1
            summary["n"] += 1
            ref = float(self.case_prob.get(int(c["id"]), c["py_prob"]))
            max_diff = max(max_diff, abs(p - ref))
            rows.append({
                "id": int(c["id"]), "y": y, "prob": round(p, 6), "pred": pred,
                "grade": str(out["risk_grade"].iloc[0]), "ok": bool(ok),
            })
        summary["acc"] = round((summary["tp"] + summary["tn"]) / summary["n"], 6) if summary["n"] else 0.0
        return {
            "summary": summary,
            "cases": rows,
            "threshold": round(thr, 4),
            "max_diff_vs_python": round(max_diff, 9),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def upload_csv(self, csv_text, threshold=None):
        if not isinstance(csv_text, str) or not csv_text.strip():
            raise ValueError("CSV 内容为空")
        if len(csv_text.encode("utf-8")) > 6 * 1024 * 1024:
            raise ValueError("CSV 文件过大（限制 6 MB）")
        thr = self.balanced if threshold is None else float(threshold)
        df = pd.read_csv(io.StringIO(csv_text))
        with self.predict_lock:
            out = predict_frame(self.model, df, threshold=thr)
        n = int(len(out))
        probs = out["probability"].to_numpy(dtype=float)
        grades = out["risk_grade"].value_counts().to_dict()
        summary = {
            "n": n,
            "reject_rate": round(float((out["decision"] == "拒贷").mean()), 6) if n else 0.0,
            "mean_prob": round(float(probs.mean()), 6) if n else 0.0,
            "grades": {g: int(grades.get(g, 0)) for g in ("A", "B", "C", "D")},
            "missing_features": len(out.attrs.get("missing_features") or []),
            "n_model_features": int(out.attrs.get("n_model_features") or 0),
            "threshold": round(thr, 4),
        }
        if C.TARGET_COL in df.columns and n:
            y = df[C.TARGET_COL].to_numpy()
            summary.update(threshold_metrics(y, probs, thr))
            try:
                from sklearn.metrics import roc_auc_score
                if len(set(y.tolist())) > 1:
                    summary["auc"] = round(float(roc_auc_score(y, probs)), 6)
            except Exception:  # noqa: BLE001
                pass
        preview_cols = []
        for c in (C.ID_COL, C.TARGET_COL):
            if c in out.columns:
                preview_cols.append(c)
        preview_cols += ["probability", "risk_grade", "decision"]
        prev = out[preview_cols].head(200).copy()
        if "probability" in prev.columns:
            prev["probability"] = prev["probability"].round(6)
        preview = prev.to_dict("records")
        csv_out = out.to_csv(index=False)
        return {"summary": summary, "preview": preview, "csv": csv_out}

    def meta(self):
        return {
            "service": {
                "name": "信贷风控指挥舱", "model": self.model_name,
                "model_file": "models/final_model_full.joblib",
                "n_features": len(self.features),
                "n_raw_features": int(self.mc.get("n_raw_features", 137)),
                "n_domain_features": int(self.mc.get("n_domain_features", 73)),
                "uptime_s": round(time.time() - self.started, 1),
            },
            "test": {k: round(float(self.test[k]), 6) for k in
                     ("auc", "ks", "pr_auc", "f1", "precision", "recall", "threshold",
                      "tp", "fp", "fn", "tn")},
            "valid": {k: round(float(self.valid[k]), 6) for k in
                      ("auc", "ks", "pr_auc", "f1", "precision", "recall", "threshold",
                       "tp", "fp", "fn", "tn")},
            "best_model": self.mc.get("best_model", ""),
            "best_cv_mean": round(float(self.mc.get("cv_mean", 0.0)), 6),
            "best_cv_std": round(float(self.mc.get("cv_std", 0.0)), 6),
            "balanced_threshold": self.balanced,
            "risk_thresholds": {k: round(float(v), 6) for k, v in self.risk.items()},
            "thresholds": {
                k: {kk: round(float(vv), 6) for kk, vv in v.items()}
                for k, v in self.metrics["thresholds"].items()
            },
            "highlights": self.mc.get("highlights", []),
            "sim": {"fields": self.fields},
            "presets": [{"name": p["name"], "tag": p["tag"], "values": p["values"]} for p in self.presets],
            "cases": {"n": len(self.cases), "pos": sum(int(c["y"]) for c in self.cases)},
            "scan": self.scan,
            "test_points": {"y": self.test_y, "p": self.test_p},
            "labels": self.labels,
            "test_approval_rate": round(float(self.metrics.get("test_approval_rate", 0.0)), 6),
            "test_approved_default_rate": round(float(self.metrics.get("test_approved_default_rate", 0.0)), 6),
            "cost_all_approve": round(float(C.COST_FN * (self.valid["tp"] + self.valid["fn"])), 2),
        }


class Handler(BaseHTTPRequestHandler):
    server_version = "RiskConsole/1.0"
    service: Service = None  # type: ignore[assignment]
    quiet = False

    # ---------- 基础工具 ----------
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            data = json.dumps(body, ensure_ascii=False, default=_num).encode("utf-8")
        elif isinstance(body, str):
            data = body.encode("utf-8")
        else:
            data = body
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json_body(self):
        n = int(self.headers.get("Content-Length", "0") or "0")
        if n <= 0:
            return {}
        if n > 8 * 1024 * 1024:
            raise ValueError("请求体过大")
        raw = self.rfile.read(n)
        return json.loads(raw.decode("utf-8"))

    def log_message(self, fmt, *args):  # noqa: A003
        if self.quiet:
            return
        sys.stderr.write("[%s] %s %s\n" % (time.strftime("%H:%M:%S"), self.address_string(), fmt % args))

    # ---------- 路由 ----------
    def do_OPTIONS(self):  # noqa: N802
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):  # noqa: N802
        u = urllib.parse.urlparse(self.path)
        path, q = u.path, urllib.parse.parse_qs(u.query)
        try:
            if path in ("/", "/index.htm", "/app"):
                self._serve_file(WEBAPP_HTML, "text/html; charset=utf-8")
            elif path == "/index.html":
                self._serve_file(INDEX_HTML, "text/html; charset=utf-8")
            elif path == "/api/health":
                self._send(200, {"ok": True, "service": "risk-console",
                                 "uptime_s": round(time.time() - self.service.started, 1)})
            elif path == "/api/meta":
                self._send(200, self.service.meta())
            elif path == "/api/threshold":
                t = float(q.get("t", [self.service.balanced])[0])
                self._send(200, self.service.threshold_at(t))
            else:
                self._send(404, {"error": "not found", "path": path})
        except Exception as exc:  # noqa: BLE001
            self._error(exc)

    def do_POST(self):  # noqa: N802
        u = urllib.parse.urlparse(self.path)
        path = u.path
        try:
            body = self._json_body()
            if path == "/api/predict":
                res = self.service.predict(
                    base=body.get("base", "median"),
                    values=body.get("values"),
                    threshold=body.get("threshold"),
                )
                self._send(200, res)
            elif path == "/api/test/draw":
                self._send(200, self.service.draw_case(exclude=body.get("exclude")))
            elif path == "/api/test/reveal":
                self._send(200, self.service.reveal_case(body.get("id")))
            elif path == "/api/test/run":
                self._send(200, self.service.run_cases(threshold=body.get("threshold")))
            elif path == "/api/upload":
                self._send(200, self.service.upload_csv(body.get("csv", ""), threshold=body.get("threshold")))
            else:
                self._send(404, {"error": "not found", "path": path})
        except ValueError as exc:
            self._send(400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            self._error(exc)

    def _serve_file(self, path: Path, ctype: str):
        if not path.exists():
            self._send(500, f"缺少文件：{path.name}")
            return
        self._send(200, path.read_text(encoding="utf-8"), ctype)

    def _error(self, exc):
        traceback.print_exc()
        self._send(500, {"error": f"{type(exc).__name__}: {exc}"})


def make_server(host="127.0.0.1", port=8600, quiet=False):
    """创建服务实例（测试也可直接调用）。"""
    if Handler.service is None:
        Handler.service = Service()
    Handler.quiet = quiet
    return ThreadingHTTPServer((host, int(port)), Handler)


def main(argv=None):
    ap = argparse.ArgumentParser(description="信贷风控指挥舱 · 动态 Web 服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8600)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    srv = make_server(args.host, args.port, quiet=args.quiet)
    url = f"http://{args.host}:{args.port}"
    print(f"动态 Web 服务已启动：{url}")
    print(f"加载模型耗时 {time.time() - t0:.2f} 秒；按 Ctrl+C 停止。")
    print(f"接口：{url}/api/meta  ·  {url}/api/predict  ·  {url}/api/threshold?t=0.13  ·  {url}/api/test/run")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止服务 ...")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
