#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""银行贷款逾期预测 · 项目启动器。

用法（在项目根目录执行）：
    python start.py                    # 交互菜单（推荐）
    python start.py web                # 动态 Web 指挥舱 http://127.0.0.1:8600（推荐）
    python start.py demo               # 打开 index.html + 启动 app.py（单笔 + SHAP）
    python start.py demo --app full    # 打开 index.html + 启动 app/streamlit_app.py（单条 + 批量上传）
    python start.py site               # 只打开静态展示页 index.html
    python start.py app --app full --port 8502
    python start.py full --yes         # 重跑完整训练/评估/文档流程（约 20–30 分钟）
    python start.py check              # 环境与产物自检

Windows 下可直接双击根目录的「启动项目.bat」，效果等同 python start.py。
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "index.html"
DATA_CSV = ROOT / "data" / "raw" / "train.csv"

APPS = {
    "single": ("app.py", "单笔实时预测（11 字段 + 单特征 SHAP）"),
    "full": ("app/streamlit_app.py", "单条表单 + 批量上传（12 字段 + CSV）"),
}

REQUIRED_IMPORTS = [
    "streamlit", "lightgbm", "xgboost", "shap", "joblib",
    "pandas", "numpy", "sklearn", "openpyxl", "matplotlib", "seaborn",
]

CHECK_FILES = [
    ("数据 data/raw/train.csv", "data/raw/train.csv"),
    ("最终模型 models/final_model_full.joblib", "models/final_model_full.joblib"),
    ("动态 Web 服务 webapp.py", "webapp.py"),
    ("动态 Web 页面 webapp.html", "webapp.html"),
    ("静态展示页 index.html", "index.html"),
    ("浏览器模型 reports/tables/web_model.json", "reports/tables/web_model.json"),
    ("最终指标 reports/tables/final_metrics.json", "reports/tables/final_metrics.json"),
    ("课程设计报告 docx", "银行信贷逾期预测_课程设计报告.docx"),
    ("操作手册 docx", "银行信贷逾期预测_操作手册.docx"),
]

FULL_STEPS = [
    ("D1 数据概况", ["-m", "src.data", "--input", "data/raw/train.csv"], "几秒"),
    ("D4 基线模型（Dummy / LR / 树）", ["-m", "src.train"], "几十秒"),
    ("D5 GBM 对比与随机搜索", ["-m", "src.train_gbm", "--search-iter", "20"], "约 8–10 分钟"),
    ("D6 重复 5×3 折 CV 选型", ["-m", "src.compare_models"], "约 9–10 分钟"),
    ("D7 最终评估 + 阈值 + SHAP", ["-m", "src.evaluate_final"], "约 1–3 分钟"),
    ("导出浏览器端模型", ["tools/export_web_model.py"], "几秒"),
    ("生成静态展示页", ["tools/build_site.py"], "几秒"),
    ("生成课程设计报告 docx", ["tools/build_report.py"], "几秒"),
    ("生成操作手册 docx", ["tools/build_manual.py"], "几秒"),
    ("批量预测演示", ["-m", "src.predict", "--input", "data/raw/train.csv", "--output", "reports/pred.csv"], "十几秒"),
    ("单元测试", ["-m", "unittest", "discover", "-s", "tests"], "1 秒"),
]


def project_python() -> Path:
    """优先用项目 .venv 的解释器；没有则用当前解释器。"""
    for rel in (("Scripts", "python.exe"), ("bin", "python")):
        cand = ROOT / ".venv" / Path(*rel)
        if cand.exists():
            return cand
    return Path(sys.executable)


def deps_ok(py: Path) -> tuple[bool, str]:
    code = "import " + ", ".join(REQUIRED_IMPORTS)
    proc = subprocess.run(
        [str(py), "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode == 0, (proc.stderr or "").strip()


def port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


def pick_port(start: int = 8501) -> int:
    for port in range(start, start + 50):
        if port_available(port):
            return port
    raise RuntimeError("8501–8550 端口都被占用，请用 --port 指定其他端口")


def pick_web_port(start: int = 8600, span: int = 20) -> int:
    for port in range(start, start + span):
        if port_available(port):
            return port
    raise RuntimeError(f"{start}–{start + span - 1} 端口都被占用，请用 --port 指定其他端口")


def open_url(url: str) -> None:
    try:
        webbrowser.open(url)
    except Exception:  # noqa: BLE001 - 打不开浏览器时仍可在终端看到地址
        pass


def open_site() -> int:
    if not INDEX.exists():
        print(f"[缺失] 找不到展示页：{INDEX}")
        return 1
    print(f"静态展示页：{INDEX}")
    open_url(INDEX.as_uri())
    return 0


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 60.0) -> bool:
    url = f"http://127.0.0.1:{port}/_stcore/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=1) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.5)
    return False


def stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=8)
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


def start_app(app_key: str = "single", port: int | None = None, open_browser: bool = True) -> int:
    """启动 Streamlit 交互 Demo；Ctrl+C 或关闭窗口即停止。"""
    app_rel, desc = APPS[app_key]
    app_path = ROOT / app_rel
    if not app_path.exists():
        print(f"[缺失] 找不到 Demo：{app_path}")
        return 1

    py = project_python()
    ok, err = deps_ok(py)
    if not ok:
        print("[缺失] 依赖不完整，无法启动 Demo。")
        if err:
            print(err.splitlines()[-1])
        print("修复：先用项目 Python 执行  pip install -r requirements.txt")
        return 1

    if port is None:
        port = pick_port()
    elif not port_available(port):
        print(f"端口 {port} 已被占用，请换一个 --port。")
        return 1

    cmd = [
        str(py), "-m", "streamlit", "run", app_rel,
        "--server.address", "127.0.0.1",
        "--server.port", str(port),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]
    url = f"http://127.0.0.1:{port}"
    print(f"\n启动交互 Demo：{desc}")
    print(f"应用：{app_rel}    地址：{url}")
    print("关闭方式：在本窗口按 Ctrl+C，或直接关闭本窗口。\n")

    proc = subprocess.Popen(cmd, cwd=ROOT)
    try:
        ready = wait_health(port, proc)
        if ready:
            print(f"Demo 已就绪：{url}")
            if open_browser:
                open_url(url)
        elif proc.poll() is not None:
            print(f"\n[失败] Streamlit 启动失败（退出码 {proc.returncode}），请查看上面的报错。")
        else:
            print(f"\n[提示] 60 秒内未等到健康检查，可能仍在启动；可稍后手动访问 {url}")
        proc.wait()
    except KeyboardInterrupt:
        print("\n正在停止 Streamlit ...")
    finally:
        stop_process(proc)
    return 0


def wait_http(url: str, proc: subprocess.Popen, timeout: float = 45.0) -> bool:
    """等待任意 HTTP 健康检查地址返回 200。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=1) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.4)
    return False


def start_web(port: int | None = None, open_browser: bool = True) -> int:
    """启动动态 Web 指挥舱（webapp.py，实时预测 / SHAP / 测试台 / 阈值实验室 / CSV 批量）。"""
    web_py = ROOT / "webapp.py"
    html = ROOT / "webapp.html"
    if not web_py.exists() or not html.exists():
        print(f"[缺失] 找不到动态 Web 文件：{web_py if not web_py.exists() else html}")
        return 1

    py = project_python()
    if port is None:
        port = pick_web_port()
    elif not port_available(port):
        print(f"端口 {port} 已被占用，请换一个 --port（或去掉 --port 自动选 8600 起的空闲端口）。")
        return 1

    cmd = [str(py), "webapp.py", "--no-browser", "--port", str(port)]
    url = f"http://127.0.0.1:{port}"
    print("\n启动动态 Web 指挥舱（后端实时推理）")
    print(f"入口文件：webapp.py    地址：{url}")
    print("页面：实时预测 + SHAP 归因 + 真实样本测试台 + 阈值实验室 + CSV 批量打分。")
    print("关闭方式：在本窗口按 Ctrl+C，或直接关闭本窗口。\n")

    proc = subprocess.Popen(cmd, cwd=ROOT)
    try:
        if wait_http(url + "/api/health", proc):
            print(f"动态服务已就绪：{url}")
            if open_browser:
                open_url(url)
        elif proc.poll() is not None:
            print(f"\n[失败] 动态服务启动失败（退出码 {proc.returncode}），请查看上面的报错。")
        else:
            print(f"\n[提示] 45 秒内未等到健康检查，可能仍在启动；可稍后手动访问 {url}")
        proc.wait()
    except KeyboardInterrupt:
        print("\n正在停止动态服务 ...")
    finally:
        stop_process(proc)
    return 0


def demo(app_key: str = "single", port: int | None = None, open_browser: bool = True) -> int:
    """打开静态展示页，并启动 Streamlit 交互 Demo。"""
    if open_browser:
        open_site()
    else:
        print(f"静态展示页：{INDEX}")
    return start_app(app_key, port, open_browser)


def run_check() -> int:
    print(f"项目目录：{ROOT}")
    py = project_python()
    print(f"Python  ：{py}")
    venv_ok = ".venv" in py.resolve().parts
    print(f"虚拟环境：{'已找到 .venv' if venv_ok else '未找到 .venv，将使用当前 Python'}")

    critical_ok = True
    print("\n[一] 关键文件")
    for label, rel in CHECK_FILES:
        exists = (ROOT / rel).exists()
        print(f"  [{'OK' if exists else '缺失'}] {label}")
        critical_ok = critical_ok and exists

    print("\n[二] Python 依赖")
    deps_available, err = deps_ok(py)
    if deps_available:
        print("  [OK] streamlit / lightgbm / xgboost / shap 等依赖可导入")
    else:
        print("  [缺失] 依赖不完整：")
        if err:
            print("        " + err.splitlines()[-1])
        print("        修复：pip install -r requirements.txt")

    print("\n[三] 单元测试")
    tests = subprocess.run(
        [str(py), "-m", "unittest", "discover", "-s", "tests", "-q"],
        cwd=ROOT,
    )
    tests_ok = tests.returncode == 0
    print(f"  [{'OK' if tests_ok else '失败'}] 单元测试（tests/test_predict.py）")

    passed = critical_ok and deps_available and tests_ok
    print("\n自检结果：" + ("全部通过，可以启动演示。" if passed else "存在缺失项，请按上面的提示处理。"))
    return 0 if passed else 1


def run_full(assume_yes: bool = False) -> int:
    """重跑完整训练 / 评估 / 文档流程。"""
    if not DATA_CSV.exists():
        print(f"[缺失] 找不到数据：{DATA_CSV}")
        print("请先把数据集放到 data/raw/train.csv（来源见 data/README.md）。")
        return 1
    py = project_python()
    ok, err = deps_ok(py)
    if not ok:
        print("[缺失] 依赖不完整，无法重跑流程。")
        if err:
            print(err.splitlines()[-1])
        print("修复：pip install -r requirements.txt")
        return 1

    print("\n将按顺序执行以下步骤（预计共 20–30 分钟，取决于 CPU）：")
    for i, (name, _, cost) in enumerate(FULL_STEPS, 1):
        print(f"  {i:>2}. {name}（{cost}）")
    print("说明：D2/D3 的 notebook（01_eda / 02_features）已执行，不在此脚本中重跑。")
    if not assume_yes:
        try:
            answer = input("\n确认开始？输入 y 后回车继续：").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if answer not in ("y", "yes"):
            print("已取消。")
            return 0

    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    start = time.time()
    for i, (name, args, cost) in enumerate(FULL_STEPS, 1):
        print(f"\n===== [{i}/{len(FULL_STEPS)}] {name}（预计 {cost}） =====", flush=True)
        proc = subprocess.run([str(py)] + args, cwd=ROOT, env=env)
        if proc.returncode != 0:
            print(f"\n[失败] 步骤「{name}」退出码 {proc.returncode}，已停止后续步骤。")
            return proc.returncode
    minutes = (time.time() - start) / 60
    print(f"\n全部完成，用时约 {minutes:.1f} 分钟。展示页、报告与手册已同步刷新。")
    return 0


def main_menu() -> int:
    while True:
        print("\n" + "=" * 60)
        print(" 银行贷款逾期预测 · 项目启动器")
        print("=" * 60)
        print(f" 项目目录：{ROOT}")
        print(" 1. 启动动态 Web 指挥舱（推荐）：实时推理 + SHAP + 测试台 + 阈值实验室 + CSV")
        print(" 2. 启动完整演示：静态展示页 + app.py（Streamlit 单笔 + SHAP）")
        print(" 3. 启动完整演示：静态展示页 + app/streamlit_app.py（单条 + 批量上传）")
        print(" 4. 只打开静态展示页 index.html（离线可看）")
        print(" 5. 重跑完整训练 / 评估 / 文档流程（约 20–30 分钟）")
        print(" 6. 环境与产物自检")
        print(" 0. 退出")
        try:
            choice = input("\n请输入序号：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if choice in ("0", "q", "Q"):
            return 0
        if choice == "1":
            start_web()
        elif choice == "2":
            demo("single")
        elif choice == "3":
            demo("full")
        elif choice == "4":
            open_site()
        elif choice == "5":
            run_full(False)
        elif choice == "6":
            run_check()
        else:
            print("无效输入，请输入 0–6。")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="银行贷款逾期预测 · 项目启动器")
    sub = parser.add_subparsers(dest="cmd")
    for name in ("demo", "app"):
        sp = sub.add_parser(name)
        sp.add_argument(
            "--app", choices=sorted(APPS), default="single",
            help="single=app.py（默认）, full=app/streamlit_app.py",
        )
        sp.add_argument("--port", type=int, default=None,
                        help="Streamlit 端口，默认自动选择 8501 起的空闲端口")
        sp.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    sp_web = sub.add_parser("web")
    sp_web.add_argument("--port", type=int, default=None,
                        help="动态 Web 端口，默认自动选择 8600 起的空闲端口")
    sp_web.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    sub.add_parser("site")
    sp_full = sub.add_parser("full")
    sp_full.add_argument("--yes", "-y", action="store_true", help="跳过确认")
    sub.add_parser("check")
    sub.add_parser("menu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cmd = args.cmd or "menu"
    try:
        if cmd == "menu":
            return main_menu()
        if cmd == "demo":
            return demo(args.app, args.port, not args.no_browser)
        if cmd == "web":
            return start_web(args.port, not args.no_browser)
        if cmd == "app":
            return start_app(args.app, args.port, not args.no_browser)
        if cmd == "site":
            return open_site()
        if cmd == "full":
            return run_full(args.yes)
        if cmd == "check":
            return run_check()
    except KeyboardInterrupt:
        print("\n已取消。")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
