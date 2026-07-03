"""梨花识别系统启动入口，不调用 cmd、PowerShell 或外部下载命令。"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import runpy
import socket
import sys
import urllib.request
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
VENV_DIR = ROOT_DIR / ".venv"
VENV_PYTHON = VENV_DIR / "Scripts" / "python.exe"


def _browser_host(server_host: str) -> str:
    return "127.0.0.1" if server_host in {"0.0.0.0", "::"} else server_host


def _is_this_system_running(host: str, port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/", timeout=1) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload.get("system") == "梨花授粉状态智能识别与标注系统"
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def _port_is_free(host: str, port: int) -> bool:
    bind_host = _browser_host(host)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((bind_host, port))
            return True
        except OSError:
            return False


def main() -> int:
    parser = argparse.ArgumentParser(description="启动梨花授粉状态识别系统")
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    args = parser.parse_args()

    # 双击时若使用了系统 Python，则切换到项目现有虚拟环境。
    if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != VENV_DIR.resolve():
        os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]])

    missing = [name for name in ("fastapi", "uvicorn", "ultralytics", "dotenv") if importlib.util.find_spec(name) is None]
    if missing:
        print("缺少项目依赖：" + ", ".join(missing))
        print(r"请先执行：.venv\Scripts\python.exe -m pip install -r backend\requirements.txt -c backend\constraints.txt")
        return 1

    from dotenv import load_dotenv

    load_dotenv(ROOT_DIR / ".env")
    server_host = os.getenv("SERVER_HOST", "127.0.0.1")
    server_port = int(os.getenv("SERVER_PORT", "8000"))
    browser_host = _browser_host(server_host)

    if _is_this_system_running(browser_host, server_port):
        url = f"http://{browser_host}:{server_port}/ui/"
        print(f"系统已经在运行：{url}")
        if not args.no_browser:
            webbrowser.open(url)
        return 0

    if not _port_is_free(server_host, server_port):
        for candidate in range(server_port + 1, server_port + 21):
            if _port_is_free(server_host, candidate):
                print(f"端口 {server_port} 已被其他程序占用，自动改用 {candidate}。")
                server_port = candidate
                os.environ["SERVER_PORT"] = str(candidate)
                break
        else:
            print(f"端口 {server_port}～{server_port + 20} 均不可用，无法启动。")
            return 1

    os.environ["OPEN_BROWSER"] = "false" if args.no_browser else "true"
    os.chdir(BACKEND_DIR)
    sys.path.insert(0, str(BACKEND_DIR))
    runpy.run_path(str(BACKEND_DIR / "main.py"), run_name="__main__")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(0)
