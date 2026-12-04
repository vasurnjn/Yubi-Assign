"""Unified CLI entrypoint for launching the YubiGuard API and Streamlit dashboard."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests


def _wait_for_api(api_url: str, timeout_sec: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            resp = requests.get(f"{api_url}/health", timeout=1.5)
            if resp.status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(0.3)
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="yubi_guard",
        description="Launch YubiGuard FastAPI service and Streamlit dashboard.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--api-port", type=int, default=8000, help="FastAPI port (default: 8000)")
    parser.add_argument("--dashboard-port", type=int, default=8501, help="Streamlit port (default: 8501)")
    parser.add_argument("--db-path", default=None, help="Optional SQLite database path")
    parser.add_argument("--api-only", action="store_true", help="Run only FastAPI backend")
    parser.add_argument("--dashboard-only", action="store_true", help="Run only Streamlit dashboard")
    parser.add_argument("--load-demo", action="store_true", help="Preload synthetic demo dataset on startup")
    args = parser.parse_args(argv)

    src_dir = str(Path(__file__).resolve().parents[1])
    dashboard_file = str(Path(__file__).resolve().parent / "dashboard.py")

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
    if args.db_path:
        env["YUBIGUARD_DB_PATH"] = args.db_path

    internal_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    api_url = f"http://{internal_host}:{args.api_port}"
    env["YUBIGUARD_API_URL"] = api_url

    procs: list[subprocess.Popen[bytes]] = []

    def shutdown_children() -> None:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    try:
        if not args.dashboard_only:
            api_cmd = [
                sys.executable,
                "-m",
                "uvicorn",
                "yubi_guard.api:app",
                "--host",
                args.host,
                "--port",
                str(args.api_port),
            ]
            api_proc = subprocess.Popen(api_cmd, env=env)
            procs.append(api_proc)

            if not _wait_for_api(api_url, timeout_sec=15.0):
                print(f"[YubiGuard] Error: API did not become healthy at {api_url}/health", file=sys.stderr)
                shutdown_children()
                return 1

            print(f"[YubiGuard] FastAPI Online -> http://{args.host}:{args.api_port}")
            print(f"[YubiGuard] Swagger UI     -> http://{args.host}:{args.api_port}/docs")

            if args.load_demo:
                r = requests.post(f"{api_url}/demo/load", timeout=15)
                print(f"[YubiGuard] Demo dataset preload -> {r.json()}")

        if not args.api_only:
            dash_cmd = [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                dashboard_file,
                "--server.address",
                args.host,
                "--server.port",
                str(args.dashboard_port),
                "--server.headless",
                "true",
                "--browser.gatherUsageStats",
                "false",
            ]
            dash_proc = subprocess.Popen(dash_cmd, env=env)
            procs.append(dash_proc)
            print(f"[YubiGuard] Dashboard      -> http://{args.host}:{args.dashboard_port}")

        print("[YubiGuard] Press Ctrl+C to stop.")
        while True:
            for proc in procs:
                ret = proc.poll()
                if ret is not None:
                    print(f"[YubiGuard] Child process exited with code {ret}. Stopping.")
                    shutdown_children()
                    return ret
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n[YubiGuard] Shutting down cleanly...")
        shutdown_children()
        return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    raise SystemExit(main())
