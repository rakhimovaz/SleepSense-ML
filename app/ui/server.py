"""Start/stop the local FastAPI inference service from the Streamlit UI."""
from __future__ import annotations

import subprocess
import sys
import time

import requests
import streamlit as st

from sleepsense import config


class ApiServer:
    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None

    def healthy(self) -> bool:
        try:
            return requests.get(config.API_BASE_URL + "/health", timeout=0.5).status_code == 200
        except requests.RequestException:
            return False

    def start(self, wait_s: float = 15.0) -> bool:
        if self.healthy():
            return True
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        log = open(config.LOG_DIR / "api_server.log", "ab")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "sleepsense.api:app", "--app-dir", str(config.ROOT_DIR / "src"),
             "--host", config.API_HOST, "--port", str(config.API_PORT), "--log-level", "warning"],
            stdout=log, stderr=subprocess.STDOUT, cwd=config.ROOT_DIR)
        deadline = time.time() + wait_s
        while time.time() < deadline:
            if self.healthy():
                return True
            if self.proc.poll() is not None:
                return False
            time.sleep(0.3)
        return False

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    @property
    def managed(self) -> bool:
        return self.proc is not None and self.proc.poll() is None


@st.cache_resource
def get_server() -> ApiServer:
    return ApiServer()
