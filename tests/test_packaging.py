"""The proxy installs on its own: no benchmark dependencies, working commands, clean shutdown."""

import json
import signal
import socket
import subprocess
import sys
import time
import tomllib
from importlib import import_module
from pathlib import Path

import httpx
import pytest

from chaosbench.faults import FaultEngine
from chaosbench.faults.proxy import main as proxy_main

PYPROJECT = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())["project"]
BENCH_ONLY = ["psycopg", "openai", "pydantic", "fastapi"]
BLOCK = "; ".join(f"sys.modules[{name!r}] = None" for name in BENCH_ONLY)


def run_blocked(code):
    return subprocess.run([sys.executable, "-c", f"import sys; {BLOCK}; {code}"], capture_output=True, text=True)


def test_base_dependencies_are_only_what_the_proxy_needs():
    names = {d.split(">")[0].split("[")[0] for d in PYPROJECT["dependencies"]}
    assert names == {"httpx", "starlette", "uvicorn"}


@pytest.mark.parametrize("command", ["chaosbench", "chaosbench-plan", "chaosbench-proxy", "chaosbench-mcp", "chaosbench-report"])
def test_commands_point_at_real_functions(command):
    module, _, function = PYPROJECT["scripts"][command].partition(":")
    assert callable(getattr(import_module(module), function))


@pytest.mark.parametrize("module", ["chaosbench.faults.proxy", "chaosbench.faults.mcp", "chaosbench.faults.report"])
def test_proxy_and_report_import_without_benchmark_dependencies(module):
    result = run_blocked(f"import {module}")
    assert result.returncode == 0, result.stderr


def test_benchmark_command_says_what_to_install_without_its_dependencies():
    result = run_blocked("from chaosbench.cli import main; main()")
    assert result.returncode == 1
    assert "chaosbench[bench]" in result.stderr and "Traceback" not in result.stderr


def test_engine_creates_the_log_folder(tmp_path):
    engine = FaultEngine([], log_path=tmp_path / "new" / "faults.jsonl")
    engine.close()
    assert (tmp_path / "new" / "faults.jsonl").exists()


def test_proxy_reports_a_bad_config_without_a_traceback(tmp_path):
    with pytest.raises(SystemExit, match="could not start"):
        proxy_main(["--config", str(tmp_path / "missing.json")])
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(SystemExit, match="could not start"):
        proxy_main(["--config", str(tmp_path / "bad.json")])


@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGINT])
def test_stopping_the_proxy_still_writes_the_summary(tmp_path, stop):
    log = tmp_path / "faults.jsonl"
    config = tmp_path / "faults.json"
    config.write_text(json.dumps({"upstreams": {"api": "http://127.0.0.1:9"}, "log": str(log)}))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proxy = subprocess.Popen([sys.executable, "-m", "chaosbench.faults.proxy", "--config", str(config), "--port", str(port)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 15
        while True:
            try:
                httpx.get(f"http://127.0.0.1:{port}/x", timeout=5)
                break
            except httpx.TransportError:
                assert time.monotonic() < deadline, "proxy did not start"
                time.sleep(0.1)
        proxy.send_signal(stop)
        assert proxy.wait(timeout=15) == 0
    finally:
        proxy.kill()
    assert json.loads(log.read_text().splitlines()[-1])["type"] == "summary"
