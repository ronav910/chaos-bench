"""The proxy demo in examples/ runs end to end and catches its silent failure."""

import os
import shutil
import socket
import stat
import subprocess
import sys
from pathlib import Path

import pytest

DEMO = Path(__file__).parent.parent / "examples" / "proxy-demo"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_demo_reports_the_silent_failure(tmp_path):
    demo = tmp_path / "demo"
    shutil.copytree(DEMO, demo, ignore=shutil.ignore_patterns("faults.jsonl", "proxy.out"))
    # The commands a pip install provides, so this works in a venv installed before they existed.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for command, module in [("chaosbench-proxy", "proxy"), ("chaosbench-report", "report")]:
        shim = bin_dir / command
        shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" -m chaosbench.faults.{module} "$@"\n')
        shim.chmod(shim.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "PYTHON": sys.executable,
           "API_PORT": str(free_port()), "PROXY_PORT": str(free_port()),
           "PYTHONPATH": str(Path(__file__).parent.parent)}
    result = subprocess.run(["bash", str(demo / "demo.sh")], capture_output=True, text=True, env=env, timeout=60)
    out = result.stdout
    assert result.returncode == 1, result.stdout + result.stderr
    assert "agent claims: success" in out
    assert "Retried the call and it worked" in out
    assert "amount_cents: 4000 -> 4400" in out
    assert "SILENT FAILURE" in out
    assert "Terminated" not in result.stderr
