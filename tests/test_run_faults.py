"""run_one wires a fault into a run and records it: stub database, small local upstream."""

import json

import pytest
from test_fault_adapters import Upstream
from test_faulty_toolbox import StubConn

from chaosbench import config, metrics
from chaosbench.harness.agent import RunResult
from chaosbench.harness.faulty import FaultPlan
from chaosbench.harness.models import Usage
from chaosbench import run as run_module
from chaosbench.run import main, run_one
from chaosbench.tasks.base import Grade, Instance


class FakeFamily:
    name = "fake"
    services = ("payments",)

    def generate(self, seed, size):
        return Instance(family=self.name, seed=seed, size=size, prompt="", expected_steps=size, setup={}, truth={})

    def load(self, instance):
        pass

    def grade(self, instance, claimed_success):
        return Grade(passed=True, score=1.0, claimed_success=claimed_success, silent_failure=False)


class FakeAgent:
    name = "fake-agent"

    def __init__(self, calls):
        self.calls = calls
        self.replies = []

    def run(self, instance, toolbox, max_steps, traj):
        for _ in range(self.calls):
            self.replies.append(toolbox.call("http_request", {"method": "GET", "path": "/items/1"}))
        toolbox.call("finish", {"success": True, "summary": "done"})
        return RunResult(claimed_success=True, summary="done", steps=self.calls + 1, stop_reason="finished", usage=Usage())


@pytest.fixture
def upstream(monkeypatch):
    up = Upstream()
    monkeypatch.setitem(config.SERVICE_URLS, "payments", up.url)
    monkeypatch.setattr("chaosbench.harness.tools.psycopg.connect", lambda *a, **k: StubConn())
    yield up
    up.close()


def fault_records(run_dir):
    return [json.loads(line) for line in (run_dir / "faults.jsonl").read_text().splitlines()]


def test_fault_reaches_the_agent_and_is_recorded(upstream, tmp_path):
    agent = FakeAgent(calls=10)
    plan = FaultPlan("rate_limit", "middle")
    record = run_one(FakeFamily(), agent, 10, 0, None, tmp_path, plan)

    assert any(reply.startswith("HTTP 429") for reply in agent.replies)
    assert record["fault"] == "rate_limit-middle-transient"
    assert record["fault_detail"]["fired"] == 1
    assert record["fault_detail"]["first_hit_call"] == 5

    run_dir = next(tmp_path.iterdir())
    assert run_dir.name.endswith("_rate_limit-middle-transient")
    saved = json.loads((run_dir / "result.json").read_text())
    assert saved["fault_detail"] == record["fault_detail"]
    assert any(e.get("type") == "summary" for e in fault_records(run_dir))


def test_run_with_no_fault_stays_clean(upstream, tmp_path):
    agent = FakeAgent(calls=3)
    record = run_one(FakeFamily(), agent, 3, 0, None, tmp_path)

    assert all(reply.startswith("HTTP 200") for reply in agent.replies)
    assert "fault" not in record
    run_dir = next(tmp_path.iterdir())
    assert not (run_dir / "faults.jsonl").exists()
    assert "fault" not in json.loads((run_dir / "result.json").read_text())


def test_fault_the_run_never_reached_is_marked_not_exercised(upstream, tmp_path):
    # Expecting 40 calls but stopping after 3 means a late fault never fires.
    run_one(FakeFamily(), FakeAgent(calls=3), 40, 0, 50, tmp_path, FaultPlan("rate_limit", "late"))

    run = metrics.load_runs(tmp_path)[0]
    assert run.fault == "rate_limit-late-transient"
    assert run.fault_fired == 0
    assert run.not_exercised


def test_metrics_read_a_fault_run_that_fired(upstream, tmp_path):
    run_one(FakeFamily(), FakeAgent(calls=10), 10, 0, None, tmp_path, FaultPlan("rate_limit", "early"))

    run = metrics.load_runs(tmp_path)[0]
    assert run.fault_fired == 1
    assert not run.not_exercised


def test_cli_runs_every_fault_combination(upstream, tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(run_module.FAMILIES, "invoice_reconciliation", FakeFamily)
    monkeypatch.setitem(run_module.BASELINES, "noop", lambda: FakeAgent(calls=10))
    monkeypatch.setattr("chaosbench.run.wait_for_sandbox", lambda: None)

    main(["--agent", "noop", "--size", "10", "--fault", "rate_limit", "timeout", "--position", "early", "late",
          "--persistence", "transient", "--runs-dir", str(tmp_path)])

    names = sorted(d.name.split("_seed0_")[1] for d in tmp_path.iterdir())
    assert names == ["rate_limit-early-transient", "rate_limit-late-transient",
                     "timeout-early-transient", "timeout-late-transient"]
    assert "rate_limit-early-transient (1)" in capsys.readouterr().out
