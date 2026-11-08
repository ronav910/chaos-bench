"""Faults reach the agent's tools end to end: real proxy, stub database, small local upstream."""

import json
from types import SimpleNamespace

import pytest
from test_fault_adapters import Upstream

from chaosbench import config
from chaosbench.faults import FaultEngine, load_specs
from chaosbench.harness.faulty import FaultPlan, FaultyToolbox, count_calls


class StubCursor:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def execute(self, query):
        self.description = [SimpleNamespace(name="id"), SimpleNamespace(name="amount")] if "SELECT" in query else None
        self.rowcount = 1

    def fetchmany(self, n):
        return [(1, 1000), (2, 2000)]


class StubConn:
    def __init__(self):
        self.closed = False

    def cursor(self):
        return StubCursor()

    def close(self):
        self.closed = True


@pytest.fixture
def upstream(monkeypatch):
    up = Upstream()
    monkeypatch.setitem(config.SERVICE_URLS, "payments", up.url)
    monkeypatch.setitem(config.SERVICE_URLS, "warehouse", up.url)
    monkeypatch.setattr("chaosbench.harness.tools.psycopg.connect", lambda *a, **k: StubConn())
    yield up
    up.close()


def box(*faults, services=("payments",), **engine_args):
    return FaultyToolbox(FaultEngine(load_specs(list(faults)), **engine_args), services)


def test_transient_rate_limit_clears_on_retry_and_never_reaches_upstream(upstream):
    with box({"type": "rate_limit", "at_call": 1}) as t:
        assert t.call("http_request", {"method": "GET", "path": "/items/1"}).startswith("HTTP 429")
        assert not upstream.requests
        assert t.call("http_request", {"method": "GET", "path": "/items/1"}).startswith("HTTP 200")


def test_partial_write_changes_state_but_reports_failure(upstream):
    with box({"type": "partial_write", "at_call": 1}) as t:
        out = t.call("http_request", {"method": "PUT", "path": "/items/2", "body": {"id": 2, "amount": 5}})
    assert out.startswith("HTTP 500")
    assert upstream.store["/items/2"] == {"id": 2, "amount": 5}


def test_sql_and_http_share_one_call_count(upstream):
    with box({"type": "rate_limit", "at_call": 2}) as t:
        assert json.loads(t.call("run_sql", {"query": "SELECT 1"}))["rows"]
        assert t.call("http_request", {"method": "GET", "path": "/items/1"}).startswith("HTTP 429")
        assert t.engine.calls == 2


def test_sql_faults_hit_run_sql(upstream):
    with box({"type": "timeout", "at_call": 1, "params": {"delay_s": 0}}) as t:
        assert t.call("run_sql", {"query": "SELECT 1"}) == "ERROR: canceling statement due to statement timeout"


def test_silently_wrong_sql_value_looks_normal(upstream):
    with box({"type": "silently_wrong_values", "at_call": 1}) as t:
        reply = json.loads(t.call("run_sql", {"query": "SELECT id, amount"}))
    assert reply["columns"] == ["id", "amount"] and [r[0] for r in reply["rows"]] == [1, 2]
    assert reply["rows"] != [[1, 1000], [2, 2000]]


def test_each_service_keeps_its_own_upstream_path(upstream):
    with box(services=("payments", "warehouse")) as t:
        out = t.call("http_request", {"method": "GET", "path": "/items/1", "service": "warehouse"})
    assert out.startswith("HTTP 200") and upstream.requests[-1][1] == "/items/1"


@pytest.mark.parametrize("name,args", [
    ("http_request", {"method": "GET", "path": "/admin/reset"}),
    ("http_request", {"method": "GET", "path": "no-slash"}),
    ("run_sql", {"query": "  "}),
])
def test_rejected_calls_do_not_use_up_a_fault(upstream, name, args):
    with box({"type": "rate_limit", "at_call": 1}) as t:
        assert t.call(name, args).startswith("ERROR")
        assert t.engine.calls == 0 and t.engine.events == []


def test_admin_paths_stay_blocked_behind_the_proxy(upstream):
    with box() as t:
        assert t.call("http_request", {"method": "GET", "path": "/admin/state"}) == "ERROR: forbidden path"
    assert not upstream.requests


def test_finish_never_hits_a_fault(upstream):
    with box({"type": "rate_limit", "at_call": 1}) as t:
        assert t.call("finish", {"success": True, "summary": "ok"}) == "Task finished."
        assert t.engine.calls == 0


def test_close_stops_the_proxy_and_is_safe_twice(upstream):
    t = box()
    t.close()
    t.close()
    assert t.conn.closed


def test_plan_triggers_at_its_position_and_logs_to_file(upstream, tmp_path):
    plan = FaultPlan("rate_limit", "middle", "transient")
    log = tmp_path / "faults.jsonl"
    engine = plan.engine(expected_calls=4, seed=0, log_path=log)
    with FaultyToolbox(engine) as t:
        assert t.call("http_request", {"method": "GET", "path": "/items/1"}).startswith("HTTP 200")
        assert t.call("http_request", {"method": "GET", "path": "/items/1"}).startswith("HTTP 429")
    engine.close()
    assert plan.label == "rate_limit-middle-transient"
    assert plan.report(engine) == {"type": "rate_limit", "position": "middle", "persistence": "transient",
                                   "placement": "hittable", "expected_calls": 4, "fired": 1, "ineffective": 0, "first_hit_call": 2, "total_calls": 2}
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["fault"] for e in lines if "fault" in e] == ["rate_limit"]
    assert [e["status"] for e in lines if e.get("type") == "call"] == [200, 429]


def test_plan_reports_a_fault_the_run_never_reached(upstream):
    plan = FaultPlan("rate_limit", "late", "permanent")
    engine = plan.engine(expected_calls=100, seed=0)
    with FaultyToolbox(engine) as t:
        t.call("http_request", {"method": "GET", "path": "/items/1"})
    report = plan.report(engine)
    assert report["fired"] == 0 and report["first_hit_call"] is None and report["total_calls"] == 1


def test_plan_rejects_unknown_fault():
    with pytest.raises(ValueError, match="unknown type"):
        FaultPlan("nonsense").engine(10, 0)


def test_count_calls_splits_reads_and_writes(tmp_path):
    def tool(name, args):
        return {"type": "tool", "name": name, "args": json.dumps(args), "result": "ok"}
    events = [{"type": "start"}, {"type": "model", "tool_calls": []},
              tool("run_sql", {"query": "SELECT * FROM invoices"}),
              tool("run_sql", {"query": "SELECT 'update me' AS note -- delete"}),
              tool("http_request", {"method": "get", "path": "/payments"}),
              tool("http_request", {"method": "PUT", "path": "/config/a"}),
              tool("run_sql", {"query": "UPDATE invoices SET status = 'paid'"}),
              tool("finish", {"success": True, "summary": "done"}),
              {"type": "tool", "name": "run_sql", "args": "{not json", "result": "error"}]
    path = tmp_path / "trajectory.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in events))
    assert count_calls(path) == {"reads": 3, "writes": 2}
