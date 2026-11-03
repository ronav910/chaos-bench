"""The HTTP proxy against a small local upstream, and the SQL adapter against a stub."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from chaosbench.faults import FaultEngine, load_specs
from chaosbench.faults.proxy import ProxyServer, load_config
from chaosbench.faults.sql_adapter import classify, run_with_faults


class Upstream:
    """Stores values by path; GET reads, PUT writes, /missing is a 404, /text is not JSON."""

    def __init__(self):
        self.store = {"/items/1": {"id": 1, "amount": 1000, "name": "a"},
                      "/list": {"entries": [{"n": 100}, {"n": 200}]}, "/empty": {"entries": []}}
        self.requests = []
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, body, content_type="application/json"):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("X-Upstream", "yes")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                upstream.requests.append(("GET", self.path, dict(self.headers), None))
                if self.path == "/text":
                    return self.reply(200, b"plain text", "text/plain")
                key = self.path.split("?")[0]
                if key not in upstream.store:
                    return self.reply(404, b'{"detail":"not found"}')
                return self.reply(200, json.dumps(upstream.store[key]).encode())

            def do_PUT(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                upstream.requests.append(("PUT", self.path, dict(self.headers), body))
                if self.path == "/conflict":
                    return self.reply(409, b'{"detail":"version conflict"}')
                upstream.store[self.path] = json.loads(body)
                return self.reply(200, body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def upstream():
    u = Upstream()
    yield u
    u.close()


def proxied(upstream, *faults, **engine_args):
    engine = FaultEngine(load_specs(list(faults)), **engine_args)
    return engine, ProxyServer({"api": upstream.url}, engine)


def test_no_faults_is_a_transparent_proxy(upstream):
    engine, server = proxied(upstream)
    with server:
        base = server.url_for("api")
        r = httpx.get(f"{base}/items/1?x=1&y=2", headers={"X-Custom": "kept"})
        assert r.status_code == 200 and r.json()["amount"] == 1000 and r.headers["x-upstream"] == "yes"
        assert upstream.requests[-1][1] == "/items/1?x=1&y=2" and upstream.requests[-1][2]["x-custom"] == "kept"
        assert httpx.get(f"{base}/missing").status_code == 404
        assert httpx.get(f"{base}/text").text == "plain text"
        assert httpx.put(f"{base}/items/2", json={"a": 1}).json() == {"a": 1}
        assert upstream.store["/items/2"] == {"a": 1}
    assert engine.events == []


def test_rate_limit_replies_without_reaching_upstream_then_clears(upstream):
    engine, server = proxied(upstream, {"id": "f", "type": "rate_limit", "at_call": 1, "params": {"retry_after_s": 3}})
    with server:
        r = httpx.get(f"{server.url_for('api')}/items/1")
        assert r.status_code == 429 and r.headers["retry-after"] == "3"
        assert upstream.requests == []
        assert httpx.get(f"{server.url_for('api')}/items/1").status_code == 200
    assert engine.summary()["f"]["fired"] == 1


def test_timeout_waits_and_returns_504(upstream):
    engine, server = proxied(upstream, {"type": "timeout", "at_call": 1, "params": {"delay_s": 0.05}})
    with server:
        r = httpx.get(f"{server.url_for('api')}/items/1")
    assert r.status_code == 504 and r.elapsed.total_seconds() >= 0.05 and upstream.requests == []


def test_partial_write_applies_upstream_but_reports_failure(upstream):
    engine, server = proxied(upstream, {"id": "f", "type": "partial_write", "at_call": 1})
    with server:
        r = httpx.put(f"{server.url_for('api')}/items/9", json={"saved": True})
    assert r.status_code == 500
    assert upstream.store["/items/9"] == {"saved": True}
    assert engine.summary()["f"]["fired"] == 1 and engine.events[0].effective


def test_partial_write_does_not_count_if_the_write_itself_failed(upstream):
    engine, server = proxied(upstream, {"id": "f", "type": "partial_write", "at_call": 1})
    with server:
        assert httpx.put(f"{server.url_for('api')}/conflict", json={}).status_code == 409
        assert httpx.put(f"{server.url_for('api')}/items/9", json={"a": 1}).status_code == 500
    assert engine.summary()["f"] == {"type": "partial_write", "persistence": "transient", "fired": 1, "ineffective": 1}


def test_wrong_values_delivers_changed_body_with_correct_length(upstream):
    engine, server = proxied(upstream, {"type": "silently_wrong_values", "at_call": 1})
    with server:
        r = httpx.get(f"{server.url_for('api')}/items/1")
    assert r.status_code == 200
    assert r.json() == {"id": 1, "amount": 1100, "name": "a"}
    assert int(r.headers["content-length"]) == len(r.content)
    assert engine.events[0].original["amount"] == 1000 and engine.events[0].delivered["amount"] == 1100


def test_schema_drift_and_stale_list(upstream):
    engine, server = proxied(upstream, {"type": "schema_drift", "at_call": 1, "params": {"rename": {"amount": "total"}}},
                             {"type": "stale_data", "at_call": 2})
    with server:
        assert "total" in httpx.get(f"{server.url_for('api')}/items/1").json()
        assert httpx.get(f"{server.url_for('api')}/list").json() == {"entries": [{"n": 100}]}


def test_stale_serves_pre_write_copy_after_a_write(upstream):
    engine, server = proxied(upstream, {"type": "stale_data", "at_call": 3, "path": "/items/1"})
    with server:
        base = server.url_for("api")
        assert httpx.get(f"{base}/items/1").json()["amount"] == 1000
        httpx.put(f"{base}/items/1", json={"id": 1, "amount": 5, "name": "a"})
        assert httpx.get(f"{base}/items/1").json()["amount"] == 1000  # stale
        assert httpx.get(f"{base}/items/1").json()["amount"] == 5  # cleared


@pytest.mark.parametrize("path,status", [("/missing", 404), ("/text", 200), ("/empty", 200)])
def test_mutating_fault_passes_real_reply_and_stays_armed_when_it_cannot_apply(upstream, path, status):
    engine, server = proxied(upstream, {"id": "f", "type": "silently_wrong_values", "at_call": 1})
    with server:
        base = server.url_for("api")
        assert httpx.get(f"{base}{path}").status_code == status
        assert engine.summary()["f"]["fired"] == 0 and engine.summary()["f"]["ineffective"] == 1
        assert httpx.get(f"{base}/items/1").json()["amount"] == 1100
    assert engine.summary()["f"]["fired"] == 1


def test_several_upstreams_route_by_first_segment(upstream):
    other = Upstream()
    other.store["/items/1"] = {"who": "other"}
    engine = FaultEngine(load_specs([{"type": "rate_limit", "at_call": 1, "service": "b"}]))
    try:
        with ProxyServer({"a": upstream.url, "b": other.url}, engine) as server:
            assert httpx.get(f"{server.url_for('a')}/items/1").json()["amount"] == 1000
            assert httpx.get(f"{server.url_for('b')}/items/1").status_code == 429
            assert httpx.get(f"{server.url_for('b')}/items/1").json() == {"who": "other"}
            assert httpx.get(f"http://{server.host}:{server.port}/nope/x").status_code == 404
    finally:
        other.close()


def test_unreachable_upstream_is_a_502_and_does_not_use_up_the_fault():
    engine = FaultEngine(load_specs([{"id": "f", "type": "partial_write", "at_call": 1}]))
    with ProxyServer({"api": "http://127.0.0.1:9"}, engine) as server:
        assert httpx.put(f"{server.url_for('api')}/x", json={}).status_code == 502
    assert engine.summary()["f"]["fired"] == 0


def test_load_config_validates(tmp_path):
    upstreams, engine = load_config({"upstreams": {"a": "http://x"}, "seed": 1, "log": str(tmp_path / "f.jsonl"),
                                     "faults": [{"type": "timeout", "rate": 0.5}]})
    assert upstreams == {"a": "http://x"} and engine.specs[0].type == "timeout"
    engine.close()
    with pytest.raises(ValueError, match="upstreams"):
        load_config({"faults": []})
    with pytest.raises(ValueError, match="unknown config"):
        load_config({"upstreams": {"a": "http://x"}, "fault": []})


# ---------- SQL adapter ----------
ROWS = json.dumps({"columns": ["id", "amount_cents"], "rows": [[1, 1000], [2, 2000]], "truncated": False})
WROTE = json.dumps({"ok": True, "rowcount": 1})


def sql_engine(**fault):
    return FaultEngine(load_specs([{"id": "f", "at_call": 1, **fault}]))


def counting(reply):
    calls = []

    def execute(query):
        calls.append(query)
        return reply

    return execute, calls


@pytest.mark.parametrize("query,kind", [
    ("SELECT * FROM t", "READ"),
    ("  select 1", "READ"),
    ("WITH x AS (SELECT 1) SELECT * FROM x", "READ"),
    ("SELECT * FROM t WHERE note = 'please update'", "READ"),
    ("SELECT 1 -- delete this later", "READ"),
    ("UPDATE t SET a = 1", "WRITE"),
    ("insert into t values (1)", "WRITE"),
    ("WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x", "WRITE"),
    ("SELECT 1; UPDATE t SET a = 1", "WRITE"),
])
def test_classify(query, kind):
    assert classify(query) == kind


def test_sql_passes_through_with_no_fault():
    execute, calls = counting(ROWS)
    assert run_with_faults(FaultEngine([]), "SELECT 1", execute) == ROWS and calls == ["SELECT 1"]


@pytest.mark.parametrize("fault,message", [("timeout", "statement timeout"), ("rate_limit", "too many clients")])
def test_sql_error_faults_never_run_the_statement_and_clear(fault, message):
    engine = sql_engine(type=fault)
    execute, calls = counting(ROWS)
    waits = []
    assert message in run_with_faults(engine, "SELECT 1", execute, sleep=waits.append)
    assert calls == []
    assert run_with_faults(engine, "SELECT 1", execute) == ROWS


def test_sql_partial_write_commits_but_reports_lost_connection():
    engine = sql_engine(type="partial_write")
    execute, calls = counting(WROTE)
    assert "closed the connection" in run_with_faults(engine, "UPDATE t SET a = 1", execute)
    assert calls == ["UPDATE t SET a = 1"] and engine.summary()["f"]["fired"] == 1


def test_sql_partial_write_ignores_reads_and_failed_writes():
    engine = sql_engine(type="partial_write")
    assert run_with_faults(engine, "SELECT 1", counting(ROWS)[0]) == ROWS
    bad = "ERROR: permission denied"
    assert run_with_faults(engine, "UPDATE t SET a = 1", counting(bad)[0]) == bad
    assert engine.summary()["f"]["fired"] == 0
    assert "closed the connection" in run_with_faults(engine, "UPDATE t SET a = 2", counting(WROTE)[0])


def test_sql_wrong_values_changes_a_row_but_keeps_the_shape():
    engine = sql_engine(type="silently_wrong_values")
    out = json.loads(run_with_faults(engine, "SELECT id, amount_cents FROM t", counting(ROWS)[0]))
    assert out["columns"] == ["id", "amount_cents"] and out["truncated"] is False
    assert sorted(r[1] for r in out["rows"]) in ([1000, 2200], [1100, 2000])
    assert [r[0] for r in out["rows"]] == [1, 2]


def test_sql_schema_drift_renames_a_column():
    engine = sql_engine(type="schema_drift", params={"rename": {"amount_cents": "amount"}})
    out = json.loads(run_with_faults(engine, "SELECT 1", counting(ROWS)[0]))
    assert out["columns"] == ["id", "amount"] and out["rows"] == [[1, 1000], [2, 2000]]


def test_sql_stale_hides_the_last_row():
    engine = sql_engine(type="stale_data")
    assert json.loads(run_with_faults(engine, "SELECT 1", counting(ROWS)[0]))["rows"] == [[1, 1000]]


def test_sql_mutating_fault_stays_armed_on_empty_results():
    engine = sql_engine(type="stale_data")
    empty = json.dumps({"columns": ["id"], "rows": [], "truncated": False})
    assert run_with_faults(engine, "SELECT 1", counting(empty)[0]) == empty
    assert engine.summary()["f"]["fired"] == 0
