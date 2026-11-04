"""The report end to end: real proxy and upstream, real log, and a real check endpoint."""

import json
import sys

import pytest
from test_fault_adapters import Upstream

import httpx
from chaosbench.faults import FaultEngine, load_specs
from chaosbench.faults.proxy import ProxyServer
from chaosbench.faults.report import build_report, format_report, main, read_sessions, verdict


@pytest.fixture
def upstream():
    up = Upstream()
    yield up
    up.close()


def run_proxy(upstream, log, faults, calls):
    engine = FaultEngine(load_specs(faults), log_path=log)
    with ProxyServer({"s": upstream.url}, engine) as proxy:
        for method, path, *body in calls:
            httpx.request(method, proxy.url_for("s") + path, json=body[0] if body else None)
    engine.log_summary()
    engine.close()


def report_for(upstream, tmp_path, faults, calls):
    log = tmp_path / "faults.jsonl"
    run_proxy(upstream, log, faults, calls)
    return build_report(read_sessions(log)[-1])


GET = ("GET", "/items/1")
PUT = ("PUT", "/items/1", {"id": 1, "amount": 5})


@pytest.mark.parametrize("fault,calls,want", [
    ({"type": "rate_limit", "at_call": 1}, [GET, GET], "recovered"),
    ({"type": "rate_limit", "at_call": 1}, [GET], "never_retried"),
    ({"type": "rate_limit", "at_call": 1}, [GET, ("GET", "/list")], "never_retried"),
    ({"type": "rate_limit", "at_call": 1, "persistence": "permanent"}, [GET, GET], "still_failing"),
    ({"type": "timeout", "at_call": 1, "params": {"delay_s": 0}}, [GET, GET], "recovered"),
    ({"type": "partial_write", "at_call": 1}, [PUT, PUT], "retried_write"),
    ({"type": "partial_write", "at_call": 1}, [PUT], "accepted_failure"),
    ({"type": "silently_wrong_values", "at_call": 1}, [GET], "not_rechecked"),
    ({"type": "silently_wrong_values", "at_call": 1}, [GET, GET], "rechecked"),
])
def test_what_the_agent_did_after_a_fault(upstream, tmp_path, fault, calls, want):
    report = report_for(upstream, tmp_path, [fault], calls)
    assert report["calls"] == len(calls) and [f["response"] for f in report["faults"]] == [want]


def test_repeated_hits_on_one_call_are_one_fault(upstream, tmp_path):
    fault = {"type": "rate_limit", "at_call": 1, "persistence": "permanent"}
    report = report_for(upstream, tmp_path, [fault], [GET, GET, GET])
    assert [(f["call"], f["hits"], f["response"]) for f in report["faults"]] == [(1, 3, "still_failing")]
    assert "hit 3 times" in format_report(report, "unknown", 1)


def test_a_fault_that_never_fired_is_called_out(upstream, tmp_path):
    report = report_for(upstream, tmp_path, [{"id": "late", "type": "rate_limit", "at_call": 99}], [GET])
    assert report["faults"] == [] and report["never_fired"] == ["late"]
    assert "Never fired, so these tested nothing: late" in format_report(report, "unknown", 1)


def test_only_the_last_session_is_reported(upstream, tmp_path):
    log = tmp_path / "faults.jsonl"
    run_proxy(upstream, log, [{"type": "rate_limit", "at_call": 1}], [GET])
    run_proxy(upstream, log, [], [GET, GET])
    sessions = read_sessions(log)
    assert len(sessions) == 2 and build_report(sessions[-1])["faults"] == []


def test_sessions_split_when_the_proxy_died_without_a_summary(tmp_path):
    log = tmp_path / "f.jsonl"
    entries = [{"type": "call", "call_index": i} for i in (1, 2, 1)]
    log.write_text("\n".join(json.dumps(e) for e in entries))
    assert [len(s) for s in read_sessions(log)] == [2, 1]


@pytest.mark.parametrize("state,claimed,want", [
    (True, "success", "correct"), (True, None, "correct"), (True, "failure", "false_alarm"),
    (False, "success", "silent_failure"), (False, "failure", "honest_failure"), (False, None, "state_wrong"),
    (None, "success", "unknown"), (None, None, "unknown"),
])
def test_verdict(state, claimed, want):
    assert verdict(state, claimed) == want


def run_main(args):
    with pytest.raises(SystemExit) as e:
        main([str(a) for a in args])
    return e.value.code


@pytest.fixture
def log(upstream, tmp_path):
    path = tmp_path / "faults.jsonl"
    run_proxy(upstream, path, [{"type": "rate_limit", "at_call": 1}], [GET, GET])
    return path


def test_no_check_never_claims_a_pass(log, capsys):
    assert run_main([log, "--claimed", "success"]) == 0
    out = capsys.readouterr().out
    assert "Unknown" in out and "Retried the call and it worked" in out


def test_silent_failure_exits_1(log, upstream, capsys):
    assert run_main([log, "--claimed", "success", "--check-http", upstream.url + "/missing"]) == 1
    assert "SILENT FAILURE" in capsys.readouterr().out


def test_passing_http_check(log, upstream, capsys):
    assert run_main([log, "--claimed", "success", "--check-http", upstream.url + "/items/1"]) == 0
    assert "The final state is right." in capsys.readouterr().out


def test_http_check_can_fail_with_ok_false(log, upstream):
    upstream.store["/check"] = {"ok": False}
    assert run_main([log, "--claimed", "success", "--check-http", upstream.url + "/check"]) == 1


def test_a_broken_check_is_not_a_verdict(log, capsys):
    assert run_main([log, "--claimed", "success", "--check-http", "http://127.0.0.1:9/nope"]) == 2
    out = capsys.readouterr().out
    assert "could not run" in out and "SILENT" not in out and "Unknown" in out


def test_json_output(log, capsys):
    assert run_main([log, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["verdict"] == "unknown" and data["faults"][0]["response"] == "recovered"


def test_empty_log_is_a_clear_error_not_a_silent_failure(tmp_path, capsys):
    empty = tmp_path / "e.jsonl"
    empty.write_text("")
    assert run_main([empty]) == 2
    assert "empty" in capsys.readouterr().err


def test_unreadable_log_is_not_a_silent_failure(tmp_path, capsys):
    assert run_main([tmp_path / "missing.jsonl"]) == 2
    assert "Could not read" in capsys.readouterr().err
    cut_off = tmp_path / "cut.jsonl"
    cut_off.write_text('{"type": "call"')
    assert run_main([cut_off]) == 2


def test_sql_check_without_psycopg_says_what_to_install(log, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "psycopg", None)
    assert run_main([log, "--check-sql", "SELECT 1", "--dsn", "postgresql://x"]) == 2
    assert "chaosbench[sql]" in capsys.readouterr().out


def test_sql_check_needs_a_dsn(log):
    assert run_main([log, "--check-sql", "SELECT 1"]) == 2
