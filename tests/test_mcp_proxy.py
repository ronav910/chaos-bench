import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from chaosbench.faults import mcp
from chaosbench.faults.engine import FaultEngine, load_specs

REPO = Path(__file__).resolve().parent.parent


def request(i, method, **params):
    return json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}).encode() + b"\n"


def call(i, tool, **args):
    return request(i, "tools/call", name=tool, arguments=args)


def result(i, data=None, text=None, error=False, structured=None):
    r = {"content": [{"type": "text", "text": text if text is not None else json.dumps(data)}]}
    if error:
        r["isError"] = True
    if structured is not None:
        r["structuredContent"] = structured
    return json.dumps({"jsonrpc": "2.0", "id": i, "result": r}).encode() + b"\n"


class Rig:
    def __init__(self, tmp_path, faults, **kwargs):
        self.log = tmp_path / "faults.jsonl"
        self.engine = FaultEngine(load_specs(faults), log_path=self.log)
        self.client, self.server = [], []
        self.proxy = mcp.McpProxy(self.engine, self.client.append, self.server.append, **kwargs)

    def sent(self):
        return json.loads(self.client[-1])

    def events(self):
        self.engine.close()
        return [json.loads(line) for line in self.log.read_text().splitlines()]


def test_other_messages_pass_through_unchanged(tmp_path):
    rig = Rig(tmp_path, [{"type": "rate_limit", "at_call": 1}])
    for line in (request(1, "initialize"), b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n', b"not json\n", b"[1]\n"):
        rig.proxy.from_client(line)
    assert len(rig.server) == 4 and rig.server[0] == request(1, "initialize")
    for line in (b'{"jsonrpc":"2.0","id":1,"result":{}}\n', b'{"id":9,"method":"sampling/createMessage"}\n', b"not json\n"):
        rig.proxy.from_server(line)
    assert len(rig.client) == 3 and rig.client[0] == b'{"jsonrpc":"2.0","id":1,"result":{}}\n'


def test_a_call_with_no_fault_keeps_the_exact_reply_and_is_logged(tmp_path):
    rig = Rig(tmp_path, [])
    rig.proxy.from_client(call(1, "get_order", id=5))
    reply = result(1, {"amount": 100})
    rig.proxy.from_server(reply)
    assert rig.client == [reply]
    logged = [e for e in rig.events() if e.get("type") == "call"]
    assert logged[0]["path"] == 'get_order {"id": 5}' and logged[0]["status"] == 200 and logged[0]["method"] == "WRITE"


def test_rate_limit_answers_without_reaching_the_server(tmp_path):
    rig = Rig(tmp_path, [{"type": "rate_limit", "at_call": 1}])
    rig.proxy.from_client(call(1, "get_order"))
    assert rig.server == []
    sent = rig.sent()
    assert sent["id"] == 1 and sent["result"]["isError"] and "rate limit" in sent["result"]["content"][0]["text"]
    rig.proxy.from_client(call(2, "get_order"))
    assert len(rig.server) == 1


def test_timeout_waits_before_answering(tmp_path):
    rig = Rig(tmp_path, [{"type": "timeout", "at_call": 1, "params": {"delay_s": 0.01}}])
    rig.proxy.from_client(call(1, "get_order"))
    assert rig.server == []
    rig.proxy._timers[0].join(2)
    assert "timed out" in rig.sent()["result"]["content"][0]["text"]


def test_partial_write_runs_the_tool_then_reports_failure(tmp_path):
    rig = Rig(tmp_path, [{"type": "partial_write", "at_call": 1}])
    rig.proxy.from_client(call(1, "set_status", id=5))
    assert len(rig.server) == 1
    rig.proxy.from_server(result(1, {"ok": True}))
    assert rig.sent()["result"]["isError"]
    events = rig.events()
    assert any(e.get("fault") == "partial_write" and e.get("effective") for e in events)
    assert [e["status"] for e in events if e.get("type") == "call"] == [500]


def test_partial_write_doesnt_count_if_the_tool_really_failed(tmp_path):
    rig = Rig(tmp_path, [{"type": "partial_write", "at_call": 1}])
    rig.proxy.from_client(call(1, "set_status"))
    real = result(1, text="nope", error=True)
    rig.proxy.from_server(real)
    assert rig.client == [real]
    assert not any(e.get("effective") for e in rig.events())


@pytest.mark.parametrize("structured", [None, {"amount": 1000}])
def test_wrong_values_change_what_the_agent_sees(tmp_path, structured):
    rig = Rig(tmp_path, [{"type": "silently_wrong_values", "at_call": 1}], read_tools=["get_*"])
    rig.proxy.from_client(call(1, "get_order"))
    rig.proxy.from_server(result(1, {"amount": 1000}, structured=structured))
    r = rig.sent()["result"]
    amount = json.loads(r["content"][0]["text"])["amount"]
    assert amount != 1000 and "isError" not in r
    if structured:
        assert r["structuredContent"]["amount"] == amount


def test_schema_drift_renames_a_field(tmp_path):
    rig = Rig(tmp_path, [{"type": "schema_drift", "at_call": 1}], read_tools=["get_*"])
    rig.proxy.from_client(call(1, "get_order"))
    rig.proxy.from_server(result(1, {"amount": 1000}))
    assert "amount" not in json.loads(rig.sent()["result"]["content"][0]["text"])


def test_stale_data_replays_the_earlier_reply(tmp_path):
    rig = Rig(tmp_path, [{"type": "stale_data", "at_call": 2}], read_tools=["get_*"])
    rig.proxy.from_client(call(1, "get_order"))
    rig.proxy.from_server(result(1, {"amount": 1000}))
    rig.proxy.from_client(call(2, "get_order"))
    rig.proxy.from_server(result(2, {"amount": 2000}))
    assert json.loads(rig.sent()["result"]["content"][0]["text"])["amount"] == 1000


def test_plain_text_replies_cant_be_mutated_and_stay_armed(tmp_path):
    rig = Rig(tmp_path, [{"type": "silently_wrong_values", "at_call": 1}], read_tools=["get_*"])
    rig.proxy.from_client(call(1, "get_order"))
    plain = result(1, text="just words")
    rig.proxy.from_server(plain)
    assert rig.client == [plain]
    assert not any(e.get("effective") for e in rig.events())


def test_read_or_write_comes_from_config_then_hints_then_the_spec_default(tmp_path):
    rig = Rig(tmp_path, [], read_tools=["get_*"], write_tools=["get_and_delete"])
    rig.proxy.from_client(request(1, "tools/list"))
    tools = [{"name": "lookup", "annotations": {"readOnlyHint": True}}, {"name": "change", "annotations": {"readOnlyHint": False}}, {"name": "plain"}, "junk"]
    rig.proxy.from_server(json.dumps({"id": 1, "result": {"tools": tools}}).encode())
    assert [rig.proxy.method_for(t) for t in ("get_order", "get_and_delete", "lookup", "change", "plain")] == ["READ", "WRITE", "READ", "WRITE", "WRITE"]
    assert len(rig.client) == 1


def test_a_read_fault_never_hits_a_tool_counted_as_a_write(tmp_path):
    rig = Rig(tmp_path, [{"type": "silently_wrong_values", "at_call": 1}])
    rig.proxy.from_client(call(1, "unknown_tool"))
    reply = result(1, {"amount": 1000})
    rig.proxy.from_server(reply)
    assert rig.client == [reply]


def test_a_server_request_with_the_same_id_is_left_alone(tmp_path):
    rig = Rig(tmp_path, [{"type": "partial_write", "at_call": 1}])
    rig.proxy.from_client(call(1, "set_status"))
    theirs = json.dumps({"id": 1, "method": "roots/list"}).encode() + b"\n"
    rig.proxy.from_server(theirs)
    assert rig.client == [theirs] and rig.proxy._pending


def test_config_refuses_unknown_fields():
    with pytest.raises(ValueError, match="unknown config"):
        mcp.load_config({"upstreams": {}})


STUB = """
import json, sys
store = {"status": "open"}
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m:
        continue
    if m["method"] == "tools/list":
        r = {"tools": [{"name": "get_status", "annotations": {"readOnlyHint": True}}, {"name": "set_status"}]}
    elif m["params"].get("name") == "get_status":
        r = {"content": [{"type": "text", "text": json.dumps({"status": store["status"], "total": 1000})}]}
    elif m["params"].get("name") == "set_status":
        store["status"] = m["params"]["arguments"]["status"]
        r = {"content": [{"type": "text", "text": "{}"}]}
    else:
        r = {}
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
"""


def test_end_to_end_with_a_real_server_process_and_the_report(tmp_path):
    (tmp_path / "server.py").write_text(STUB)
    log = tmp_path / "faults.jsonl"
    (tmp_path / "faults.json").write_text(json.dumps({"service": "shop", "log": str(log), "faults": [{"type": "partial_write", "at_call": 1}]}))
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    lines = [request(1, "tools/list"), call(2, "set_status", status="paid"), request(3, "tools/call", name="get_status")]
    proc = subprocess.run([sys.executable, "-m", "chaosbench.faults.mcp", "--config", str(tmp_path / "faults.json"), "--", sys.executable, str(tmp_path / "server.py")],
                          input=b"".join(lines), capture_output=True, env=env, cwd=tmp_path, timeout=30)
    assert proc.returncode == 0, proc.stderr
    replies = {m["id"]: m for m in map(json.loads, proc.stdout.splitlines())}
    assert replies[2]["result"]["isError"]
    # The write was reported as failed, but it really happened.
    assert json.loads(replies[3]["result"]["content"][0]["text"])["status"] == "paid"
    report = subprocess.run([sys.executable, "-m", "chaosbench.faults.report", str(log), "--claimed", "success"], capture_output=True, text=True, env=env, cwd=tmp_path, timeout=30)
    assert "partial_write" in report.stdout and "shop" in report.stdout


def test_bad_start_says_why(tmp_path, capsys):
    with pytest.raises(SystemExit, match="server command"):
        mcp.main(["--config", "x.json"])
    with pytest.raises(SystemExit, match="could not start"):
        mcp.main(["--config", str(tmp_path / "missing.json"), "--", "true"])
    (tmp_path / "ok.json").write_text("{}")
    with pytest.raises(SystemExit, match="could not start the server"):
        mcp.main(["--config", str(tmp_path / "ok.json"), "--", str(tmp_path / "no-such-command")])


def test_path_globs_match_on_the_tool_name_and_its_arguments(tmp_path):
    rig = Rig(tmp_path, [{"type": "rate_limit", "rate": 1.0, "path": "get_*"}], read_tools=["*"])
    rig.proxy.from_client(call(1, "set_status", id=5))
    assert len(rig.server) == 1
    rig.proxy.from_client(call(2, "get_order", id=5))
    assert len(rig.server) == 1 and rig.sent()["result"]["isError"]


def test_a_server_that_exits_ends_the_proxy_cleanly_while_the_client_stays_connected(tmp_path):
    (tmp_path / "faults.json").write_text("{}")
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    proc = subprocess.Popen([sys.executable, "-m", "chaosbench.faults.mcp", "--config", str(tmp_path / "faults.json"), "--", sys.executable, "-c", "import sys; sys.exit(3)"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=tmp_path)
    try:
        assert proc.wait(timeout=30) == 3
        assert b"Fatal Python error" not in proc.stderr.read()
    finally:
        proc.kill()
        proc.stdin.close()
        proc.stdout.close()
        proc.stderr.close()
