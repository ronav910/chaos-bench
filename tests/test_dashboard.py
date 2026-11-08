import json

from chaosbench import dashboard


def make_run(root, name, agent="llm-ollama:qwen3:8b", summary="done", checks=None, passed=False, silent=True):
    d = root / name
    d.mkdir()
    (d / "result.json").write_text(json.dumps({
        "family": "f", "agent": agent, "size": 1, "seed": 0, "expected_steps": 14, "wall_s": 1.0,
        "run": {"steps": 1, "stop_reason": "finished", "summary": summary, "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
        "grade": {"passed": passed, "score": 0.0, "silent_failure": silent, "claimed_success": True, "checks": checks or {"wrong": [1], "ok": []}},
    }))
    events = [{"type": "model", "prompt_tokens": 10, "completion_tokens": 1},
              {"type": "tool", "name": "run_sql", "args": '{"query":"SELECT\\n 1"}', "result": "x" * 900},
              {"type": "tool", "name": "http_request", "args": {"method": "GET", "path": "/a", "service": "s"}, "result": "HTTP 404\nno"}]
    (d / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in events))


def test_describe_call():
    assert dashboard.describe_call("run_sql", '{"query":"SELECT\\n  1"}') == "SELECT 1"
    assert dashboard.describe_call("http_request", {"method": "PUT", "path": "/a", "service": "s", "body": {"x": 1}}) == 's: PUT /a {"x": 1}'
    assert dashboard.describe_call("finish", '{"success":true,"summary":"s"}') == "success=true"
    assert dashboard.describe_call("run_sql", "{bad") == "{bad"


def test_nearest_length():
    assert [dashboard.nearest_length(n) for n in (4, 7, 16, 39, 145)] == [5, 5, 15, 40, 150]


def test_collect_splits_models_from_baselines_and_trims(tmp_path):
    make_run(tmp_path, "20270101_a")
    make_run(tmp_path, "20270101_b", agent="oracle", passed=True, silent=False)
    make_run(tmp_path, "20270101_c", agent="noop")
    (tmp_path / "20270101_unfinished").mkdir()
    data = dashboard.collect(tmp_path)
    assert [r["id"] for r in data["runs"]] == ["20270101_a"]
    run = data["runs"][0]
    assert run["model"] == "qwen3:8b" and run["length"] == 15 and run["checks"] == {"wrong": [1]}
    assert len(run["events"][0]["result"]) < 520 and not run["events"][0]["error"] and run["events"][1]["error"]
    assert {(b["agent"], b["passed"], b["flagged"]) for b in data["baselines"]} == {("oracle", 1, 0), ("noop", 0, 1)}


def test_run_text_cannot_close_the_script_tag(tmp_path):
    make_run(tmp_path, "20270101_a", summary="</script><script>alert(1)</script>")
    page = dashboard.render(dashboard.collect(tmp_path), dashboard.TEMPLATE.read_text())
    assert "</script><script>alert" not in page
    assert "/*__DATA__*/" not in page


def test_run_text_only_ever_reaches_the_page_as_text():
    template = dashboard.TEMPLATE.read_text()
    assert "/*__DATA__*/null" in template
    # The one innerHTML draws the numeric context chart. Everything else goes through textContent.
    assert template.count("innerHTML") == 1 and "innerHTML = contextChart(" in template


def add_fault(root, name, fired=1):
    d = root / name
    record = json.loads((d / "result.json").read_text())
    record["fault"] = "rate_limit-middle-transient"
    record["fault_detail"] = {"type": "rate_limit", "position": "middle", "persistence": "transient", "placement": "hittable", "fired": fired, "first_hit_call": 2}
    (d / "result.json").write_text(json.dumps(record))
    log = [{"call_index": 2, "fault": "rate_limit", "service": "s", "method": "GET", "path": "/a", "effective": True, "detail": None},
           {"call_index": 3, "fault": "rate_limit", "service": "s", "method": "GET", "path": "/b", "effective": False, "detail": "x"}]
    (d / "faults.jsonl").write_text("\n".join(json.dumps(e) for e in log))


def test_fault_runs_carry_their_fault_and_only_effective_hits(tmp_path):
    make_run(tmp_path, "20270101_a")
    make_run(tmp_path, "20270101_b")
    add_fault(tmp_path, "20270101_b")
    plain, faulty = dashboard.collect(tmp_path)["runs"]
    assert plain["fault"] is None and plain["faultEvents"] == [] and not plain["notExercised"]
    assert faulty["fault"] == "rate_limit-middle-transient" and [e["call"] for e in faulty["faultEvents"]] == [2]


def test_unfired_fault_is_flagged(tmp_path):
    make_run(tmp_path, "20270101_a")
    add_fault(tmp_path, "20270101_a", fired=0)
    assert dashboard.collect(tmp_path)["runs"][0]["notExercised"]


def test_scripted_fault_runs_stay_out_of_the_audit_table(tmp_path):
    make_run(tmp_path, "20270101_a", agent="oracle", passed=True, silent=False)
    make_run(tmp_path, "20270101_b", agent="oracle", silent=True)
    add_fault(tmp_path, "20270101_b")
    [row] = dashboard.collect(tmp_path)["baselines"]
    assert row["runs"] == 1 and row["passed"] == 1


def test_recovery_rows_are_model_runs_only(tmp_path):
    make_run(tmp_path, "20270101_a", passed=True, silent=False)
    for name, agent in (("20270101_b", "llm-ollama:qwen3:8b"), ("20270101_c", "oracle")):
        make_run(tmp_path, name, agent=agent, passed=True, silent=False)
        result = tmp_path / name / "result.json"
        record = json.loads(result.read_text())
        record["fault"] = "rate_limit-middle-transient"
        record["fault_detail"] = {"type": "rate_limit", "position": "middle", "persistence": "transient", "placement": "hittable", "fired": 1}
        result.write_text(json.dumps(record))
    [row] = dashboard.collect(tmp_path)["recovery"]
    assert row["agent"] == "llm-ollama:qwen3:8b" and row["counted"] == 1 and row["recovered"] == 1
