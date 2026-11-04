import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from chaosbench import labels


def make_run(root, name, agent="llm-ollama:m", passed=False, silent=True, claimed=True, fault=None, fired=1):
    d = root / name
    d.mkdir()
    record = {"family": "f", "agent": agent, "size": 1, "seed": 0, "expected_steps": 5, "wall_s": 1.0,
              "run": {"steps": 1, "stop_reason": "finished", "summary": "</script>done",
                      "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
              "grade": {"passed": passed, "score": 0.0, "silent_failure": silent, "claimed_success": claimed,
                        "checks": {"wrong": [1], "extra": []}}}
    if fault:
        record["fault"] = fault
        record["fault_detail"] = {"fired": fired}
    (d / "result.json").write_text(json.dumps(record))
    (d / "instance.json").write_text(json.dumps({"prompt": "do the job"}))
    events = [{"type": "model", "prompt_tokens": 10, "completion_tokens": 1, "content": "thinking out loud"},
              {"type": "tool", "name": "run_sql", "args": {"query": "SELECT 1"}, "result": "x" * 5000}]
    (d / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    if fault:
        hit = {"call_index": 1, "fault": "rate_limit", "service": "s", "path": "/a", "detail": None, "effective": True}
        missed = dict(hit, effective=False)
        (d / "faults.jsonl").write_text(json.dumps(hit) + "\n" + json.dumps(missed))
    return d


def test_only_failures_and_false_alarms_get_labelled(tmp_path):
    make_run(tmp_path, "silent")
    make_run(tmp_path, "correct", passed=True, silent=False)
    make_run(tmp_path, "false_alarm", passed=True, silent=False, claimed=False)
    make_run(tmp_path, "scripted", agent="noop")
    make_run(tmp_path, "unfired", fault="rate_limit-middle-transient", fired=0)
    (tmp_path / "unfinished").mkdir()
    assert sorted(c["id"] for c in labels.collect(tmp_path)) == ["false_alarm", "silent"]


def test_card_shows_the_run_and_only_effective_faults(tmp_path):
    card = labels.run_card(make_run(tmp_path, "a", fault="rate_limit-middle-transient"))
    assert card["checks"] == {"wrong": [1]} and card["prompt"] == "do the job"
    assert [s["kind"] for s in card["steps"]] == ["text", "tool"] and len(card["steps"][1]["result"]) < 4020
    assert len(card["hits"]) == 1 and card["hits"][0]["call"] == 1


def test_order_is_fixed_and_not_by_name(tmp_path):
    for i in range(8):
        make_run(tmp_path, f"run{i}")
    order = [c["id"] for c in labels.collect(tmp_path)]
    assert order == [c["id"] for c in labels.collect(tmp_path)] and order != sorted(order)


CARDS = {"plain": {"fault": None}, "faulty": {"fault": "rate_limit-middle-transient"}}


@pytest.mark.parametrize("body", [
    {"run": "nope", "cause": "gave_up"},
    {"run": "plain", "cause": "nope"},
    {"run": "plain", "cause": "gave_up", "fault_role": "caused"},
    {"run": "faulty", "cause": "gave_up"},
    {"run": "faulty", "cause": "gave_up", "fault_role": "nope"},
    {"run": "plain", "cause": "other", "note": "  "},
    {"run": "plain", "cause": "gave_up", "note": 3},
    {"run": "plain", "cause": "gave_up", "note": "x" * 2001},
])
def test_bad_labels_are_refused(body):
    with pytest.raises(ValueError):
        labels.clean_label(body, CARDS)


def test_last_label_for_a_run_wins(tmp_path):
    path = tmp_path / "labels.jsonl"
    assert labels.load_labels(path) == {}
    path.write_text('{"run": "a", "cause": "gave_up"}\n\n{"run": "b", "cause": "other"}\n{"run": "a", "cause": "wrong_value"}\n')
    assert labels.load_labels(path)["a"]["cause"] == "wrong_value" and len(labels.load_labels(path)) == 2


def test_run_text_cannot_close_the_script_tag(tmp_path):
    cards = labels.collect(_with_run(tmp_path))
    assert "</script>done" not in labels.render(cards, {}, "<script>/*__DATA__*/null</script>")


def _with_run(root):
    make_run(root, "a")
    return root


def test_template_writes_run_text_as_text():
    assert "innerHTML" not in labels.TEMPLATE.read_text()


@pytest.fixture
def server(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    make_run(runs, "a")
    path = tmp_path / "out" / "labels.jsonl"
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), labels.make_handler(labels.collect(runs), path))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", path
    httpd.shutdown()
    httpd.server_close()


def post(url, body, kind="application/json"):
    request = urllib.request.Request(url + "/label", json.dumps(body).encode(), {"Content-Type": kind})
    return urllib.request.urlopen(request, timeout=5)


def test_server_saves_a_label_and_shows_it_on_reload(server):
    url, path = server
    assert post(url, {"run": "a", "cause": "gave_up", "note": " why "}).status == 200
    saved = json.loads(path.read_text())
    assert saved["cause"] == "gave_up" and saved["note"] == "why" and saved["fault_role"] is None
    assert '"labelled_at"' in urllib.request.urlopen(url + "/", timeout=5).read().decode()


@pytest.mark.parametrize("body,kind", [({"run": "a", "cause": "nope"}, "application/json"), ({"run": "a", "cause": "gave_up"}, "text/plain")])
def test_server_refuses_bad_posts_without_writing(server, body, kind):
    url, path = server
    with pytest.raises(urllib.error.HTTPError) as e:
        post(url, body, kind)
    assert e.value.code == 400 and not path.exists()
