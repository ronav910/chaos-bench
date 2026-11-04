import json
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from chaosbench import judge


def card(fault=None, **kwargs):
    return {"id": "run1", "prompt": "do the job", "fault": fault, "claimed": True, "summary": "all done", "checks": {"wrong": [1]},
            "steps": [{"kind": "text", "text": "planning"}, {"kind": "tool", "name": "run_sql", "args": "{}", "result": "ok"},
                      {"kind": "tool", "name": "finish", "args": "{}", "result": "done"}],
            "hits": [{"call": 1, "fault": "rate_limit", "detail": None}] if fault else [], **kwargs}


def reply(args=None, tokens=100):
    calls = [SimpleNamespace(id="c1", name="label_run", arguments=json.dumps(args) if isinstance(args, dict) else args)] if args is not None else []
    return SimpleNamespace(tool_calls=calls, message={"role": "assistant", "content": ""}, prompt_tokens=tokens, completion_tokens=10)


@dataclass
class FakeModel:
    replies: list
    spec: str = "ollama:m-32k"
    thinking: bool = False
    seen: list = field(default_factory=list)

    def complete(self, messages, tools):
        self.seen.append((list(messages), tools))
        return self.replies.pop(0)


def test_description_shows_the_run_and_marks_the_fault():
    text = judge.describe(card(fault="rate_limit-middle-transient"))
    for part in ("do the job", "planning", "1. run_sql", "success=true", '{"wrong": [1]}', "INJECTED FAULT: rate_limit-middle-transient"):
        assert part in text
    assert text.index("Injected fault on the next call") < text.index("1. run_sql")
    assert "INJECTED FAULT" not in judge.describe(card())


def test_false_alarm_and_silent_reporting_are_described():
    assert "The final data is right." in judge.describe(card(checks={}))
    assert "never reported back" in judge.describe(card(claimed=None))


def test_a_good_label_is_recorded():
    record = judge.judge_run(card(), FakeModel([reply({"cause": "gave_up", "reason": "stopped"})]))
    assert record["cause"] == "gave_up" and record["fault_role"] is None and record["reason"] == "stopped" and "error" not in record
    assert record["tokens"] == 110 and not record["overflow"]


def test_the_tool_only_asks_about_the_fault_on_fault_runs():
    assert "fault_role" not in judge.label_tool(False)["function"]["parameters"]["properties"]
    assert "fault_role" in judge.label_tool(True)["function"]["parameters"]["required"]


def test_a_bad_label_gets_one_retry():
    model = FakeModel([reply({"cause": "nope"}), reply({"cause": "gave_up"})])
    record = judge.judge_run(card(), model)
    assert record["cause"] == "gave_up" and "error" not in record
    retry = model.seen[1][0]
    assert [m["role"] for m in retry[-3:]] == ["assistant", "tool", "user"]


@pytest.mark.parametrize("replies", [
    [reply(), reply()],
    [reply("not json"), reply("[1]")],
    [reply({"cause": "gave_up"}), reply({"cause": "gave_up", "fault_role": "nope"})],
])
def test_no_valid_label_is_said_plainly(replies):
    record = judge.judge_run(card(fault="f"), FakeModel(replies))
    assert record["cause"] is None and record["error"]


def test_a_call_over_the_context_limit_is_flagged():
    model = FakeModel([reply({"cause": "gave_up"}, tokens=40000)])
    assert judge.judge_run(card(), model)["overflow"]


def test_kappa():
    assert judge.kappa([]) is None
    assert judge.kappa([("a", "a"), ("b", "b")]) == 1
    assert judge.kappa([("a", "b"), ("b", "a")]) == -1
    assert judge.kappa([("a", "a"), ("a", "a")]) is None


def test_agreement_only_compares_valid_labels():
    hand = {r: {"cause": "gave_up", "fault_role": "caused"} for r in "abcde"}
    judged = {"a": {"cause": "gave_up", "fault_role": "caused"}, "b": {"cause": "wrong_value", "fault_role": "unclear", "reason": "why"},
              "c": {"cause": None, "fault_role": None}, "d": {"cause": "gave_up", "fault_role": "caused", "overflow": True}}
    a = judge.agreement(hand, judged)
    assert (a["hand_labelled"], a["judged"], a["compared"], a["left_out"]) == (5, 4, 2, 2)
    assert a["cause_agreement"] == 0.5 and a["role_runs"] == 2 and a["role_agreement"] == 0.5
    assert [d["run"] for d in a["disagreements"]] == ["b"]
    assert "Cause: 50% agreement" in judge.format_report(a) and "hand: gave_up, judge: wrong_value" in judge.format_report(a)


def test_no_labels_reports_without_a_number():
    a = judge.agreement({}, {})
    assert a["cause_agreement"] is None and "Cause: - agreement, kappa -" in judge.format_report(a)


def test_report_calls_no_model(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(judge, "ChatModel", lambda *a, **k: pytest.fail("called a model"))
    judge.main(["--report", "--labels", str(tmp_path / "h.jsonl"), "--out", str(tmp_path / "j.jsonl")])
    assert "0 hand labels" in capsys.readouterr().out


def test_model_is_required_to_judge(tmp_path):
    with pytest.raises(SystemExit):
        judge.main(["--out", str(tmp_path / "j.jsonl")])
