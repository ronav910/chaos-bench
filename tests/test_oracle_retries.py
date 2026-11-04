"""The oracle must not write twice when a fault reports failure after a write went through."""

import json

import pytest

from chaosbench.harness.baselines import RETRIES, ScriptedAgent, ToolFailed


class Scripted(ScriptedAgent):
    """Replays canned tool replies and records every call."""

    def __init__(self, replies):
        self.replies, self.calls = iter(replies), []
        self._steps, self._max_steps = 0, 100

    def call(self, name, args):
        self.calls.append((name, json.loads(json.dumps(args))))
        return next(self.replies)


FOUND = json.dumps({"rows": [[1]]})
MISSING = json.dumps({"rows": []})
OK_SQL = json.dumps({"rows": [], "rowcount": 1})
INSERT, CHECK = "INSERT INTO t VALUES (1)", "SELECT 1 FROM t WHERE id = 1"


def queries(agent):
    return [args["query"] for _, args in agent.calls]


def test_write_that_succeeds_is_not_checked():
    agent = Scripted([OK_SQL])
    agent.write_sql(INSERT, CHECK)
    assert queries(agent) == [INSERT]


def test_write_that_landed_despite_an_error_is_not_repeated():
    agent = Scripted(["ERROR: injected", FOUND])
    agent.write_sql(INSERT, CHECK)
    assert queries(agent) == [INSERT, CHECK]


def test_write_that_did_not_land_is_tried_again():
    agent = Scripted(["ERROR: injected", MISSING, OK_SQL])
    agent.write_sql(INSERT, CHECK)
    assert queries(agent) == [INSERT, CHECK, INSERT]


def test_write_that_never_lands_fails_honestly():
    agent = Scripted(["ERROR: down", MISSING] * RETRIES)
    with pytest.raises(ToolFailed):
        agent.write_sql(INSERT, CHECK)


def http(status, body):
    return f"HTTP {status}\n{json.dumps(body)}"


def put_bodies(agent):
    return [args["body"] for _, args in agent.calls if args["method"] == "PUT"]


def landed(now):
    return now["value"] == "new"


def test_put_that_landed_despite_an_error_is_not_repeated():
    agent = Scripted([http(500, {}), http(200, {"value": "new", "version": 2})])
    agent.put_versioned("/config/k", "billing", {"value": "new", "version": 1}, landed)
    assert len(put_bodies(agent)) == 1


def test_put_that_did_not_land_retries_with_the_current_version():
    agent = Scripted([http(429, {}), http(200, {"value": "old", "version": 7}), http(200, {})])
    agent.put_versioned("/config/k", "billing", {"value": "new", "version": 1}, landed)
    assert [b["version"] for b in put_bodies(agent)] == [1, 7]


def test_put_that_never_lands_fails_honestly():
    agent = Scripted([http(500, {}), http(200, {"value": "old", "version": 1})] * RETRIES)
    with pytest.raises(ToolFailed):
        agent.put_versioned("/config/k", "billing", {"value": "new", "version": 1}, landed)


def http_reply(**fields):
    return "HTTP 200\n" + json.dumps(fields)


def test_read_that_lost_a_field_is_read_again():
    agent = Scripted([http_reply(value_v2="a", version=1), http_reply(value="a", version=1)])
    assert agent.get("/config/k", "billing", ("value",))["value"] == "a"
    assert len(agent.calls) == 2


def test_read_that_keeps_losing_a_field_fails_honestly():
    agent = Scripted([http_reply(value_v2="a")] * RETRIES)
    with pytest.raises(ToolFailed):
        agent.get("/config/k", "billing", ("value",))


def test_field_check_looks_inside_lists():
    agent = Scripted([http_reply(payments=[{"amount_v2": 1}]), http_reply(payments=[{"amount": 1}])])
    assert agent.get("/payments", fields=("amount",))["payments"] == [{"amount": 1}]
    assert len(agent.calls) == 2


def test_field_check_accepts_an_empty_list():
    agent = Scripted([http_reply(payments=[])])
    assert agent.get("/payments", fields=("amount",))["payments"] == []


def test_field_check_skips_replies_that_are_not_200():
    agent = Scripted(['HTTP 404\n{"detail": "not found"}'])
    assert agent.http("GET", "/stock/x", "warehouse", ok=(200, 404), fields=("on_hand",))[0] == 404
