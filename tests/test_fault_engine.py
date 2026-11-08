"""The fault engine core, with no network or database."""

import json

import pytest

from chaosbench.faults import Call, FaultEngine, FaultSpec, load_specs
from chaosbench.faults.engine import FORWARD_THEN_FAIL, FORWARD_THEN_MUTATE, RESPOND


def call(path="/items/1", method="GET", service="api", channel="http"):
    return Call(service=service, method=method, path=path, channel=channel)


def spec(**kw):
    return FaultSpec(**{"id": "f", "type": "rate_limit", "at_call": 1, **kw})


def fired(engine, *calls):
    return [engine.decide(c) is not None for c in calls]


# ---------- triggers ----------
@pytest.mark.parametrize("position,expected", [("early", 15), ("middle", 50), ("late", 85)])
def test_position_scales_with_expected_calls(position, expected):
    engine = FaultEngine([spec(at_call=None, position=position)], expected_calls=100)
    hits = [i + 1 for i in range(100) if engine.decide(call(f"/items/{i}"))]
    assert hits == [expected]


def test_position_fires_on_first_matching_call_after_trigger():
    engine = FaultEngine([spec(at_call=2, path="/target*")])
    assert fired(engine, call("/other"), call("/other"), call("/other"), call("/target")) == [False, False, False, True]


def test_position_counts_only_calls_the_fault_can_hit():
    # Reads first, writes last, as in a short task: a late read fault lands on the last read.
    engine = FaultEngine([spec(at_call=None, position="late", type="schema_drift")], expected_calls={"reads": 3, "writes": 2})
    calls = [call(method="GET"), call(method="GET"), call(method="GET"), call(method="PUT"), call(method="PUT")]
    assert fired(engine, *calls) == [False, False, True, False, False]


def test_write_fault_position_counts_writes():
    engine = FaultEngine([spec(at_call=None, position="early", type="partial_write")], expected_calls={"reads": 9, "writes": 2})
    assert fired(engine, call(method="GET"), call(method="GET"), call(method="PUT"), call(method="PUT")) == [False, False, True, False]


def test_any_call_fault_counts_reads_and_writes():
    engine = FaultEngine([spec(at_call=None, position="late")], expected_calls={"reads": 2, "writes": 2})
    assert fired(engine, call(method="GET"), call(method="GET"), call(method="PUT"), call(method="PUT")) == [False, False, True, False]


def test_no_expected_calls_of_that_kind_fires_on_the_first():
    engine = FaultEngine([spec(at_call=None, position="late", type="partial_write")], expected_calls={"reads": 4, "writes": 0})
    assert fired(engine, call(method="GET"), call(method="PUT")) == [False, True]


def test_at_call_still_counts_every_call():
    engine = FaultEngine([spec(at_call=3, type="schema_drift")])
    assert fired(engine, call(method="PUT"), call(method="PUT"), call(method="GET")) == [False, False, True]


@pytest.mark.parametrize("bad", [0, -1, True, "5", {"reads": -1}, {"reads": 1, "other": 2}, {"writes": 1.5}])
def test_expected_calls_must_be_a_count_or_reads_and_writes(bad):
    with pytest.raises(ValueError, match="expected_calls"):
        FaultEngine([spec(at_call=None, position="early")], expected_calls=bad)


def test_position_requires_expected_calls():
    with pytest.raises(ValueError, match="expected_calls"):
        FaultEngine([spec(at_call=None, position="early")])


def test_rate_schedule_is_seeded_and_repeatable():
    def run(seed):
        engine = FaultEngine([spec(at_call=None, rate=0.3)], seed=seed)
        return fired(engine, *[call(f"/items/{i}") for i in range(200)])

    assert run(1) == run(1)
    assert run(1) != run(2)
    assert 30 < sum(run(1)) < 90


# ---------- persistence and scope ----------
def test_transient_clears_so_a_retry_works():
    engine = FaultEngine([spec()])
    assert fired(engine, call(), call(), call()) == [True, False, False]


def test_transient_duration_hits_that_many_attempts():
    engine = FaultEngine([spec(duration=3)])
    assert fired(engine, call(), call(), call(), call()) == [True, True, True, False]


def test_permanent_resource_scope_sticks_to_that_resource_only():
    engine = FaultEngine([spec(persistence="permanent")])
    assert fired(engine, call("/a"), call("/a"), call("/b"), call("/a")) == [True, True, False, True]


def test_permanent_route_scope_hits_everything_after():
    engine = FaultEngine([spec(persistence="permanent", scope="route", at_call=2)])
    assert fired(engine, call("/a"), call("/b"), call("/c"), call("/d")) == [False, True, True, True]


def test_transient_route_scope_clears():
    engine = FaultEngine([spec(scope="route", duration=2)])
    assert fired(engine, call("/a"), call("/b"), call("/c")) == [True, True, False]


def test_rate_does_not_refire_on_a_cleared_resource():
    engine = FaultEngine([spec(at_call=None, rate=1.0)])
    assert fired(engine, call("/a"), call("/a"), call("/b")) == [True, False, True]


# ---------- matching ----------
def test_read_faults_skip_writes_and_write_faults_skip_reads():
    read = FaultEngine([spec(type="schema_drift")])
    assert read.decide(call(method="PUT")) is None
    write = FaultEngine([spec(type="partial_write")])
    assert write.decide(call(method="GET")) is None
    assert write.decide(call(method="PUT")).action == FORWARD_THEN_FAIL


def test_service_channel_and_method_filters():
    engine = FaultEngine([spec(service="crm", channel="sql", methods=["write"])])
    assert engine.decide(call(service="other", method="WRITE", channel="sql")) is None
    assert engine.decide(call(service="crm", method="WRITE", channel="http")) is None
    assert engine.decide(call(service="crm", method="READ", channel="sql")) is None
    assert engine.decide(call(service="crm", method="WRITE", channel="sql")) is not None


def test_path_glob_sees_query_string():
    engine = FaultEngine([spec(path="/payments?invoice_id=*")])
    assert engine.decide(call("/refunds")) is None
    assert engine.decide(call("/payments?invoice_id=7")) is not None


def test_one_injection_per_call_and_later_spec_stays_armed():
    engine = FaultEngine([spec(id="a"), spec(id="b")])
    assert engine.decide(call("/x")).spec_id == "a"
    assert engine.decide(call("/y")).spec_id == "b"


# ---------- what each fault does ----------
def test_timeout_and_rate_limit_respond_without_forwarding():
    timeout = FaultEngine([spec(type="timeout", params={"delay_s": 2})]).decide(call())
    assert (timeout.action, timeout.status, timeout.delay_s) == (RESPOND, 504, 2.0)
    limited = FaultEngine([spec(params={"retry_after_s": 7})]).decide(call())
    assert (limited.action, limited.status, limited.headers["Retry-After"]) == (RESPOND, 429, "7")


def mutate(fault, payload, c=None, **params):
    engine = FaultEngine([spec(type=fault, params=params)])
    c = c or call()
    injection = engine.decide(c)
    assert injection.action == FORWARD_THEN_MUTATE
    return engine, c, engine.on_response(c, injection, payload)


def test_schema_drift_renames_everywhere():
    payload = {"items": [{"amount_cents": 1}, {"amount_cents": 2}]}
    _, _, out = mutate("schema_drift", payload, rename={"amount_cents": "amount"})
    assert out == {"items": [{"amount": 1}, {"amount": 2}]}
    assert "amount_cents" in payload["items"][0]


def test_schema_drift_default_leaves_identifiers_alone():
    _, _, out = mutate("schema_drift", {"id": 1, "version": 2, "value": "x"})
    assert out == {"id": 1, "version": 2, "value_v2": "x"}


def test_wrong_values_changes_exactly_one_number_and_not_ids():
    payload = {"id": 5, "invoice_id": 9, "version": 1, "payments": [{"amount_cents": 1000}], "note": "x", "ok": True}
    _, _, out = mutate("silently_wrong_values", payload)
    assert out == {**payload, "payments": [{"amount_cents": 1100}]}
    assert payload["payments"][0]["amount_cents"] == 1000


def test_wrong_values_respects_fields():
    _, _, out = mutate("silently_wrong_values", {"a": 10, "b": 20}, fields=["b"])
    assert out == {"a": 10, "b": 22}


def test_stale_serves_earlier_copy_when_resource_changed():
    engine = FaultEngine([spec(type="stale_data", at_call=2)])
    first = call()
    engine.on_response(first, engine.decide(first), {"available": 5})
    second = call()
    assert engine.on_response(second, engine.decide(second), {"available": 9}) == {"available": 5}


def test_stale_hides_newest_entry_on_a_first_read():
    _, _, out = mutate("stale_data", {"invoice_id": 1, "payments": [{"a": 1}, {"a": 2}]})
    assert out == {"invoice_id": 1, "payments": [{"a": 1}]}


# ---------- a fault that changes nothing does not count ----------
@pytest.mark.parametrize("fault", ["silently_wrong_values", "stale_data"])
def test_ineffective_fault_stays_armed_for_next_call(fault):
    engine = FaultEngine([spec(type=fault)])
    empty = call("/empty")
    assert engine.on_response(empty, engine.decide(empty), {"note": "x", "payments": []}) == {"note": "x", "payments": []}
    assert engine.summary()["f"]["fired"] == 0
    assert engine.summary()["f"]["ineffective"] == 1

    real = call("/real")
    out = engine.on_response(real, engine.decide(real), {"payments": [{"amount": 100}, {"amount": 200}]})
    assert out != {"payments": [{"amount": 100}, {"amount": 200}]}
    assert engine.summary()["f"]["fired"] == 1
    assert [e.effective for e in engine.events] == [False, True]


def test_ineffective_retry_of_transient_fault_gives_the_attempt_back():
    engine = FaultEngine([spec(type="silently_wrong_values", duration=2)])
    c1 = call()
    engine.on_response(c1, engine.decide(c1), {"n": 10})
    c2 = call()
    engine.on_response(c2, engine.decide(c2), {"s": "no numbers"})
    c3 = call()
    assert engine.on_response(c3, engine.decide(c3), {"n": 10}) != {"n": 10}
    assert engine.summary()["f"]["fired"] == 2
    c4 = call()
    assert engine.decide(c4) is None


def test_uninjected_reply_passes_through_untouched():
    engine = FaultEngine([spec(type="stale_data", at_call=99)])
    c = call()
    payload = {"a": 1}
    assert engine.on_response(c, engine.decide(c), payload) is payload


# ---------- logging ----------
def test_log_records_each_injection_with_what_the_agent_saw(tmp_path):
    log = tmp_path / "faults.jsonl"
    engine = FaultEngine([spec(type="silently_wrong_values", id="wrong"), spec(id="limit", at_call=2)], log_path=log)
    c1 = call("/a")
    engine.on_response(c1, engine.decide(c1), {"n": 100})
    engine.decide(call("/b"))
    engine.close()
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["spec_id"] for r in rows] == ["wrong", "limit"]
    assert rows[0]["original"] == {"n": 100} and rows[0]["delivered"] == {"n": 110}
    assert rows[0]["call_index"] == 1 and rows[1]["call_index"] == 2
    assert rows[1]["delivered"]["error"] == "rate limit exceeded"


def test_summary_shows_a_fault_that_never_fired():
    engine = FaultEngine([spec(at_call=50)])
    engine.decide(call())
    assert engine.summary() == {"f": {"type": "rate_limit", "persistence": "transient", "fired": 0, "ineffective": 0}}


# ---------- config validation ----------
@pytest.mark.parametrize("entry,message", [
    ({"type": "nope", "at_call": 1}, "unknown type"),
    ({"type": "timeout"}, "exactly one"),
    ({"type": "timeout", "at_call": 1, "rate": 0.5}, "exactly one"),
    ({"type": "timeout", "position": "soon"}, "position must be"),
    ({"type": "timeout", "rate": 1.5}, "rate must be"),
    ({"type": "timeout", "at_call": 0}, "at_call must be"),
    ({"type": "timeout", "at_call": 1, "persistence": "forever"}, "persistence must be"),
    ({"type": "timeout", "at_call": 1, "scope": "global"}, "scope must be"),
    ({"type": "timeout", "at_call": 1, "duration": 0}, "duration must be"),
    ({"type": "schema_drift", "at_call": 1, "methods": ["POST"]}, "can never hit"),
    ({"type": "timeout", "at_call": 1, "typo_field": 1}, "typo_field"),
])
def test_bad_config_gives_a_clear_error(entry, message):
    with pytest.raises(ValueError, match=message):
        load_specs([entry])


def test_load_specs_assigns_ids_and_rejects_duplicates():
    assert [s.id for s in load_specs([{"type": "timeout", "at_call": 1}, {"type": "rate_limit", "rate": 0.1}])] == ["fault-1", "fault-2"]
    with pytest.raises(ValueError, match="unique"):
        load_specs([{"id": "x", "type": "timeout", "at_call": 1}, {"id": "x", "type": "timeout", "at_call": 2}])
