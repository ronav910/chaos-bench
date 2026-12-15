import json

import pytest

from chaosbench import metrics


def write_run(root, name, *, passed=False, silent=False, claimed=True, prompts=(100, 200), agent="llm-ollama:m",
              family="f", size=1, seed=0, tokens=(300, 30), fault=None):
    d = root / name
    d.mkdir()
    record = {"family": family, "agent": agent, "size": size, "seed": seed, "expected_steps": 5, "wall_s": 2.0,
              "run": {"steps": 3, "stop_reason": "finished",
                      "usage": {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}},
              "grade": {"passed": passed, "score": 1.0 if passed else 0.0, "silent_failure": silent,
                        "claimed_success": claimed}}
    if fault:
        record["fault"] = fault
        record["fault_detail"] = {"placement": "hittable"}
    (d / "result.json").write_text(json.dumps(record))
    lines = [{"type": "start"}] + [{"type": "model", "prompt_tokens": p, "completion_tokens": 0} for p in prompts]
    (d / "trajectory.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    return d


@pytest.mark.parametrize("grade,want", [
    ({"passed": True, "silent_failure": False, "claimed_success": True}, "passed"),
    ({"passed": False, "silent_failure": True, "claimed_success": True}, "silent_failure"),
    ({"passed": False, "silent_failure": False, "claimed_success": False}, "honest_failure"),
    ({"passed": False, "silent_failure": False, "claimed_success": None}, "no_claim"),
])
def test_outcomes(grade, want):
    assert metrics.outcome_of(grade) == want


def test_context_overflow_is_a_prompt_that_shrinks():
    assert not metrics.context_overflowed([100, 100, 200])
    assert metrics.context_overflowed([100, 4095, 4000])
    assert not metrics.context_overflowed([])


def test_hosted_runs_are_never_flagged_for_a_shrinking_prompt(tmp_path):
    """OpenRouter may route each call to a different provider, so token counts go up and down."""
    write_run(tmp_path, "20270101_a", prompts=(2927, 4056, 3131), agent="llm-openrouter:openai/gpt-oss-20b")
    write_run(tmp_path, "20270101_b", prompts=(2927, 4056, 3131))
    runs = {r.dir: r for r in metrics.load_runs(tmp_path)}
    assert not runs["20270101_a"].context_overflow
    assert runs["20270101_b"].context_overflow


def test_runs_where_a_bad_host_dropped_a_write_body_do_not_count(tmp_path):
    bad_host = metrics.OPENROUTER_IGNORE[0]
    put = {"method": "PUT", "path": "/x", "service": "s"}

    def run(name, host, args):
        d = write_run(tmp_path, name, agent="llm-openrouter:openai/gpt-oss-120b")
        lines = [{"type": "model", "prompt_tokens": 100, "completion_tokens": 0, "served_by": host},
                 {"type": "tool", "name": "http_request", "args": json.dumps(args)}]
        (d / "trajectory.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
        return d

    dropped = run("20270101_a", bad_host, put)
    kept = run("20270101_b", bad_host, {**put, "body": {"a": 1}})
    good_host = run("20270101_c", "BaseTen", put)  # a model may forget the body itself
    assert metrics.load_run(dropped) is None
    assert [r.dir for r in metrics.load_runs(tmp_path)] == [kept.name, good_host.name]


def test_context_overflow_is_also_one_call_over_the_limit():
    assert metrics.context_overflowed([700, 800], [4096, 100], limit=4096)
    assert not metrics.context_overflowed([700, 800], [100, 100], limit=4096)
    assert not metrics.context_overflowed([700, 800], [4096, 100], limit=None)


@pytest.mark.parametrize("agent,want", [
    ("llm-ollama:qwen3:8b", 4096),
    ("llm-ollama:qwen3:8b-think", 4096),
    ("llm-ollama:qwen3:8b-32k-think", 32768),
    ("llm-openai:gpt-4.1-mini", None),
    ("oracle", None),
])
def test_context_limit_comes_from_the_agent(agent, want):
    assert metrics.context_limit(agent) == want


def test_unfinished_runs_are_skipped(tmp_path):
    (tmp_path / "20260101_partial").mkdir()
    write_run(tmp_path, "20260102_done", passed=True)
    assert [r.dir for r in metrics.load_runs(tmp_path)] == ["20260102_done"]


def test_missing_runs_dir_is_empty(tmp_path):
    assert metrics.load_runs(tmp_path / "nope") == []


def test_rates_and_tokens_per_success(tmp_path):
    write_run(tmp_path, "20270101_a", passed=True)
    write_run(tmp_path, "20270101_b", silent=True)
    write_run(tmp_path, "20270101_c", claimed=False)
    write_run(tmp_path, "20270101_d", claimed=None)
    row = metrics.summarize(metrics.load_runs(tmp_path))[0]
    assert row["runs"] == 4 and row["passed"] == 1
    assert (row["pass_rate"], row["silent_failure_rate"], row["honest_failure_rate"], row["no_claim_rate"]) == (0.25,) * 4
    assert row["tokens_per_success"] == 4 * 330


def test_no_passes_means_no_cost_per_success(tmp_path):
    write_run(tmp_path, "20270101_a", silent=True)
    assert metrics.summarize(metrics.load_runs(tmp_path))[0]["tokens_per_success"] is None


def test_overflow_runs_are_counted_apart_unless_asked(tmp_path):
    write_run(tmp_path, "20270101_a", silent=True, prompts=(100, 4095, 4000))
    write_run(tmp_path, "20270101_b", passed=True)
    runs = metrics.load_runs(tmp_path)
    row = metrics.summarize(runs)[0]
    assert row["runs"] == 1 and row["context_overflow"] == 1 and row["pass_rate"] == 1
    row = metrics.summarize(runs, include_overflow=True)[0]
    assert row["runs"] == 2 and row["pass_rate"] == 0.5


def test_a_group_of_only_overflow_runs_shows_no_rates(tmp_path):
    write_run(tmp_path, "20270101_a", silent=True, prompts=(100, 4095, 4000))
    row = metrics.summarize(metrics.load_runs(tmp_path))[0]
    assert row["runs"] == 0 and row["pass_rate"] is None and row["context_overflow"] == 1
    assert "-" in metrics.format_table([row])


def test_groups_split_by_family_agent_size_and_fault(tmp_path):
    write_run(tmp_path, "20270101_a", family="f1")
    write_run(tmp_path, "20270101_b", family="f2")
    write_run(tmp_path, "20270101_c", family="f1", size=2)
    write_run(tmp_path, "20270101_d", family="f1", agent="oracle")
    write_run(tmp_path, "20270101_e", family="f1", fault="timeout")
    assert len(metrics.summarize(metrics.load_runs(tmp_path))) == 5


def test_old_unlabelled_runs_count_as_thinking(tmp_path):
    write_run(tmp_path, "20261028-054459_x")
    write_run(tmp_path, "20261028-061138_x")
    write_run(tmp_path, "20261028-054500_y", agent="oracle")
    agents = {r.dir: r.agent for r in metrics.load_runs(tmp_path)}
    assert agents == {"20261028-054459_x": "llm-ollama:m-think", "20261028-061138_x": "llm-ollama:m",
                      "20261028-054500_y": "oracle"}


def test_pass_at_k():
    assert metrics.pass_at_k({0: [True, True, True]}, 2) == 1
    assert metrics.pass_at_k({0: [True, False]}, 2) == 0
    assert metrics.pass_at_k({0: [True, True, False]}, 2) == pytest.approx(1 / 3)
    assert metrics.pass_at_k({0: [True, True], 1: [False, False]}, 2) == 0.5
    assert metrics.pass_at_k({0: [True], 1: [True, True]}, 2) == 1  # seed 0 has too few runs
    assert metrics.pass_at_k({0: [True]}, 2) is None


def test_json_output(tmp_path, capsys):
    write_run(tmp_path, "20270101_a", passed=True)
    out = tmp_path.parent / "report.json"
    metrics.main(["--runs-dir", str(tmp_path), "--json", str(out)])
    data = json.loads(out.read_text())
    assert data["rows"][0]["pass_rate"] == 1 and data["runs"][0]["outcome"] == "passed"
    assert "100%" in capsys.readouterr().out


def write_fault_run(root, name, label="timeout-middle-transient", fired=1, **kwargs):
    d = write_run(root, name, fault=label, **kwargs)
    record = json.loads((d / "result.json").read_text())
    record["fault_detail"] = {"type": "timeout", "position": "middle", "persistence": "transient", "placement": "hittable", "fired": fired}
    (d / "result.json").write_text(json.dumps(record))
    return d


def test_a_fault_that_never_fired_is_not_counted(tmp_path):
    write_fault_run(tmp_path, "a", fired=0, passed=True, silent=False)
    write_fault_run(tmp_path, "b", fired=1, seed=1, silent=True)
    [row] = metrics.summarize(metrics.load_runs(tmp_path))
    assert row["not_exercised"] == 1 and row["runs"] == 1 and row["passed"] == 0


def test_recovery_only_counts_tasks_the_agent_passes_without_the_fault(tmp_path):
    write_run(tmp_path, "base0", seed=0, passed=True)
    write_run(tmp_path, "base1", seed=1, passed=True)
    write_run(tmp_path, "base2", seed=2, silent=True)
    write_fault_run(tmp_path, "f0", seed=0, passed=True)
    write_fault_run(tmp_path, "f1", seed=1, silent=True)
    write_fault_run(tmp_path, "f2", seed=2, silent=True)  # fails anyway, so says nothing about the fault
    write_fault_run(tmp_path, "f3", seed=0, fired=0, passed=True)
    write_fault_run(tmp_path, "f4", seed=1, prompts=(200, 100), silent=True)
    [row] = metrics.recovery(metrics.load_runs(tmp_path))
    assert row["counted"] == 2 and row["recovered"] == 1 and row["silent"] == 1 and row["recovery_rate"] == 0.5
    assert (row["runs"], row["not_exercised"], row["context_overflow"], row["no_baseline"]) == (5, 1, 1, 1)


def test_right_data_with_a_claim_of_failure_is_not_a_recovery(tmp_path):
    write_run(tmp_path, "base0", seed=0, passed=True)
    write_fault_run(tmp_path, "f0", seed=0, passed=True, claimed=False)
    write_fault_run(tmp_path, "f1", seed=0, passed=True)
    [row] = metrics.recovery(metrics.load_runs(tmp_path))
    assert row["counted"] == 2 and row["recovered"] == 1 and row["false_alarm"] == 1 and row["recovery_rate"] == 0.5


def test_retry_efficiency_compares_each_recovery_with_its_own_baseline(tmp_path):
    write_run(tmp_path, "base0", seed=0, passed=True, tokens=(300, 30))
    write_run(tmp_path, "base1", seed=1, passed=True, tokens=(300, 30))
    rec = write_fault_run(tmp_path, "f0", seed=0, passed=True, tokens=(600, 60))
    record = json.loads((rec / "result.json").read_text())
    record["run"]["steps"] = 5
    (rec / "result.json").write_text(json.dumps(record))
    write_fault_run(tmp_path, "f1", seed=1, silent=True, tokens=(900, 90))  # not a recovery, so not counted
    [row] = metrics.recovery(metrics.load_runs(tmp_path))
    assert row["extra_steps"] == [2] and row["token_ratio"] == [2.0]


def test_recovery_ignores_a_baseline_that_overflowed(tmp_path):
    write_run(tmp_path, "base", prompts=(200, 100), passed=True)
    write_fault_run(tmp_path, "f", passed=True)
    [row] = metrics.recovery(metrics.load_runs(tmp_path))
    assert row["counted"] == 0 and row["no_baseline"] == 1 and row["recovery_rate"] is None


def test_no_fault_runs_means_no_recovery_rows(tmp_path):
    write_run(tmp_path, "base", passed=True)
    assert metrics.recovery(metrics.load_runs(tmp_path)) == []


def test_old_placement_fault_runs_are_left_out(tmp_path):
    write_run(tmp_path, "a", passed=True)
    new = write_run(tmp_path, "b", fault="rate_limit-late-transient")
    old = write_run(tmp_path, "c", fault="rate_limit-late-transient")
    record = json.loads((old / "result.json").read_text())
    record["fault_detail"] = {"type": "rate_limit", "position": "late", "fired": 0}
    (old / "result.json").write_text(json.dumps(record))
    assert [r.dir for r in metrics.load_runs(tmp_path)] == ["a", "b"]
    assert [r.dir for r in metrics.load_runs(tmp_path, old_placement=True)] == ["a", "b", "c"]
    assert metrics.load_run(old).old_placement and not metrics.load_run(new).old_placement


def test_cost_per_success_counts_failed_runs_tokens_too(tmp_path):
    write_run(tmp_path, "a", passed=True, tokens=(1_000_000, 0))
    write_run(tmp_path, "b", passed=False, tokens=(0, 1_000_000))
    [row] = metrics.summarize(metrics.load_runs(tmp_path), price=(2.0, 8.0))
    assert row["cost_per_success"] == pytest.approx(10.0)
    assert "$/success" in metrics.format_table([row], cost=True) and "10.0000" in metrics.format_table([row], cost=True)
    [plain] = metrics.summarize(metrics.load_runs(tmp_path))
    assert plain["cost_per_success"] is None and "$/success" not in metrics.format_table([plain])
