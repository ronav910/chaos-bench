import json
import time
from types import SimpleNamespace

import pytest
from test_metrics import write_run

from chaosbench import plan
from chaosbench.harness.faulty import FaultPlan
from chaosbench.metrics import load_runs

AGENT = "llm-ollama:m-think"


class Bench:
    """Stands in for run_one: writes a real run to disk, or raises, as each job says."""

    def __init__(self, monkeypatch, root, passes=(), raises=None, slept=None):
        self.root, self.passes, self.raises, self.calls, self.expected = root, passes, raises, [], []
        monkeypatch.setattr(plan, "run_one", self.run_one)
        monkeypatch.setattr(plan, "wait_for_sandbox", lambda timeout_s: None)
        # Seconds the computer slept during each call, by call number.
        monkeypatch.setattr(plan, "slept_since", lambda start: (slept or {}).get(len(self.calls), 0))

    def run_one(self, family, agent, size, seed, max_steps, runs_dir, fault, expected_calls=None):
        label = fault.label if fault else "none"
        self.calls.append((family.name, seed, label))
        self.expected.append(expected_calls)
        if self.raises and len(self.calls) in self.raises:
            raise self.raises[len(self.calls)]
        name = f"{len(self.calls):04}_{family.name}_{seed}_{label}"
        d = write_run(self.root, name, agent=agent.name, family=family.name, size=size, seed=seed, fault=fault.label if fault else None,
                      passed=(family.name, seed) in self.passes, claimed=True)
        return {"dir": str(d)}


AGENT_OBJ = SimpleNamespace(name=AGENT)
FAMILY = "invoice_reconciliation"


def jobs(seeds=(0, 1), faults=("rate_limit",), positions=("middle",), families=(FAMILY,)):
    return plan.build_jobs(list(families), [5], list(seeds), tuple(faults), tuple(positions), ("transient",))


def test_baselines_run_before_any_fault():
    labels = [j.label for j in jobs()]
    assert labels == ["none", "none", "rate_limit-middle-transient", "rate_limit-middle-transient"]


def test_size_comes_from_the_length():
    job = jobs(faults=())[0]
    assert job.size == plan.FAMILIES[FAMILY]().size_for_steps(5)


def test_every_combination_is_in_the_plan():
    built = plan.build_jobs([FAMILY, "config_rollout"], [5, 15], [0, 1], ("rate_limit", "timeout"), ("early", "late"), ("transient", "permanent"))
    assert len(built) == 2 * 2 * 2 + 2 * 2 * 2 * (2 * 2 * 2)
    assert len({(j.family, j.length, j.seed, j.label) for j in built}) == len(built)


def test_faults_only_run_where_the_baseline_passed(tmp_path, monkeypatch, capsys):
    bench = Bench(monkeypatch, tmp_path, passes={(FAMILY, 0)})
    assert plan.run_plan(jobs(), AGENT_OBJ, tmp_path, False) == 0
    assert bench.calls == [(FAMILY, 0, "none"), (FAMILY, 1, "none"), (FAMILY, 0, "rate_limit-middle-transient")]
    assert "seed 1 rate_limit-middle-transient: skipped" in capsys.readouterr().out


def test_fault_runs_get_the_baselines_reads_and_writes(tmp_path, monkeypatch):
    bench = Bench(monkeypatch, tmp_path, passes={(FAMILY, 0)})
    monkeypatch.setattr(plan, "count_calls", lambda path: {"reads": 3, "writes": 1, "from": path.parent.name})
    plan.run_plan(jobs(seeds=(0,)), AGENT_OBJ, tmp_path, False)
    assert bench.expected == [None, {"reads": 3, "writes": 1, "from": f"0001_{FAMILY}_0_none"}]


def test_old_placement_fault_runs_are_run_again(tmp_path, monkeypatch):
    bench = Bench(monkeypatch, tmp_path, passes={(FAMILY, 0)})
    plan.run_plan(jobs(seeds=(0,)), AGENT_OBJ, tmp_path, False)
    [fault_dir] = [d for d in tmp_path.iterdir() if d.name.endswith("transient")]
    record = json.loads((fault_dir / "result.json").read_text())
    del record["fault_detail"]["placement"]
    (fault_dir / "result.json").write_text(json.dumps(record))
    plan.run_plan(jobs(seeds=(0,)), AGENT_OBJ, tmp_path, False)
    assert [c[2] for c in bench.calls] == ["none", "rate_limit-middle-transient", "rate_limit-middle-transient"]


def test_all_faults_runs_them_anyway(tmp_path, monkeypatch):
    bench = Bench(monkeypatch, tmp_path)
    plan.run_plan(jobs(), AGENT_OBJ, tmp_path, True)
    assert len(bench.calls) == 4


def test_running_again_only_does_what_is_left(tmp_path, monkeypatch):
    passes = {(FAMILY, 0), (FAMILY, 1)}
    Bench(monkeypatch, tmp_path, passes=passes, raises={3: KeyboardInterrupt()})
    with pytest.raises(SystemExit) as stopped:
        plan.run_plan(jobs(), AGENT_OBJ, tmp_path, False)
    assert stopped.value.code == 130
    bench = Bench(monkeypatch, tmp_path, passes=passes)
    plan.run_plan(jobs(), AGENT_OBJ, tmp_path, False)
    assert bench.calls == [(FAMILY, 0, "rate_limit-middle-transient"), (FAMILY, 1, "rate_limit-middle-transient")]


def test_an_unfinished_run_is_done_again(tmp_path, monkeypatch):
    (tmp_path / "0000_unfinished").mkdir()
    bench = Bench(monkeypatch, tmp_path)
    plan.run_plan(jobs(seeds=(0,), faults=()), AGENT_OBJ, tmp_path, False)
    assert len(bench.calls) == 1


def test_another_agents_runs_dont_count_as_done(tmp_path, monkeypatch):
    size = jobs(seeds=(0,), faults=())[0].size
    write_run(tmp_path, "old", agent="llm-ollama:other", family=FAMILY, size=size, seed=0, passed=True)
    bench = Bench(monkeypatch, tmp_path)
    plan.run_plan(jobs(seeds=(0,), faults=()), AGENT_OBJ, tmp_path, False)
    assert len(bench.calls) == 1


def test_a_baseline_over_the_context_limit_doesnt_count_as_passing(tmp_path, monkeypatch):
    job = jobs(seeds=(0,), faults=())[0]
    write_run(tmp_path, "shrunk", agent=AGENT, family=FAMILY, size=job.size, seed=0, passed=True, prompts=(200, 100))
    bench = Bench(monkeypatch, tmp_path)
    plan.run_plan(jobs(seeds=(0,)), AGENT_OBJ, tmp_path, False)
    assert bench.calls == []


def test_one_error_doesnt_stop_the_plan(tmp_path, monkeypatch, capsys):
    bench = Bench(monkeypatch, tmp_path, raises={1: RuntimeError("boom")})
    assert plan.run_plan(jobs(faults=()), AGENT_OBJ, tmp_path, False) == 1
    assert len(bench.calls) == 2 and "ERROR RuntimeError: boom" in capsys.readouterr().out


def test_errors_in_a_row_stop_the_plan(tmp_path, monkeypatch, capsys):
    bench = Bench(monkeypatch, tmp_path, raises={i: OSError("no model") for i in range(1, 9)})
    many = jobs(seeds=range(6), faults=())
    assert plan.run_plan(many, AGENT_OBJ, tmp_path, False) == 3
    assert len(bench.calls) == 3 and "3 errors in a row" in capsys.readouterr().out


def test_description_counts_each_kind_of_job(tmp_path):
    size = jobs(faults=())[0].size
    write_run(tmp_path, "a", agent=AGENT, family=FAMILY, size=size, seed=0, passed=True)
    write_run(tmp_path, "b", agent=AGENT, family=FAMILY, size=size, seed=1, passed=False)
    runs = load_runs(tmp_path)
    text = plan.describe(jobs(), plan.finished(runs, AGENT), runs, AGENT, False)
    assert "4 runs in this plan: 2 already done, 1 to run, 1 skipped" in text and "0 depend" in text
    assert "About 2 s" in text


def test_description_marks_faults_that_wait_on_a_baseline(tmp_path):
    text = plan.describe(jobs(), {}, [], AGENT, False)
    assert "2 to run" in text and "2 depend on baselines" in text and "no time estimate" in text


def test_time_estimate_uses_the_same_model_at_another_context_size(tmp_path):
    write_run(tmp_path, "a", agent="llm-ollama:m-32k-think", family=FAMILY)
    write_run(tmp_path, "b", agent="llm-ollama:m-think", family=FAMILY)
    write_run(tmp_path, "c", agent="llm-ollama:other-think", family=FAMILY)
    runs = load_runs(tmp_path)
    job = jobs(faults=())[0]
    assert plan.typical_seconds(runs, "llm-ollama:m-32k-think", job) == 2.0
    assert plan.typical_seconds(runs, "llm-ollama:nothing", job) is None


def test_dry_run_starts_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(plan, "wait_for_sandbox", lambda: pytest.fail("touched the sandbox"))
    monkeypatch.setattr(plan, "run_one", lambda *a: pytest.fail("ran something"))
    plan.main(["quick", "--agent", "oracle", "--dry-run", "--runs-dir", str(tmp_path)])
    assert "80 runs in this plan" in capsys.readouterr().out


def test_flags_replace_the_plans_choices(tmp_path, monkeypatch, capsys):
    plan.main(["full", "--agent", "oracle", "--dry-run", "--family", FAMILY, "--steps", "5", "--seeds", "0", "--fault", "timeout",
               "--position", "early", "--persistence", "permanent", "--runs-dir", str(tmp_path)])
    assert "2 runs in this plan" in capsys.readouterr().out


def test_fault_label_matches_what_runs_record():
    assert plan.Job(FAMILY, 5, 1, 0, FaultPlan("timeout", "late", "permanent")).label == "timeout-late-permanent"


def test_a_run_during_sleep_is_done_again_and_not_counted(tmp_path, monkeypatch, capsys):
    bench = Bench(monkeypatch, tmp_path, passes={(FAMILY, 0)}, slept={1: 3600})
    assert plan.run_plan(jobs(seeds=(0,), faults=()), AGENT_OBJ, tmp_path, False) == 0
    assert len(bench.calls) == 2 and "slept for 1.0 h" in capsys.readouterr().out
    assert [r.dir for r in load_runs(tmp_path)] == ["0002_invoice_reconciliation_0_none"]
    assert (tmp_path / "0001_invoice_reconciliation_0_none" / "result-slept.json").exists()


def test_an_error_during_sleep_is_done_again_not_counted_as_an_error(tmp_path, monkeypatch, capsys):
    bench = Bench(monkeypatch, tmp_path, raises={1: OSError("connection refused")}, slept={1: 600})
    assert plan.run_plan(jobs(seeds=(0,), faults=()), AGENT_OBJ, tmp_path, False) == 0
    assert len(bench.calls) == 2 and "ERROR" not in capsys.readouterr().out


def test_a_short_pause_still_counts(tmp_path, monkeypatch):
    bench = Bench(monkeypatch, tmp_path, slept={1: 5})
    plan.run_plan(jobs(seeds=(0,), faults=()), AGENT_OBJ, tmp_path, False)
    assert len(bench.calls) == 1 and len(load_runs(tmp_path)) == 1


def test_awake_time_doesnt_count_as_sleep():
    start = plan.clocks()
    time.sleep(0.2)
    assert abs(plan.slept_since(start)) < 0.1


def test_a_slow_sandbox_is_waited_for_not_given_up_on(monkeypatch, capsys):
    tries = []

    def wait(timeout_s):
        tries.append(timeout_s)
        if len(tries) < 3:
            raise SystemExit("sandbox not reachable (paused).")
    monkeypatch.setattr(plan, "wait_for_sandbox", wait)
    plan.sandbox_ready("[1/2] x")
    assert len(tries) == 3
    assert capsys.readouterr().out.count("Still waiting.") == 2
