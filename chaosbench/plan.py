"""Run a whole test plan, and pick up where it stopped if you run it again.

    python -m chaosbench.plan quick --model ollama:qwen3:8b-32k --thinking --dry-run
    caffeinate -i python -m chaosbench.plan quick --model ollama:qwen3:8b-32k --thinking

Baselines run first. A fault run only counts on a task the agent passes with no fault, so fault runs
on any other task are skipped unless you pass --all-faults. A fault's position (early, middle, late)
counts the calls it can hit, sized from the reads and writes the agent made in its baseline run. A run during which the computer slept is
done again, since sleep pauses the sandbox and its errors aren't the agent's.
"""

from __future__ import annotations

import argparse
import itertools
import re
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import config
from .faults.engine import FAULT_OPS, POSITIONS
from .harness.faulty import FaultPlan, count_calls
from .metrics import Run, load_run, load_runs
from .run import build_agent, run_one, wait_for_sandbox
from .tasks import FAMILIES

ALL_FAULTS = tuple(sorted(FAULT_OPS))
ALL_POSITIONS = ("early", "middle", "late")
MAX_ERRORS_IN_A_ROW = 3
SANDBOX_WAIT_S = 600  # after the computer wakes, the sandbox can take a while to answer again
SLEEP_GRACE_S = 60
PLANS = {
    "baseline": {"lengths": [5, 15], "faults": (), "seeds": [0, 1], "help": "no faults, about 5 and 15 steps"},
    "quick": {"lengths": [5], "faults": ("rate_limit", "schema_drift", "partial_write"), "positions": ALL_POSITIONS,
              "persistence": ("transient",), "seeds": [0, 1], "help": "three faults that clear on retry, about 5 steps"},
    "full": {"lengths": [5, 15], "faults": ALL_FAULTS, "positions": ALL_POSITIONS, "persistence": ("transient", "permanent"),
             "seeds": [0, 1], "help": "every fault, position and persistence, about 5 and 15 steps"},
    "long": {"lengths": [80, 150], "faults": ("rate_limit", "partial_write"), "positions": ("middle",),
             "persistence": ("transient",), "seeds": [0], "help": "a sample of faults on tasks of 80 and 150 steps"},
}


@dataclass(frozen=True)
class Job:
    family: str
    length: int
    size: int
    seed: int
    fault: Optional[FaultPlan] = None

    @property
    def label(self) -> str:
        return self.fault.label if self.fault else "none"

    def key(self) -> tuple:
        return (self.family, self.size, self.seed, self.label)


def build_jobs(families: list[str], lengths: list[int], seeds: list[int], faults: tuple, positions: tuple, persistence: tuple) -> list[Job]:
    """Baselines first, since whether a fault run is worth doing depends on them. Then shortest tasks first."""
    tasks = [(f, length, FAMILIES[f]().size_for_steps(length), seed) for length, f, seed in itertools.product(lengths, families, seeds)]
    plans = [FaultPlan(*combo) for combo in itertools.product(faults, positions, persistence)]
    return [Job(*t) for t in tasks] + [Job(*t, plan) for t in tasks for plan in plans]


def finished(runs: list[Run], agent: str) -> dict[tuple, Run]:
    return {(r.family, r.size, r.seed, r.fault): r for r in runs if r.agent == agent}


def passes_baseline(done: dict[tuple, Run], job: Job) -> bool:
    baseline = done.get((job.family, job.size, job.seed, "none"))
    return baseline is not None and baseline.outcome == "passed" and not baseline.context_overflow


def typical_seconds(runs: list[Run], agent: str, job: Job) -> Optional[float]:
    """The median time of this model's earlier runs at about this length, at any context size."""
    same_model = lambda name: re.sub(r"-\d+k", "", name) == re.sub(r"-\d+k", "", agent)
    times = [r.wall_s for r in runs if same_model(r.agent) and abs(r.expected_steps - job.length) <= job.length * .4]
    return statistics.median(times) if times else None


def clock(seconds: float) -> str:
    if seconds < 60:
        return f"{max(1, round(seconds))} s"
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{round(seconds / 60)} min"


def describe(jobs: list[Job], done: dict[tuple, Run], runs: list[Run], agent: str, all_faults: bool) -> str:
    todo = [j for j in jobs if j.key() not in done]
    # Baselines still to run could go either way, so these fault runs may yet happen.
    maybe = [j for j in todo if j.fault and not all_faults and (j.family, j.size, j.seed, "none") not in done]
    skipped = [j for j in todo if j.fault and not all_faults and j not in maybe and not passes_baseline(done, j)]
    certain = [j for j in todo if j not in maybe and j not in skipped]
    lines = [f"{len(jobs)} runs in this plan: {len(jobs) - len(todo)} already done, {len(certain)} to run, "
             f"{len(skipped)} skipped because the baseline didn't pass, {len(maybe)} depend on baselines not run yet."]
    times = [typical_seconds(runs, agent, j) for j in certain]
    known, unknown = [t for t in times if t is not None], times.count(None)
    extra = sum(t or 0 for t in (typical_seconds(runs, agent, j) for j in maybe))
    if known:
        lines.append(f"About {clock(sum(known))} from this model's earlier runs" + (f", up to {clock(sum(known) + extra)} if every baseline passes" if extra else "")
                     + (f". {unknown} have no earlier run to go by." if unknown else "."))
    elif certain:
        lines.append("No earlier runs at these lengths, so no time estimate.")
    return "\n".join(lines)


def clocks() -> tuple[float, float]:
    """Wall time and awake time. The wall clock keeps going while the computer sleeps; the awake one stops."""
    awake = time.clock_gettime(time.CLOCK_UPTIME_RAW) if hasattr(time, "CLOCK_UPTIME_RAW") else time.monotonic()
    return time.time(), awake


def slept_since(start: tuple[float, float]) -> float:
    wall, awake = clocks()
    return (wall - start[0]) - (awake - start[1])


def sandbox_ready(where: str) -> None:
    """Wait for the sandbox, for as long as it takes. After a sleep the sandbox may stay paused through
    many short dark wakes, so giving up would stop a whole night's plan; Ctrl+C still stops it."""
    while True:
        try:
            wait_for_sandbox(SANDBOX_WAIT_S)
            return
        except SystemExit as e:
            print(f"{where}: {e} Still waiting.", flush=True)


def run_awake(job: Job, agent, max_steps: Optional[int], runs_dir: Path, where: str,
              expected_calls: Optional[dict] = None) -> dict:
    """run_one, done again if the computer slept during it. Sleep pauses the sandbox, so calls fail in ways
    that have nothing to do with the agent. A redone run keeps its folder, with result.json renamed so nothing counts it."""
    while True:
        sandbox_ready(where)
        start = clocks()
        try:
            record = run_one(FAMILIES[job.family](), agent, job.size, job.seed, max_steps, runs_dir, job.fault, expected_calls)
        except Exception:
            if slept_since(start) < SLEEP_GRACE_S:
                raise
            record = None
        slept = slept_since(start)
        if slept < SLEEP_GRACE_S:
            return record
        if record:
            result = Path(record["dir"]) / "result.json"
            result.rename(result.with_name("result-slept.json"))
        print(f"{where}: the computer slept for {clock(slept)} during this run, so it doesn't count. Running it again.", flush=True)


def run_plan(jobs: list[Job], agent, runs_dir: Path, all_faults: bool, max_steps: Optional[int] = None) -> int:
    """Returns how many runs failed with an error. Each finished run is on disk, so stopping loses only the current one."""
    runs = load_runs(runs_dir)
    done = finished(runs, agent.name)
    errors = in_a_row = ran = 0
    for number, job in enumerate(jobs, 1):
        if job.key() in done:
            continue
        where = f"[{number}/{len(jobs)}] {job.family} ~{job.length} steps seed {job.seed} {job.label}"
        if job.fault and not all_faults and not passes_baseline(done, job):
            print(f"{where}: skipped, baseline didn't pass", flush=True)
            continue
        baseline = done.get((job.family, job.size, job.seed, "none"))
        expected = count_calls(runs_dir / baseline.dir / "trajectory.jsonl") if job.fault and baseline else None
        try:
            record = run_awake(job, agent, max_steps, runs_dir, where, expected)
        except KeyboardInterrupt:
            print(f"\nStopped during: {where}. Run the same command again to carry on.")
            raise SystemExit(130)
        except Exception as e:  # a bad run shouldn't lose the rest of the night
            errors, in_a_row = errors + 1, in_a_row + 1
            print(f"{where}: ERROR {type(e).__name__}: {e}", flush=True)
            if in_a_row >= MAX_ERRORS_IN_A_ROW:
                print(f"Stopping after {in_a_row} errors in a row. Fix the cause, then run the same command again.")
                break
            continue
        in_a_row = 0
        ran += 1
        run = load_run(Path(record["dir"]))
        if run is None:
            continue
        done[job.key()] = run
        print(f"{where}: {run.outcome} in {clock(run.wall_s)}" + (" (over the context limit, not counted)" if run.context_overflow else ""), flush=True)
    print(f"Ran {ran}, with {errors} errors.")
    return errors


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", choices=sorted(PLANS), help="; ".join(f"{k}: {v['help']}" for k, v in PLANS.items()))
    ap.add_argument("--agent", default="llm", help="llm, or a scripted agent such as oracle")
    ap.add_argument("--model", help="provider:model, e.g. ollama:qwen3:8b-32k")
    ap.add_argument("--thinking", action="store_true", help="keep model reasoning on")
    ap.add_argument("--family", nargs="+", choices=sorted(FAMILIES), help="default: all four")
    ap.add_argument("--steps", type=int, nargs="+", help="task lengths, in place of the plan's")
    ap.add_argument("--seeds", type=int, nargs="+", help="in place of the plan's")
    ap.add_argument("--fault", nargs="+", choices=ALL_FAULTS, help="in place of the plan's")
    ap.add_argument("--position", nargs="+", choices=sorted(POSITIONS), help="in place of the plan's")
    ap.add_argument("--persistence", nargs="+", choices=["transient", "permanent"], help="in place of the plan's")
    ap.add_argument("--all-faults", action="store_true", help="also run faults on tasks whose baseline didn't pass")
    ap.add_argument("--max-steps", type=int, help="step budget (default 2 x expected + 20)")
    ap.add_argument("--runs-dir", default=config.RUNS_DIR)
    ap.add_argument("--dry-run", action="store_true", help="say what would run and how long it may take, then stop")
    args = ap.parse_args(argv)

    plan = PLANS[args.plan]
    agent = build_agent(args.agent, args.model, args.thinking)
    allowed = getattr(agent, "families", None)
    families = args.family or sorted(allowed or FAMILIES)
    if allowed and set(families) - set(allowed):
        sys.exit(f"--agent {args.agent} only works on: {', '.join(allowed)}")
    faults = tuple(args.fault or plan["faults"])
    jobs = build_jobs(families, args.steps or plan["lengths"], args.seeds or plan["seeds"], faults,
                      tuple(args.position or plan.get("positions", ("middle",))), tuple(args.persistence or plan.get("persistence", ("transient",))))
    runs_dir = Path(args.runs_dir)
    runs = load_runs(runs_dir)
    print(describe(jobs, finished(runs, agent.name), runs, agent.name, args.all_faults), flush=True)
    if args.dry_run:
        return
    wait_for_sandbox()
    if run_plan(jobs, agent, runs_dir, args.all_faults, args.max_steps):
        sys.exit(1)


if __name__ == "__main__":
    main()
