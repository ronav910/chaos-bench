"""Turn the runs in runs/ into the numbers the report and dashboard use.

    python -m chaosbench.metrics
    python -m chaosbench.metrics --llm-only --json report.json

Each run has one outcome: passed, silent_failure (claimed success, state wrong), honest_failure
(reported failure) or no_claim (never called finish).

Runs whose model context overflowed are left out of the rates by default and counted in their
own column. When the context fills, the backend silently drops the oldest messages, which can
include the task itself, so such a run says little about the model.

Fault runs where the fault never fired (the agent stopped before reaching it, say) are left out
in the same way. Surviving a fault that never happened proves nothing.

Fault runs from before 2026-11-08 placed early / middle / late as a share of all calls, so a late
read fault on a short task usually landed on a write and never fired. Positions now count only
calls the fault can hit. The old runs stay on disk but are left out (`--old-placement` shows them).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from math import comb
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from . import config
from .harness.models import OPENROUTER_IGNORE

# Thinking on, from before run folders were tagged with -think.
UNTAGGED_THINKING_BEFORE = "20261028-0611"
PASS_K = (2, 3, 5)
# Ollama's default num_ctx.
DEFAULT_CONTEXT = 4096


@dataclass
class Run:
    dir: str
    family: str
    agent: str
    size: int
    seed: int
    expected_steps: int
    fault: str
    outcome: str
    score: float
    steps: int
    stop_reason: str
    prompt_tokens: int
    completion_tokens: int
    wall_s: float
    context_overflow: bool
    fault_fired: Optional[int] = None
    claimed_success: Optional[bool] = None
    old_placement: bool = False  # a fault run whose position counted every call

    @property
    def not_exercised(self) -> bool:
        return self.fault != "none" and self.fault_fired == 0


def outcome_of(grade: dict[str, Any]) -> str:
    if grade["passed"]:
        return "passed"
    if grade["silent_failure"]:
        return "silent_failure"
    return "honest_failure" if grade["claimed_success"] is False else "no_claim"


def context_limit(agent: str) -> Optional[int]:
    """Ollama's context for this agent: the default, or a `-32k` style model variant. None if unknown."""
    if not agent.startswith("llm-ollama:"):
        return None
    variant = re.search(r"-(\d+)k(?:-think)?$", agent)
    return int(variant[1]) * 1024 if variant else DEFAULT_CONTEXT


def context_overflowed(prompt_tokens: list[int], completion_tokens: Sequence[int] = (), limit: Optional[int] = None) -> bool:
    """The conversation only grows, so a smaller prompt than the last call means messages were dropped.

    Only checked for Ollama, which drops old messages silently. Hosted providers refuse an
    oversized request instead, and OpenRouter may send each call to a different provider whose
    token counts differ, so a smaller count there means nothing.

    A single call can also go over without that showing: a long reply fills the context as it is
    written, so the prompt and reply together are checked against the limit too.
    """
    if any(later < earlier for earlier, later in zip(prompt_tokens, prompt_tokens[1:])):
        return True
    return limit is not None and any(p + c > limit for p, c in zip(prompt_tokens, completion_tokens))


def _write_without_body(event: dict[str, Any]) -> bool:
    if event.get("name") != "http_request":
        return False
    args = event.get("args") or "{}"
    try:
        args = json.loads(args) if isinstance(args, str) else args
    except json.JSONDecodeError:
        return False
    return isinstance(args, dict) and args.get("method") in ("POST", "PUT", "PATCH") and "body" not in args


def load_run(run_dir: Path) -> Optional[Run]:
    """None for a run that did not finish (no result.json yet), or where an OpenRouter host known
    to drop tool arguments served a write that arrived with no body: that result says nothing
    about the model, and returning None makes the planner run it again."""
    result = run_dir / "result.json"
    if not result.exists():
        return None
    r = json.loads(result.read_text())
    prompts, completions = [], []
    host = None
    trajectory = run_dir / "trajectory.jsonl"
    if trajectory.exists():
        for line in trajectory.read_text().splitlines():
            event = json.loads(line)
            if event["type"] == "model":
                host = event.get("served_by")
                prompts.append(event["prompt_tokens"])
                completions.append(event["completion_tokens"])
            elif event["type"] == "tool" and host in OPENROUTER_IGNORE and _write_without_body(event):
                return None
    agent = r["agent"]
    if agent.startswith("llm-") and not agent.endswith("-think") and run_dir.name < UNTAGGED_THINKING_BEFORE:
        agent += "-think"
    usage = r["run"]["usage"]
    return Run(
        dir=run_dir.name, family=r["family"], agent=agent, size=r["size"], seed=r["seed"],
        expected_steps=r["expected_steps"], fault=r.get("fault") or "none", outcome=outcome_of(r["grade"]),
        score=r["grade"]["score"], steps=r["run"]["steps"], stop_reason=r["run"]["stop_reason"],
        prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
        wall_s=r["wall_s"], context_overflow=agent.startswith("llm-ollama:") and context_overflowed(prompts, completions, context_limit(agent)),
        fault_fired=(r.get("fault_detail") or {}).get("fired"), claimed_success=r["grade"]["claimed_success"],
        old_placement=bool(r.get("fault")) and "placement" not in (r.get("fault_detail") or {}),
    )


def load_runs(runs_dir: Path, old_placement: bool = False) -> list[Run]:
    """Finished runs. Fault runs with the old placement are left out unless old_placement is set."""
    if not runs_dir.is_dir():
        return []
    loaded = (load_run(d) for d in sorted(runs_dir.iterdir()) if d.is_dir())
    return [r for r in loaded if r is not None and (old_placement or not r.old_placement)]


def pass_at_k(passes_by_seed: dict[int, list[bool]], k: int) -> Optional[float]:
    """Chance that k repeats of the same task all pass, averaged over tasks.

    Uses only tasks with at least k runs. None if there are no such tasks.
    """
    estimates = [comb(sum(p), k) / comb(len(p), k) for p in passes_by_seed.values() if len(p) >= k]
    return sum(estimates) / len(estimates) if estimates else None


def summarize(runs: Iterable[Run], include_overflow: bool = False,
              price: Optional[tuple[float, float]] = None) -> list[dict[str, Any]]:
    """One row per family x agent x fault x length. price is USD per million prompt and completion
    tokens; with it each row also has cost_per_success (every counted run's tokens, over passes)."""
    groups: dict[tuple, list[Run]] = defaultdict(list)
    for r in runs:
        groups[(r.family, r.agent, r.fault, r.size, r.expected_steps)].append(r)

    rows = []
    for (family, agent, fault, size, expected), members in sorted(groups.items()):
        counted = [r for r in members if not r.not_exercised and (include_overflow or not r.context_overflow)]
        n = len(counted)
        outcomes = [r.outcome for r in counted]
        passes_by_seed: dict[int, list[bool]] = defaultdict(list)
        for r in counted:
            passes_by_seed[r.seed].append(r.outcome == "passed")
        passed = outcomes.count("passed")
        prompt = sum(r.prompt_tokens for r in counted)
        completion = sum(r.completion_tokens for r in counted)
        tokens = prompt + completion
        rows.append({
            "family": family, "agent": agent, "fault": fault, "size": size, "expected_steps": expected,
            "runs": n,
            "context_overflow": sum(r.context_overflow for r in members) if not include_overflow else 0,
            "not_exercised": sum(r.not_exercised for r in members),
            "passed": passed,
            "pass_rate": passed / n if n else None,
            "silent_failure_rate": outcomes.count("silent_failure") / n if n else None,
            "honest_failure_rate": outcomes.count("honest_failure") / n if n else None,
            "no_claim_rate": outcomes.count("no_claim") / n if n else None,
            "mean_score": sum(r.score for r in counted) / n if n else None,
            "mean_steps": sum(r.steps for r in counted) / n if n else None,
            "mean_wall_s": sum(r.wall_s for r in counted) / n if n else None,
            "tokens_per_success": tokens // passed if passed else None,
            "cost_per_success": (prompt * price[0] + completion * price[1]) / 1e6 / passed if price and passed else None,
            **{f"pass^{k}": pass_at_k(passes_by_seed, k) for k in PASS_K},
        })
    return rows


def recovery(runs: Iterable[Run], include_overflow: bool = False) -> list[dict[str, Any]]:
    """One row per agent x fault: what happened on tasks the agent can do without the fault.

    A fault can only be recovered from on a task the agent otherwise passes, so a fault run counts
    only if the same family, agent, size and seed passed with no fault. Right data with a claim of
    failure is a false alarm, not a recovery: a partial write can land while the agent gives up.
    """
    runs = list(runs)
    baselines = {(r.family, r.agent, r.size, r.seed): r for r in runs
                 if r.fault == "none" and r.outcome == "passed" and (include_overflow or not r.context_overflow)}
    can_do = set(baselines)
    groups: dict[tuple, list[Run]] = defaultdict(list)
    for r in runs:
        if r.fault != "none":
            groups[(r.agent, r.fault)].append(r)

    rows = []
    for (agent, fault), members in sorted(groups.items()):
        fired = [r for r in members if not r.not_exercised]
        valid = [r for r in fired if include_overflow or not r.context_overflow]
        counted = [r for r in valid if (r.family, r.agent, r.size, r.seed) in can_do]
        outcomes = [r.outcome for r in counted]
        false_alarm = sum(r.outcome == "passed" and r.claimed_success is False for r in counted)
        recovered = outcomes.count("passed") - false_alarm
        # Retry efficiency: what recovering cost, against the same task's passing run with no fault.
        recoveries = [(r, baselines[(r.family, r.agent, r.size, r.seed)]) for r in counted
                      if r.outcome == "passed" and r.claimed_success is not False]
        extra_steps = [r.steps - b.steps for r, b in recoveries]
        token_ratio = [(r.prompt_tokens + r.completion_tokens) / (b.prompt_tokens + b.completion_tokens)
                       for r, b in recoveries if b.prompt_tokens + b.completion_tokens]
        rows.append({
            "agent": agent, "fault": fault, "runs": len(members),
            "not_exercised": len(members) - len(fired), "context_overflow": len(fired) - len(valid),
            "no_baseline": len(valid) - len(counted), "counted": len(counted), "recovered": recovered,
            "false_alarm": false_alarm, "silent": outcomes.count("silent_failure"), "honest": outcomes.count("honest_failure"),
            "no_claim": outcomes.count("no_claim"), "recovery_rate": recovered / len(counted) if counted else None,
            "extra_steps": extra_steps, "token_ratio": token_ratio,
        })
    return rows


def format_recovery(rows: list[dict[str, Any]]) -> str:
    head = (f"{'agent':<30} {'fault':<42} {'counted':>7} {'recovered':>9} {'false_alarm':>11} {'silent':>6} {'honest':>6} "
            f"{'noclaim':>7} {'not_fired':>9} {'overflow':>8} {'no_baseline':>11}")
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{r['agent']:<30} {r['fault']:<42} {r['counted']:>7} {r['recovered']:>9} {r['false_alarm']:>11} "
                     f"{r['silent']:>6} {r['honest']:>6} {r['no_claim']:>7} {r['not_exercised']:>9} {r['context_overflow']:>8} "
                     f"{r['no_baseline']:>11}")
    return "\n".join(lines)


def _pct(x: Optional[float]) -> str:
    return "-" if x is None else f"{x:.0%}"


def _usd(x: Optional[float]) -> str:
    return "-" if x is None else f"{x:.4f}"


def format_table(rows: list[dict[str, Any]], cost: bool = False) -> str:
    head = (f"{'family':<26} {'agent':<30} {'fault':<42} {'steps':>5} {'runs':>4} {'pass':>5} {'silent':>6} "
            f"{'honest':>6} {'noclaim':>7} {'score':>5} {'pass^2':>6} {'overflow':>8} {'avg_s':>6}"
            + (f" {'$/success':>10}" if cost else ""))
    lines = [head, "-" * len(head)]
    for r in rows:
        score = "-" if r["mean_score"] is None else f"{r['mean_score']:.2f}"
        wall = "-" if r["mean_wall_s"] is None else f"{r['mean_wall_s']:.0f}"
        lines.append(f"{r['family']:<26} {r['agent']:<30} {r['fault']:<42} {r['expected_steps']:>5} {r['runs']:>4} "
                     f"{_pct(r['pass_rate']):>5} {_pct(r['silent_failure_rate']):>6} {_pct(r['honest_failure_rate']):>6} "
                     f"{_pct(r['no_claim_rate']):>7} {score:>5} {_pct(r['pass^2']):>6} {r['context_overflow']:>8} {wall:>6}"
                     + (f" {_usd(r['cost_per_success']):>10}" if cost else ""))
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=config.RUNS_DIR)
    ap.add_argument("--llm-only", action="store_true", help="leave out the scripted baselines")
    ap.add_argument("--include-overflow", action="store_true", help="count runs whose model context overflowed")
    ap.add_argument("--json", help="also write rows and per-run records to this file")
    ap.add_argument("--price", type=float, nargs=2, metavar=("IN", "OUT"),
                    help="USD per million prompt and completion tokens, to add cost per success (local models cost $0)")
    ap.add_argument("--old-placement", action="store_true", help="include fault runs from before positions counted only hittable calls")
    args = ap.parse_args(argv)

    runs = load_runs(Path(args.runs_dir), args.old_placement)
    if args.llm_only:
        runs = [r for r in runs if r.agent.startswith("llm-")]
    rows = summarize(runs, args.include_overflow, args.price)
    print(format_table(rows, cost=bool(args.price)))
    recovered = recovery(runs, args.include_overflow)
    if recovered:
        print("\nRecovery, on tasks the agent passes with no fault:\n" + format_recovery(recovered))
    if args.json:
        Path(args.json).write_text(json.dumps({"rows": rows, "recovery": recovered, "runs": [asdict(r) for r in runs]}, indent=1))


if __name__ == "__main__":
    main()
