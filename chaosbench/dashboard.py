"""Build the static results page from runs/: python -m chaosbench.dashboard

Every number on the page comes from the data embedded here. The page has no other source.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from . import config
from .metrics import context_limit, load_run, load_runs, recovery

TEMPLATE = Path(__file__).with_name("dashboard_template.html")
LENGTHS = (5, 15, 40, 80, 150)
RESULT_CHARS = 500


def describe_call(name: str, raw_args: Any) -> str:
    """One readable line for a tool call."""
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
    except json.JSONDecodeError:
        return str(raw_args)
    if not isinstance(args, dict):
        return str(args)
    if name == "run_sql":
        return " ".join(str(args.get("query", "")).split())
    if name == "http_request":
        line = f"{args.get('method', '?')} {args.get('path', '')}"
        if args.get("service"):
            line = f"{args['service']}: {line}"
        if args.get("body") is not None:
            line += " " + json.dumps(args["body"])
        return line
    if name == "finish":
        return f"success={json.dumps(args.get('success'))}"
    return json.dumps(args)


def nearest_length(expected_steps: int) -> int:
    return min(LENGTHS, key=lambda length: abs(length - expected_steps))


def model_name(agent: str) -> str:
    """qwen3:8b-32k, gpt-oss-20b: the model, without the provider or the thinking tag."""
    name = agent.removeprefix("llm-")
    for provider in ("ollama:", "openrouter:", "groq:", "openai:"):
        name = name.removeprefix(provider)
    return name.removeprefix("openai/").removesuffix("-think")


def model_run(run_dir: Path) -> Optional[dict[str, Any]]:
    run = load_run(run_dir)
    # Old-placement fault runs measured a different position, so they stay off the site.
    if run is None or not run.agent.startswith("llm-") or run.old_placement:
        return None
    result = json.loads((run_dir / "result.json").read_text())
    prompts, events = [], []
    for line in (run_dir / "trajectory.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["type"] == "model":
            prompts.append(e["prompt_tokens"])
        elif e["type"] == "tool":
            text = str(e["result"])
            events.append({
                "t": e.get("t"),
                "tool": e["name"],
                "call": describe_call(e["name"], e["args"]),
                "result": text[:RESULT_CHARS] + (" ...[cut]" if len(text) > RESULT_CHARS else ""),
                "error": text.startswith("ERROR") or text.startswith(("HTTP 4", "HTTP 5")),
            })
    fault_log, fault_events = run_dir / "faults.jsonl", []
    if fault_log.exists():
        for line in fault_log.read_text().splitlines():
            e = json.loads(line)
            if e.get("effective"):
                fault_events.append({"call": e["call_index"], "fault": e["fault"], "service": e["service"],
                                     "method": e["method"], "path": e["path"][:RESULT_CHARS], "detail": e["detail"]})
    return {
        "fault": None if run.fault == "none" else run.fault, "faultDetail": result.get("fault_detail"),
        "notExercised": run.not_exercised, "faultEvents": fault_events,
        "id": run.dir, "agent": run.agent, "family": run.family, "model": model_name(run.agent),
        "thinking": run.agent.endswith("-think"), "size": run.size, "seed": run.seed,
        "expected": run.expected_steps, "length": nearest_length(run.expected_steps), "outcome": run.outcome,
        "score": run.score, "steps": run.steps, "stop": run.stop_reason, "overflow": run.context_overflow,
        "contextLimit": context_limit(run.agent),
        "wall_s": run.wall_s, "tokens": run.prompt_tokens + run.completion_tokens,
        "claimed": result["grade"]["claimed_success"], "summary": result["run"]["summary"],
        "checks": {k: v for k, v in result["grade"]["checks"].items() if v},
        "prompts": prompts, "events": events,
    }


def collect(runs_dir: Path) -> dict[str, Any]:
    models, baselines = [], {}
    dirs = sorted(d for d in runs_dir.iterdir() if d.is_dir()) if runs_dir.is_dir() else []
    for d in dirs:
        record = model_run(d)
        if record:
            models.append(record)
            continue
        run = load_run(d)
        # The audit table is about the grader, so faults stay out of it.
        if run is None or run.agent.startswith("llm-") or run.fault != "none":
            continue
        row = baselines.setdefault((run.agent, run.family), {"agent": run.agent, "family": run.family, "runs": 0,
                                                             "passed": 0, "flagged": 0, "max_score": 0.0})
        row["runs"] += 1
        row["passed"] += run.outcome == "passed"
        row["flagged"] += run.outcome == "silent_failure"
        row["max_score"] = max(row["max_score"], run.score)
    return {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "lengths": LENGTHS,
            "runs": models, "baselines": list(baselines.values()),
            "recovery": [row for row in recovery(load_runs(runs_dir)) if row["agent"].startswith("llm-")]}


def render(data: dict[str, Any], template: str) -> str:
    # "</" is escaped so that text from a run can never close the script tag.
    return template.replace("/*__DATA__*/null", json.dumps(data).replace("</", "<\\/"))


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default=config.RUNS_DIR)
    ap.add_argument("--out", default="site/index.html")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = collect(Path(args.runs_dir))
    out.write_text(render(data, TEMPLATE.read_text()))
    print(f"{out}: {len(data['runs'])} model runs, {len(data['baselines'])} baseline groups")


if __name__ == "__main__":
    main()
