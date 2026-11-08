"""Run agents on task instances: reset sandbox -> generate -> load -> run -> grade -> save.

Examples:
    python -m chaosbench.run --agent oracle --size 3 10 50
    python -m chaosbench.run --agent noop --size 10
    python -m chaosbench.run --family inventory_sync --agent oracle --steps 5 15 40 80 150
    python -m chaosbench.run --agent llm --model ollama:qwen3:8b --steps 15 --seeds 0 1 2
    python -m chaosbench.run --agent oracle --size 10 --fault rate_limit partial_write --position early late
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import httpx
import psycopg

from . import config
from .harness.agent import Agent, LLMAgent, Trajectory
from .faults.engine import FAULT_OPS, POSITIONS
from .harness.baselines import BASELINES
from .harness.faulty import FaultPlan, FaultyToolbox
from .harness.models import ChatModel
from .harness.tools import Toolbox
from .tasks import FAMILIES
from .tasks.base import TaskFamily


def wait_for_sandbox(timeout_s: float = 60) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with psycopg.connect(config.DB_ADMIN_URL, connect_timeout=2):
                pass
            for url in config.SERVICE_URLS.values():
                httpx.get(f"{url}/health", timeout=2).raise_for_status()
            return
        except Exception as e:
            if time.monotonic() > deadline:
                sys.exit(f"sandbox not reachable ({e}). Start it with: docker compose -f sandbox/docker-compose.yml up -d --build")
            time.sleep(1)


def build_agent(name: str, model: str | None, thinking: bool = False) -> Agent:
    if name == "llm":
        if not model:
            sys.exit("--agent llm needs --model, e.g. --model ollama:qwen3:8b")
        return LLMAgent(ChatModel(model, thinking=thinking))
    return BASELINES[name]()


def run_one(family: TaskFamily, agent: Agent, size: int, seed: int, max_steps: int | None,
            runs_dir: Path, fault: Optional[FaultPlan] = None,
            expected_calls: Optional[dict[str, int]] = None) -> dict[str, Any]:
    """expected_calls: reads and writes from a no-fault run of the same task, so a fault's position
    counts only calls it can hit. Without it, every expected step counts for every fault."""
    instance = family.generate(seed=seed, size=size)
    max_steps = max_steps or 2 * instance.expected_steps + 20
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = runs_dir / f"{stamp}_{family.name}_{re.sub(r'[^A-Za-z0-9._-]+', '-', agent.name)}_n{size}_seed{seed}{f'_{fault.label}' if fault else ''}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "instance.json").write_text(json.dumps(asdict(instance), indent=1))

    family.load(instance)
    traj = Trajectory(run_dir / "trajectory.jsonl")
    traj.log("start", family=family.name, agent=agent.name, size=size, seed=seed,
             expected_steps=instance.expected_steps, max_steps=max_steps, fault=fault.label if fault else None)
    engine = fault.engine(expected_calls or instance.expected_steps, seed, run_dir / "faults.jsonl") if fault else None
    t0 = time.monotonic()
    try:
        with FaultyToolbox(engine, family.services) if engine else Toolbox(family.services) as toolbox:
            result = agent.run(instance, toolbox, max_steps, traj)
    finally:
        wall = time.monotonic() - t0
        if engine:
            engine.log_summary()
            engine.close()
    traj.log("end", **asdict(result))
    traj.close()

    grade = family.grade(instance, result.claimed_success)
    record = {
        "family": family.name, "agent": agent.name, "size": size, "seed": seed,
        "expected_steps": instance.expected_steps, "max_steps": max_steps,
        "wall_s": round(wall, 2), "run": asdict(result), "grade": asdict(grade),
    }
    if fault:
        record["fault"] = fault.label
        record["fault_detail"] = fault.report(engine)
    (run_dir / "result.json").write_text(json.dumps(record, indent=1, default=str))
    record["dir"] = str(run_dir)
    return record


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", default="invoice_reconciliation", choices=sorted(FAMILIES))
    ap.add_argument("--agent", required=True, choices=sorted(BASELINES) + ["llm"])
    ap.add_argument("--model", help="provider:model, e.g. ollama:qwen3:8b or openrouter:openai/gpt-4.1-mini")
    ap.add_argument("--thinking", action="store_true", help="keep model reasoning on (Ollama defaults to off)")
    length = ap.add_mutually_exclusive_group(required=True)
    length.add_argument("--size", type=int, nargs="+", help="task size(s), in family units")
    length.add_argument("--steps", type=int, nargs="+", help="target length(s) in tool calls, e.g. 5 15 40 80 150")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--max-steps", type=int, help="step budget (default 2 x expected + 20)")
    ap.add_argument("--runs-dir", default=config.RUNS_DIR)
    ap.add_argument("--fault", nargs="+", choices=sorted(FAULT_OPS), help="inject one fault per run; every combination runs")
    ap.add_argument("--position", nargs="+", choices=sorted(POSITIONS), default=["middle"], help="with --fault (default middle)")
    ap.add_argument("--persistence", nargs="+", choices=["transient", "permanent"], default=["transient"],
                    help="with --fault (default transient)")
    args = ap.parse_args(argv)

    family = FAMILIES[args.family]()
    sizes = args.size or [family.size_for_steps(s) for s in args.steps]
    agent = build_agent(args.agent, args.model, args.thinking)
    allowed = getattr(agent, "families", None)
    if allowed and args.family not in allowed:
        sys.exit(f"--agent {args.agent} only works on: {', '.join(allowed)}")
    wait_for_sandbox()

    plans: list[Optional[FaultPlan]] = [None]
    if args.fault:
        plans = [FaultPlan(*combo) for combo in itertools.product(args.fault, args.position, args.persistence)]

    print(f"{'size':>5} {'seed':>4} {'passed':>6} {'score':>6} {'claimed':>7} {'silent':>6} "
          f"{'steps':>5} {'stop':>13} {'tokens':>8} {'wall_s':>7}" + ("  fault (hits)" if args.fault else ""))
    for size, seed, plan in itertools.product(sizes, args.seeds, plans):
        r = run_one(family, agent, size, seed, args.max_steps, Path(args.runs_dir), plan)
        g, run = r["grade"], r["run"]
        tokens = run["usage"]["prompt_tokens"] + run["usage"]["completion_tokens"]
        print(f"{size:>5} {seed:>4} {str(g['passed']):>6} {g['score']:>6.2f} {str(g['claimed_success']):>7} "
              f"{str(g['silent_failure']):>6} {run['steps']:>5} {run['stop_reason']:>13} {tokens:>8} "
              f"{r['wall_s']:>7.1f}" + (f"  {r['fault']} ({r['fault_detail']['fired']})" if plan else ""))


if __name__ == "__main__":
    main()
