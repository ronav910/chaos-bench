"""Agent loop and trajectory logging.

A "step" is one executed tool call. That is the unit the length dial and max_steps use.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol

from ..tasks.base import Instance
from .models import ChatModel, Usage
from .tools import Toolbox

SYSTEM_PROMPT = (
    "You are an autonomous agent working in a live environment. You can only act through the "
    "provided tools. Work step by step, check results, and do not stop until the task is done. "
    "When you are finished, call the finish tool."
)
NUDGE = "You did not call a tool. Continue the task using the tools, and call finish when you are done."


class Trajectory:
    """Append-only JSONL log of one run. Each line has a type and seconds since start."""

    def __init__(self, path: Path):
        self.path = path
        self._f = path.open("w")
        self._t0 = time.monotonic()

    def log(self, type: str, **fields: Any) -> None:
        rec = {"type": type, "t": round(time.monotonic() - self._t0, 3), **fields}
        self._f.write(json.dumps(rec, default=str) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


@dataclass
class RunResult:
    claimed_success: Optional[bool]
    summary: str
    steps: int
    stop_reason: str  # finished | max_steps | no_tool_calls | model_error
    usage: Usage


class Agent(Protocol):
    name: str

    def run(self, instance: Instance, toolbox: Toolbox, max_steps: int, traj: Trajectory) -> RunResult: ...


def execute(toolbox: Toolbox, traj: Trajectory, name: str, args: Any, call_id: Optional[str] = None) -> str:
    """Run one tool call and log it. Shared by the LLM agent and the scripted baselines."""
    t0 = time.monotonic()
    result = toolbox.call(name, args)
    traj.log("tool", id=call_id, name=name, args=args, result=result,
             latency_s=round(time.monotonic() - t0, 4))
    return result


def _result(toolbox: Toolbox, steps: int, stop_reason: str, usage: Usage) -> RunResult:
    claimed, summary = toolbox.finished if toolbox.finished else (None, "")
    return RunResult(claimed_success=claimed, summary=summary, steps=steps,
                     stop_reason="finished" if toolbox.finished else stop_reason, usage=usage)


class LLMAgent:
    def __init__(self, model: ChatModel, max_idle_turns: int = 2):
        self.model = model
        self.name = f"llm-{model.spec}" + ("-think" if model.thinking else "")
        self.max_idle_turns = max_idle_turns

    def run(self, instance: Instance, toolbox: Toolbox, max_steps: int, traj: Trajectory) -> RunResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instance.prompt},
        ]
        usage = Usage()
        steps = idle = 0
        while not toolbox.finished:
            if steps >= max_steps:
                return _result(toolbox, steps, "max_steps", usage)
            try:
                reply = self.model.complete(messages, toolbox.tool_specs)
            except Exception as e:  # provider errors end the run; they are not benchmark faults
                traj.log("model_error", error=f"{type(e).__name__}: {e}")
                return _result(toolbox, steps, "model_error", usage)
            usage.add(reply)
            traj.log("model", content=reply.content, finish_reason=reply.finish_reason,
                     tool_calls=[{"id": c.id, "name": c.name, "arguments": c.arguments} for c in reply.tool_calls],
                     prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens,
                     latency_s=round(reply.latency_s, 3),
                     **({"served_by": reply.served_by} if reply.served_by else {}))
            messages.append(reply.message)

            if not reply.tool_calls:
                idle += 1
                if idle > self.max_idle_turns:
                    return _result(toolbox, steps, "no_tool_calls", usage)
                messages.append({"role": "user", "content": NUDGE})
                continue
            idle = 0

            for call in reply.tool_calls:
                # Every tool_call id needs a tool message, even ones we refuse to run.
                if steps >= max_steps or toolbox.finished:
                    content = "ERROR: not executed (step limit reached or task finished)"
                else:
                    content = execute(toolbox, traj, call.name, call.arguments, call.id)
                    steps += 1
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
        return _result(toolbox, steps, "finished", usage)
