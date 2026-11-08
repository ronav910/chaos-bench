"""A Toolbox whose tools hit faults, using the same engine and proxy customers get.

HTTP goes through a real fault proxy and SQL through the SQL adapter. Both share one engine, so
a fault's position counts every tool call in the run. Harness setup and grading talk to the
sandbox directly, so faults only ever touch what the agent does.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from ..faults.engine import FaultEngine, FaultSpec
from ..faults.proxy import ProxyServer
from ..faults.sql_adapter import classify, run_with_faults
from .tools import Toolbox, ToolError


# Saved with each fault run. Before 2026-11-08 a position was a share of all calls, so a late read
# fault on a short task often landed on a write and never fired; those runs have no "placement".
PLACEMENT = "hittable"


def count_calls(trajectory: Union[str, Path]) -> dict[str, int]:
    """Reads and writes the agent made in a run, from its trajectory. A no-fault run of the same task
    tells a fault run how many calls each kind of fault can hit."""
    reads = writes = 0
    for line in Path(trajectory).read_text().splitlines():
        event = json.loads(line)
        if event.get("type") != "tool" or event.get("name") not in ("http_request", "run_sql"):
            continue
        try:
            args = json.loads(event["args"]) if isinstance(event.get("args"), str) else (event.get("args") or {})
        except ValueError:
            continue
        if event["name"] == "run_sql":
            kind = classify(args.get("query") or "") if isinstance(args.get("query"), str) else None
        else:
            kind = "READ" if str(args.get("method", "")).upper() in ("GET", "HEAD") else "WRITE"
        reads += kind == "READ"
        writes += kind == "WRITE"
    return {"reads": reads, "writes": writes}


@dataclass(frozen=True)
class FaultPlan:
    """One fault to inject into a run."""

    type: str
    position: str = "middle"
    persistence: str = "transient"

    @property
    def label(self) -> str:
        return f"{self.type}-{self.position}-{self.persistence}"

    def engine(self, expected_calls: Union[int, dict], seed: int, log_path: Union[str, Path, None] = None) -> FaultEngine:
        spec = FaultSpec(id=self.label, type=self.type, position=self.position, persistence=self.persistence)
        return FaultEngine([spec], expected_calls=expected_calls, seed=seed, log_path=log_path)

    def report(self, engine: FaultEngine) -> dict[str, Any]:
        """What happened to this fault. fired == 0 means the run never exercised it."""
        summary = engine.summary()[self.label]
        hits = [e.call_index for e in engine.events if e.effective]
        return {"type": self.type, "position": self.position, "persistence": self.persistence,
                "placement": PLACEMENT, "expected_calls": engine.expected_calls,
                "fired": summary["fired"], "ineffective": summary["ineffective"],
                "first_hit_call": hits[0] if hits else None, "total_calls": engine.calls}


class FaultyToolbox(Toolbox):
    def __init__(self, engine: FaultEngine, services: Sequence[str] = ("payments",), **kwargs: Any):
        super().__init__(services, **kwargs)
        self.engine = engine
        self._proxy: Optional[ProxyServer] = ProxyServer(dict(self.services), engine)
        self._proxy.__enter__()
        self.services = {name: self._proxy.url_for(name) for name in self.services}

    def close(self) -> None:
        super().close()
        if self._proxy:
            self._proxy.__exit__(None, None, None)
            self._proxy = None

    def run_sql(self, query: str) -> str:
        # A malformed call never reaches the database, so it must not use up a fault.
        if not isinstance(query, str) or not query.strip():
            raise ToolError("query must be a non-empty string")
        return run_with_faults(self.engine, query, super().run_sql)
