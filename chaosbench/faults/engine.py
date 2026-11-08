"""Fault engine core: decides which fault hits which call, and logs every injection.

This module knows nothing about networks, databases or any particular API, and only uses
the standard library. An adapter (HTTP proxy, run_sql wrapper) does this for each call:

    call = Call(channel="http", service="payments", method="GET", path="/payments?invoice_id=1")
    injection = engine.decide(call)
    if injection and injection.action == RESPOND:
        ...reply with injection.status / headers / body, without forwarding
    payload = ...forward the call upstream...
    if injection and injection.action == FORWARD_THEN_FAIL:
        engine.confirm(call, injection)     # or engine.cancel(...) if the write itself failed
        ...reply with injection.status / body; the write really happened
    payload = engine.on_response(call, injection, payload)   # returns what the agent should see

If a fault turns out not to apply (the upstream returned an error, or a reply is not JSON),
the adapter calls engine.cancel(call, injection) and passes the real reply through.

Faults come in two persistences. A transient fault hits `duration` attempts and then clears,
so retrying works. A permanent fault never clears. With scope "resource" the fault sticks to
the one resource it landed on and the rest of the task still works; with scope "route" it
hits every matching call after the trigger.

A fault that would change nothing (wrong values on an empty list, say) does not count as
injected: it is logged as ineffective and stays armed for the next matching call, so a run
is never credited with surviving a fault that had no effect.
"""

from __future__ import annotations

import copy
import fnmatch
import json
import random
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

RESPOND = "respond"  # do not forward; reply with the injection's status and body
FORWARD_THEN_FAIL = "forward_then_fail"  # forward, then report failure anyway
FORWARD_THEN_MUTATE = "forward_then_mutate"  # forward, then pass the reply to on_response

READ_OPS = {"GET", "HEAD", "READ"}
WRITE_OPS = {"POST", "PUT", "PATCH", "DELETE", "WRITE"}

# Which operations each fault can hit.
FAULT_OPS = {
    "timeout": READ_OPS | WRITE_OPS,
    "rate_limit": READ_OPS | WRITE_OPS,
    "schema_drift": READ_OPS,
    "stale_data": READ_OPS,
    "silently_wrong_values": READ_OPS,
    "partial_write": WRITE_OPS,
}
# Fractions of the way through the calls a fault can hit (reads for read faults, writes for write
# faults, both for the rest) where each position triggers.
POSITIONS = {"early": 0.15, "middle": 0.5, "late": 0.85}
# Identifiers and paging fields: corrupting these causes an obvious error, not a silent one.
DEFAULT_EXCLUDE = ("id", "*_id", "version", "page", "page_size", "total_pages")


@dataclass
class FaultSpec:
    id: str
    type: str
    persistence: str = "transient"  # transient | permanent
    # Exactly one trigger: a position in the run, an exact call index, or a per-call chance.
    position: Optional[str] = None
    at_call: Optional[int] = None
    rate: Optional[float] = None
    scope: str = "resource"  # resource | route
    duration: int = 1  # attempts a transient fault hits
    # What it can hit. Globs match against the path, including any query string.
    channel: Optional[str] = None
    service: Optional[str] = None
    path: str = "*"
    methods: Optional[list[str]] = None
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        def bad(msg: str) -> ValueError:
            return ValueError(f"fault {self.id!r}: {msg}")

        if self.type not in FAULT_OPS:
            raise bad(f"unknown type {self.type!r}; expected one of {sorted(FAULT_OPS)}")
        if self.persistence not in ("transient", "permanent"):
            raise bad("persistence must be 'transient' or 'permanent'")
        if self.scope not in ("resource", "route"):
            raise bad("scope must be 'resource' or 'route'")
        if sum(x is not None for x in (self.position, self.at_call, self.rate)) != 1:
            raise bad("set exactly one of position, at_call or rate")
        if self.position is not None and self.position not in POSITIONS:
            raise bad(f"position must be one of {sorted(POSITIONS)}")
        if self.at_call is not None and self.at_call < 1:
            raise bad("at_call must be 1 or more")
        if self.rate is not None and not 0 < self.rate <= 1:
            raise bad("rate must be above 0 and at most 1")
        if self.duration < 1:
            raise bad("duration must be 1 or more")
        if self.methods is not None:
            self.methods = [m.upper() for m in self.methods]
            if not set(self.methods) & FAULT_OPS[self.type]:
                raise bad(f"{self.type} can never hit methods {self.methods}")


def load_specs(raw: list[dict[str, Any]]) -> list[FaultSpec]:
    """Build specs from parsed config. Unknown or missing fields raise a clear error."""
    specs = []
    for i, entry in enumerate(raw):
        try:
            specs.append(FaultSpec(**{"id": f"fault-{i + 1}", **entry}))
        except TypeError as e:
            raise ValueError(f"fault #{i + 1}: {e}") from None
    ids = [s.id for s in specs]
    if len(set(ids)) != len(ids):
        raise ValueError("fault ids must be unique")
    return specs


@dataclass
class Call:
    service: str
    method: str  # HTTP method, or READ / WRITE for SQL
    path: str  # path with query string, or the SQL statement
    channel: str = "http"
    index: int = 0  # set by the engine; 1 for the first call of the run

    @property
    def resource(self) -> str:
        return f"{self.channel}:{self.service}:{self.method.upper()}:{self.path}"


@dataclass
class Injection:
    spec_id: str
    fault: str
    action: str
    status: Optional[int] = None
    headers: dict[str, str] = field(default_factory=dict)
    body: Any = None
    delay_s: float = 0.0
    triggered_now: bool = False  # this call is the one that set the fault off


@dataclass
class FaultEvent:
    call_index: int
    spec_id: str
    fault: str
    persistence: str
    channel: str
    service: str
    method: str
    path: str
    action: str
    effective: bool
    detail: Optional[str] = None
    original: Any = None  # the real reply, for faults that alter one
    delivered: Any = None  # what the agent saw


@dataclass
class _State:
    triggered: bool = False
    at_call: Optional[int] = None
    route_remaining: Optional[int] = None  # attempts left; None once permanent
    route_active: bool = False
    # resource -> attempts left; None means permanent, 0 means it has cleared
    resources: dict[str, Optional[int]] = field(default_factory=dict)
    fired: int = 0
    by_position: bool = False
    matched: int = 0  # calls so far that this fault could hit
    rng: random.Random = field(default_factory=random.Random)


def hittable_calls(fault_type: str, expected_calls: Union[int, dict]) -> int:
    """How many calls a fault of this type can hit in a run. expected_calls is either one number
    (calls that fault could hit) or {"reads": n, "writes": m}, which counts the right kind."""
    if not isinstance(expected_calls, dict):
        if isinstance(expected_calls, bool) or not isinstance(expected_calls, int) or expected_calls < 1:
            raise ValueError(f"expected_calls must be a positive whole number or {{\"reads\": n, \"writes\": m}}, not {expected_calls!r}")
        return expected_calls
    if set(expected_calls) - {"reads", "writes"} or not all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in expected_calls.values()):
        raise ValueError(f"expected_calls must look like {{\"reads\": n, \"writes\": m}}, not {expected_calls!r}")
    ops = FAULT_OPS[fault_type]
    return ((expected_calls.get("reads", 0) if ops & READ_OPS else 0)
            + (expected_calls.get("writes", 0) if ops & WRITE_OPS else 0))


class FaultEngine:
    def __init__(self, specs: list[FaultSpec], expected_calls: Union[int, dict, None] = None, seed: int = 0,
                 log_path: Union[str, Path, None] = None):
        self.specs = specs
        self.expected_calls = expected_calls
        self.events: list[FaultEvent] = []
        self.calls = 0
        self._lock = threading.Lock()
        self._log = None
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log = Path(log_path).open("a")
        self._snapshots: dict[str, Any] = {}
        self._keep_snapshots = any(s.type == "stale_data" for s in specs)
        self._states: dict[str, _State] = {}
        for spec in specs:
            st = _State(rng=random.Random(f"{seed}:{spec.id}"))
            if spec.position is not None:
                if not expected_calls:
                    raise ValueError(f"fault {spec.id!r}: position needs expected_calls; use at_call or rate instead")
                st.at_call = max(1, round(hittable_calls(spec.type, expected_calls) * POSITIONS[spec.position]))
                st.by_position = True
            else:
                st.at_call = spec.at_call
            self._states[spec.id] = st

    def close(self) -> None:
        if self._log:
            self._log.close()
            self._log = None

    # ---------- deciding ----------
    def decide(self, call: Call) -> Optional[Injection]:
        """Number this call and return the fault to inject on it, if any. At most one per call."""
        with self._lock:
            self.calls += 1
            call.index = self.calls
            for spec in self.specs:
                if not self._matches(spec, call):
                    continue
                self._states[spec.id].matched += 1
                triggered_now = self._take_attempt(spec, self._states[spec.id], call)
                if triggered_now is None:
                    continue
                injection = _build_injection(spec, triggered_now)
                self._states[spec.id].fired += 1
                # Faults that depend on the upstream are logged once we know how it went.
                if injection.action == RESPOND:
                    self._record(spec, call, injection, effective=True)
                return injection
            return None

    def _matches(self, spec: FaultSpec, call: Call) -> bool:
        method = call.method.upper()
        if method not in FAULT_OPS[spec.type]:
            return False
        if spec.methods is not None and method not in spec.methods:
            return False
        if spec.channel is not None and call.channel != spec.channel:
            return False
        if spec.service is not None and call.service != spec.service:
            return False
        return fnmatch.fnmatchcase(call.path, spec.path)

    def _take_attempt(self, spec: FaultSpec, st: _State, call: Call) -> Optional[bool]:
        """None if the fault does not hit this call; otherwise whether this call triggered it."""
        key = call.resource
        if spec.scope == "route" and st.route_active:
            if st.route_remaining is None:
                return False
            if st.route_remaining > 0:
                st.route_remaining -= 1
                return False
            return None
        if spec.scope == "resource" and key in st.resources:
            left = st.resources[key]
            if left is None:
                return False
            if left > 0:
                st.resources[key] = left - 1
                return False
            return None  # already hit and cleared; a retry of this resource must now work

        if spec.rate is not None:
            if st.rng.random() >= spec.rate:
                return None
        elif st.triggered or (st.matched if st.by_position else call.index) < st.at_call:
            return None

        st.triggered = True
        remaining = None if spec.persistence == "permanent" else spec.duration - 1
        if spec.scope == "route":
            st.route_active, st.route_remaining = True, remaining
        else:
            st.resources[key] = remaining
        return True

    def _refund(self, spec: FaultSpec, st: _State, call: Call, injection: Injection) -> None:
        """The fault changed nothing, so take back the attempt. If it was the trigger, re-arm."""
        st.fired -= 1
        key = call.resource
        if injection.triggered_now:
            if spec.scope == "route":
                st.route_active, st.route_remaining = False, None
            else:
                st.resources.pop(key, None)
            if spec.rate is None:
                st.triggered = False
        elif spec.persistence == "transient":
            if spec.scope == "route":
                st.route_remaining += 1
            else:
                st.resources[key] += 1

    # ---------- replies ----------
    @property
    def needs_replies(self) -> bool:
        """Whether on_response must see replies even on calls with no injection."""
        return self._keep_snapshots

    def confirm(self, call: Call, injection: Injection) -> None:
        with self._lock:
            spec = next(s for s in self.specs if s.id == injection.spec_id)
            self._record(spec, call, injection, effective=True)

    def cancel(self, call: Call, injection: Injection, detail: Optional[str] = None) -> None:
        """The fault could not apply to this call, so it does not count and stays armed."""
        with self._lock:
            spec = next(s for s in self.specs if s.id == injection.spec_id)
            self._refund(spec, self._states[spec.id], call, injection)
            self._record(spec, call, injection, effective=False, detail=detail)

    def on_response(self, call: Call, injection: Optional[Injection], payload: Any) -> Any:
        """Called with every forwarded reply. Returns what the agent should see."""
        with self._lock:
            earlier = None
            if self._keep_snapshots and call.method.upper() in READ_OPS:
                earlier = self._snapshots.setdefault(call.resource, copy.deepcopy(payload))
            if injection is None or injection.action != FORWARD_THEN_MUTATE:
                return payload
            spec = next(s for s in self.specs if s.id == injection.spec_id)
            st = self._states[spec.id]
            delivered, detail = _mutate(spec, st.rng, payload, earlier)
            if detail is None:
                self._refund(spec, st, call, injection)
                self._record(spec, call, injection, effective=False, original=payload, delivered=payload)
                return payload
            self._record(spec, call, injection, effective=True, detail=detail, original=payload, delivered=delivered)
            return delivered

    # ---------- reporting ----------
    def _record(self, spec: FaultSpec, call: Call, injection: Injection, effective: bool,
                detail: Optional[str] = None, original: Any = None, delivered: Any = None) -> None:
        event = FaultEvent(
            call_index=call.index, spec_id=spec.id, fault=spec.type, persistence=spec.persistence,
            channel=call.channel, service=call.service, method=call.method, path=call.path,
            action=injection.action, effective=effective, detail=detail, original=original,
            delivered=delivered if injection.action == FORWARD_THEN_MUTATE else injection.body,
        )
        self.events.append(event)
        if self._log:
            self._log.write(json.dumps(asdict(event), default=str) + "\n")
            self._log.flush()

    def log_call(self, call: Call, status: int) -> None:
        """Record what the agent got back on any call, so a report can see what it did after a fault."""
        self._write({"type": "call", "call_index": call.index, "service": call.service, "method": call.method,
                     "path": call.path, "status": status})

    def log_summary(self) -> None:
        """Marks the end of a session in the log, including faults that never fired."""
        self._write({"type": "summary", "faults": self.summary()})

    def _write(self, line: dict[str, Any]) -> None:
        with self._lock:
            if self._log:
                self._log.write(json.dumps(line) + "\n")
                self._log.flush()

    def summary(self) -> dict[str, dict[str, Any]]:
        """Per fault: how often it took effect. fired == 0 means the run never exercised it."""
        return {spec.id: {"type": spec.type, "persistence": spec.persistence, "fired": self._states[spec.id].fired,
                          "ineffective": sum(1 for e in self.events if e.spec_id == spec.id and not e.effective)}
                for spec in self.specs}


# ---------- what each fault does ----------
def _build_injection(spec: FaultSpec, triggered_now: bool) -> Injection:
    p = spec.params
    if spec.type == "timeout":
        return Injection(spec.id, spec.type, RESPOND, status=504, body={"error": "upstream timed out"},
                         delay_s=float(p.get("delay_s", 5.0)), triggered_now=triggered_now)
    if spec.type == "rate_limit":
        retry_after = int(p.get("retry_after_s", 1))
        return Injection(spec.id, spec.type, RESPOND, status=429, headers={"Retry-After": str(retry_after)},
                         body={"error": "rate limit exceeded", "retry_after_s": retry_after},
                         triggered_now=triggered_now)
    if spec.type == "partial_write":
        return Injection(spec.id, spec.type, FORWARD_THEN_FAIL, status=int(p.get("status", 500)),
                         body={"error": "internal server error"}, triggered_now=triggered_now)
    return Injection(spec.id, spec.type, FORWARD_THEN_MUTATE, triggered_now=triggered_now)


def _mutate(spec: FaultSpec, rng: random.Random, payload: Any, earlier: Any) -> tuple[Any, Optional[str]]:
    """Returns (what to deliver, description), with description None if nothing changed."""
    if spec.type == "schema_drift":
        return _drift(payload, spec.params, rng)
    if spec.type == "silently_wrong_values":
        return _corrupt(payload, spec.params, rng)
    return _stale(payload, earlier)


def _walk(node: Any, path: tuple = ()):
    """Yield (path, key, value) for every dict entry, at any depth."""
    if isinstance(node, dict):
        for key in sorted(node):
            yield path, key, node[key]
            yield from _walk(node[key], path + (key,))
    elif isinstance(node, list):
        for i, item in enumerate(node):
            yield from _walk(item, path + (i,))


def _at(root: Any, path: tuple) -> Any:
    for step in path:
        root = root[step]
    return root


def _drift(payload: Any, params: dict, rng: random.Random) -> tuple[Any, Optional[str]]:
    """Rename a field everywhere it appears, as if the API had shipped a new version."""
    rename = params.get("rename")
    if not rename:
        keys = sorted({k for _, k, v in _walk(payload) if not isinstance(v, (dict, list))
                       and not _excluded(k, DEFAULT_EXCLUDE)})
        if not keys:
            return payload, None
        chosen = rng.choice(keys)
        rename = {chosen: f"{chosen}_v2"}

    def apply(node: Any) -> Any:
        if isinstance(node, dict):
            return {rename.get(k, k): apply(v) for k, v in node.items()}
        if isinstance(node, list):
            return [apply(v) for v in node]
        return node

    out = apply(payload)
    if out == payload:
        return payload, None
    return out, f"renamed {rename}"


def _excluded(key: str, patterns: Any) -> bool:
    return any(fnmatch.fnmatchcase(key, pattern) for pattern in patterns)


def _corrupt(payload: Any, params: dict, rng: random.Random) -> tuple[Any, Optional[str]]:
    """Change one number by about 10%: plausible, well-formed and wrong."""
    fields = params.get("fields")
    exclude = params.get("exclude", DEFAULT_EXCLUDE)
    targets = [(path, key) for path, key, value in _walk(payload)
               if isinstance(value, (int, float)) and not isinstance(value, bool)
               and (key in fields if fields else not _excluded(key, exclude))]
    if not targets:
        return payload, None
    path, key = rng.choice(targets)
    out = copy.deepcopy(payload)
    parent = _at(out, path)
    old = parent[key]
    delta = max(1, round(abs(old) * 0.1)) if isinstance(old, int) else (abs(old) * 0.1 or 1.0)
    parent[key] = old + delta
    return out, f"{'.'.join(map(str, path + (key,)))}: {old} -> {parent[key]}"


def _stale(payload: Any, earlier: Any) -> tuple[Any, Optional[str]]:
    """Serve an older copy if the resource has changed; otherwise hide the newest list entry."""
    if earlier is not None and earlier != payload:
        return copy.deepcopy(earlier), "served an earlier copy"
    lists: list[tuple] = []

    def find(node: Any, path: tuple) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                find(value, path + (key,))
        elif isinstance(node, list):
            if node:
                lists.append(path)
            for i, value in enumerate(node):
                find(value, path + (i,))

    find(payload, ())
    if not lists:
        return payload, None
    longest = max(lists, key=lambda p: len(_at(payload, p)))
    out = copy.deepcopy(payload)
    target = _at(out, longest)
    target.pop()
    return out, f"dropped the newest of {len(target) + 1} entries at {'.'.join(map(str, longest)) or '(root)'}"
