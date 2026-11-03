"""Fault adapter for a text-returning SQL tool. Benchmark only; customers use the HTTP proxy.

`execute` runs the statement and returns the tool's text: JSON on success (with columns and rows
for queries), or text starting with "ERROR" on failure.
"""

from __future__ import annotations

import json
import re
import time
from typing import Callable

from .engine import FORWARD_THEN_FAIL, FORWARD_THEN_MUTATE, RESPOND, Call, FaultEngine

WRITE_WORDS = re.compile(r"\b(insert|update|delete|truncate|drop|alter|create|grant|revoke|merge|copy)\b", re.I)
RESPOND_ERRORS = {
    "timeout": "ERROR: canceling statement due to statement timeout",
    "rate_limit": "ERROR: sorry, too many clients already",
}
LOST_CONNECTION = "ERROR: server closed the connection unexpectedly"


def classify(query: str) -> str:
    """READ or WRITE, ignoring string literals and comments so 'update' in a value does not count."""
    text = re.sub(r"'(?:[^']|'')*'", "''", query)
    text = re.sub(r"--[^\n]*|/\*.*?\*/", " ", text, flags=re.S)
    return "WRITE" if WRITE_WORDS.search(text) else "READ"


def run_with_faults(engine: FaultEngine, query: str, execute: Callable[[str], str],
                    sleep: Callable[[float], None] = time.sleep) -> str:
    call = Call(service="postgres", method=classify(query), path=query, channel="sql")
    injection = engine.decide(call)

    if injection and injection.action == RESPOND:
        sleep(injection.delay_s)
        return RESPOND_ERRORS[injection.fault]

    out = execute(query)
    if out.startswith("ERROR"):
        if injection:
            engine.cancel(call, injection, "the statement itself failed")
        return out
    if injection and injection.action == FORWARD_THEN_FAIL:
        engine.confirm(call, injection)  # committed, but the agent is told the connection dropped
        return LOST_CONNECTION
    if injection is None and not engine.needs_replies:
        return out

    reply = json.loads(out)
    columns = reply.get("columns")
    if columns is None or len(set(columns)) != len(columns):
        # Writes have no rows, and duplicate column names cannot round-trip through row dicts.
        if injection and injection.action == FORWARD_THEN_MUTATE:
            engine.cancel(call, injection, "reply has no usable rows")
        return out

    # The engine alters named fields, so hand it rows as dicts and turn them back afterwards.
    payload = {"rows": [dict(zip(columns, row)) for row in reply["rows"]]}
    delivered = engine.on_response(call, injection, payload)
    if delivered is payload:
        return out
    rows = delivered["rows"]
    new_columns = list(rows[0]) if rows else columns
    return json.dumps({**reply, "columns": new_columns, "rows": [[row[c] for c in new_columns] for row in rows]})
