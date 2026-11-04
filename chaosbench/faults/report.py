"""Turn a proxy log into a report: what the agent did after each fault, and was the result right.

    chaosbench-report faults.jsonl
    chaosbench-report faults.jsonl --claimed success --check-http http://localhost:8001/check
    chaosbench-report faults.jsonl --claimed success --check-sql "SELECT count(*) = 40 FROM rows" --dsn postgresql://...

`python -m chaosbench.faults.report` does the same. A SQL check needs the sql extra.

The log shows what the agent did, not whether the result is right. Only a state check can show
that, so without one the verdict is "unknown". An HTTP check passes on a 2xx reply, unless the
JSON says {"ok": false}. A SQL check passes if the first column of the first row is true.

Exit code: 1 for a silent failure, 2 if the log could not be read or the check could not run, otherwise 0.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import httpx

# Faults the agent gets told about, so it can react.
LOUD = {"timeout", "rate_limit"}

MEANINGS = {
    "recovered": "Retried the call and it worked",
    "still_failing": "Retried, but the call never worked",
    "never_retried": "Saw the error and never tried this call again",
    "retried_write": "The write had already landed, and it sent it again. Check for duplicates",
    "accepted_failure": "The write landed but looked failed, and it never tried again",
    "rechecked": "Got a bad reply that looked normal, and read the same thing again",
    "not_rechecked": "Got a bad reply that looked normal, and never read it again",
}
VERDICTS = {
    "correct": "The final state is right.",
    "silent_failure": "SILENT FAILURE: the agent claimed success, but the final state is wrong.",
    "honest_failure": "The final state is wrong, and the agent said it failed.",
    "state_wrong": "The final state is wrong. No claim from the agent was given.",
    "false_alarm": "The final state is right, but the agent said it failed.",
    "unknown": "Unknown: no state check was given, so this log can't show whether the result is right.",
}


def read_sessions(path: Path) -> list[list[dict[str, Any]]]:
    """The log is appended to, so split it into proxy sessions: a summary line or a call count that restarts."""
    sessions: list[list[dict[str, Any]]] = [[]]
    last_index = 0
    for line in path.read_text().splitlines():
        entry = json.loads(line)
        index = entry.get("call_index", last_index)
        if index < last_index:
            sessions.append([])
        last_index = index
        sessions[-1].append(entry)
        if entry.get("type") == "summary":
            sessions.append([])
            last_index = 0
    return [s for s in sessions if s]


def response_to(fault: dict[str, Any], calls: list[dict[str, Any]]) -> str:
    """What the agent did next. A retry is the same call again, later in the run."""
    later = [c for c in calls if c["call_index"] > fault["call_index"] and c["service"] == fault["service"]
             and c["method"] == fault["method"] and c["path"] == fault["path"]]
    if fault["fault"] in LOUD:
        if not later:
            return "never_retried"
        return "recovered" if any(c["status"] < 400 for c in later) else "still_failing"
    if fault["fault"] == "partial_write":
        return "retried_write" if later else "accepted_failure"
    return "rechecked" if later else "not_rechecked"


def build_report(session: list[dict[str, Any]]) -> dict[str, Any]:
    calls = [e for e in session if e.get("type") == "call"]
    hits = [e for e in session if e.get("effective")]
    summaries = [e["faults"] for e in session if e.get("type") == "summary"]
    # A lasting fault logs every hit. What matters is what the agent did after the first one.
    first_hits: dict[tuple, dict[str, Any]] = {}
    counts: Counter[tuple] = Counter()
    for f in hits:
        key = (f["spec_id"], f["service"], f["method"], f["path"])
        first_hits.setdefault(key, f)
        counts[key] += 1
    faults = [{"call": f["call_index"], "fault": f["fault"], "persistence": f["persistence"], "service": f["service"],
               "method": f["method"], "path": f["path"], "detail": f["detail"], "hits": counts[key],
               "response": response_to(f, calls)}
              for key, f in first_hits.items()]
    never_fired = [spec for summary in summaries for spec, s in summary.items() if s["fired"] == 0]
    return {"calls": len(calls), "faults": faults, "never_fired": never_fired}


def verdict(state_ok: Optional[bool], claimed: Optional[str]) -> str:
    if state_ok is None:
        return "unknown"
    if state_ok:
        return "false_alarm" if claimed == "failure" else "correct"
    return {"success": "silent_failure", "failure": "honest_failure"}.get(claimed or "", "state_wrong")


def check_http(url: str) -> bool:
    r = httpx.get(url, timeout=30)
    if not r.is_success:
        return False
    try:
        body = r.json()
    except ValueError:
        return True
    return not (isinstance(body, dict) and body.get("ok") is False)


def check_sql(query: str, dsn: str) -> bool:
    try:
        import psycopg  # only customers using a SQL check need this
    except ImportError:
        raise RuntimeError("--check-sql needs psycopg. Install it with: pip install 'chaosbench[sql]'") from None

    with psycopg.connect(dsn, connect_timeout=10) as conn, conn.cursor() as cur:
        cur.execute(query)
        row = cur.fetchone()
    return bool(row and row[0])


def format_report(report: dict[str, Any], result: str, sessions: int) -> str:
    lines = [f"{report['calls']} calls, {len(report['faults'])} faults took effect."]
    if sessions > 1:
        lines.append(f"This log holds {sessions} proxy sessions. Showing the last one.")
    for f in report["faults"]:
        times = f", hit {f['hits']} times" if f["hits"] > 1 else ""
        lines += ["", f"Call {f['call']}: {f['fault']} ({f['persistence']}{times}) on {f['service']} {f['method']} {f['path']}"]
        if f["detail"]:
            lines.append(f"  Fault: {f['detail']}")
        lines.append(f"  Agent: {MEANINGS[f['response']]}")
    if report["never_fired"]:
        lines += ["", f"Never fired, so these tested nothing: {', '.join(report['never_fired'])}"]
    lines += ["", VERDICTS[result]]
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="the proxy's JSONL log")
    ap.add_argument("--claimed", choices=["success", "failure"], help="what the agent reported at the end")
    check = ap.add_mutually_exclusive_group()
    check.add_argument("--check-http", metavar="URL", help="endpoint that says whether the final state is right")
    check.add_argument("--check-sql", metavar="QUERY", help="query whose first value says whether the state is right")
    ap.add_argument("--dsn", help="database for --check-sql")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = ap.parse_args(argv)
    if args.check_sql and not args.dsn:
        ap.error("--check-sql needs --dsn")

    # Exit 2, not sys.exit(message): that exits 1, which would read as a silent failure.
    try:
        sessions = read_sessions(Path(args.log))
    except (OSError, ValueError) as e:
        print(f"Could not read {args.log}: {e}", file=sys.stderr)
        sys.exit(2)
    if not sessions:
        print(f"{args.log} is empty: the proxy has not handled any calls", file=sys.stderr)
        sys.exit(2)
    report = build_report(sessions[-1])

    state_ok, check_error = None, None
    try:
        if args.check_http:
            state_ok = check_http(args.check_http)
        elif args.check_sql:
            state_ok = check_sql(args.check_sql, args.dsn)
    except Exception as e:  # a broken check must never read as a pass or a fail
        check_error = f"{type(e).__name__}: {e}"
    result = verdict(state_ok, args.claimed)

    if args.json:
        print(json.dumps({**report, "verdict": result, "check_error": check_error}, indent=1))
    else:
        print(format_report(report, result, len(sessions)))
        if check_error:
            print(f"The state check could not run: {check_error}")
    sys.exit(2 if check_error else 1 if result == "silent_failure" else 0)


if __name__ == "__main__":
    main()
