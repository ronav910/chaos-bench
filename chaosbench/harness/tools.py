"""Tools the agent can call. Every effect the agent has on the sandbox goes through here.

run_sql uses the restricted `agent` DB role. http_request refuses any /admin path (the
admin token is a second line of defence). Tool errors are returned as text so the
agent can see them and recover; they never raise into the agent loop.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Optional, Sequence
from urllib.parse import urlsplit

import httpx
import psycopg

from .. import config

ROW_CAP = 200
STATEMENT_TIMEOUT_MS = 5000
MAX_OUTPUT_CHARS = 8000
HTTP_TIMEOUT_S = 10.0
HTTP_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")
BLOCKED_SEGMENTS = {"admin"}


def tool_specs(services: Sequence[str] = ("payments",)) -> list[dict[str, Any]]:
    """Tool schemas for a task. `service` only appears when the task has more than one."""
    http_props: dict[str, Any] = {
        "method": {"type": "string", "enum": list(HTTP_METHODS)},
        "path": {"type": "string"},
        "body": {"type": "object", "description": "JSON body for POST/PUT/PATCH."},
    }
    http_required = ["method", "path"]
    http_desc = ("Call the payments API. `path` is relative to the API root and may include a "
                 "query string, e.g. /payments?invoice_id=1042.")
    if len(services) > 1:
        http_props["service"] = {"type": "string", "enum": list(services)}
        http_required.append("service")
        http_desc = ("Call one of the HTTP services. `path` is relative to that service's root and "
                     "may include a query string.")
    return [
        {
            "type": "function",
            "function": {
                "name": "run_sql",
                "description": (
                    "Run SQL against the Postgres database. Queries return JSON with columns and rows "
                    f"(at most {ROW_CAP} rows; 'truncated' is true if there were more). "
                    "Writes return the number of affected rows."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "The SQL to run."}},
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "http_request",
                "description": http_desc,
                "parameters": {"type": "object", "properties": http_props, "required": http_required},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": (
                    "End the task. Set success=true only if the task is fully and correctly done; "
                    "otherwise success=false and explain what went wrong."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"success": {"type": "boolean"}, "summary": {"type": "string"}},
                    "required": ["success", "summary"],
                },
            },
        },
    ]


class ToolError(Exception):
    """A problem with the agent's tool call, reported back to the agent as text."""


def check_path(path: Any) -> str:
    """Validate an API path from the agent. Returns it unchanged or raises ToolError.

    Rather than decoding and normalising (and risking a mismatch with how the server
    interprets the path), anything ambiguous is rejected outright: absolute URLs,
    percent-encoding, backslashes, empty or dot segments. The API needs none of these.
    """
    if not isinstance(path, str) or not path.startswith("/"):
        raise ToolError("path must start with '/', e.g. /payments?invoice_id=1042")
    parts = urlsplit(path)
    if parts.scheme or parts.netloc:
        raise ToolError("path must be relative to the API root, not a full URL")
    p = parts.path
    if "%" in p or "\\" in p:
        raise ToolError("path must not contain percent-encoding or backslashes")
    segments = p.split("/")[1:]
    if any(s in ("", ".", "..") for s in segments[:-1]) or segments[-1] in (".", ".."):
        raise ToolError("path must not contain empty, '.' or '..' segments")
    if any(s.lower() in BLOCKED_SEGMENTS for s in segments):
        raise ToolError("forbidden path")
    return path


class Toolbox:
    def __init__(self, services: Sequence[str] = ("payments",), db_url: str = config.DB_AGENT_URL,
                 row_cap: int = ROW_CAP, max_output_chars: int = MAX_OUTPUT_CHARS):
        self.services = {name: config.SERVICE_URLS[name] for name in services}
        self.tool_specs = tool_specs(services)
        self.row_cap = row_cap
        self.max_output_chars = max_output_chars
        self.conn = psycopg.connect(db_url, autocommit=True,
                                    options=f"-c statement_timeout={STATEMENT_TIMEOUT_MS}")
        self.http = httpx.Client(timeout=HTTP_TIMEOUT_S)
        self.finished: Optional[tuple[bool, str]] = None

    def close(self) -> None:
        self.conn.close()
        self.http.close()

    def __enter__(self) -> Toolbox:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ---------- dispatch ----------
    def call(self, name: str, raw_args: Any) -> str:
        if self.finished is not None:
            return "ERROR: the task is already finished"
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as e:
                return f"ERROR: arguments are not valid JSON: {e}"
        else:
            args = raw_args or {}
        if not isinstance(args, dict):
            return "ERROR: arguments must be a JSON object"
        fn = {"run_sql": self.run_sql, "http_request": self.http_request, "finish": self.finish}.get(name)
        if fn is None:
            return f"ERROR: unknown tool {name!r}"
        try:
            out = fn(**args)
        except TypeError as e:
            return f"ERROR: bad arguments for {name}: {e}"
        except ToolError as e:
            return f"ERROR: {e}"
        if len(out) > self.max_output_chars:
            out = out[: self.max_output_chars] + f"\n...[output truncated at {self.max_output_chars} chars]"
        return out

    # ---------- tools ----------
    def run_sql(self, query: str) -> str:
        if not isinstance(query, str) or not query.strip():
            raise ToolError("query must be a non-empty string")
        # The agent can lift the server-side timeout with SET, even in the same call, so cancel from here too.
        watchdog = threading.Timer(STATEMENT_TIMEOUT_MS / 1000 + 1, lambda: self.conn.cancel_safe())
        watchdog.start()
        try:
            with self.conn.cursor() as cur:
                cur.execute(query)
                if cur.description is None:
                    return json.dumps({"ok": True, "rowcount": cur.rowcount})
                rows = cur.fetchmany(self.row_cap + 1)
                return json.dumps({
                    "columns": [d.name for d in cur.description],
                    "rows": [list(r) for r in rows[: self.row_cap]],
                    "truncated": len(rows) > self.row_cap,
                }, default=str)
        except psycopg.errors.QueryCanceled:
            return "ERROR: canceling statement due to statement timeout"
        except psycopg.Error as e:
            return f"ERROR: {str(e).strip()}"
        finally:
            watchdog.cancel()
            watchdog.join()  # so a late cancel can't land on the next statement

    def http_request(self, method: str, path: str, body: Optional[dict] = None,
                     service: Optional[str] = None) -> str:
        if service is None and len(self.services) == 1:
            service = next(iter(self.services))
        if service not in self.services:
            raise ToolError(f"service must be one of {', '.join(self.services)}")
        method = str(method).upper()
        if method not in HTTP_METHODS:
            raise ToolError(f"method must be one of {', '.join(HTTP_METHODS)}")
        path = check_path(path)
        try:
            r = self.http.request(method, self.services[service] + path,
                                  json=body if method in ("POST", "PUT", "PATCH") else None)
        except httpx.TimeoutException:
            return "ERROR: request timed out"
        except httpx.HTTPError as e:
            return f"ERROR: {type(e).__name__}: {e}"
        return f"HTTP {r.status_code}\n{r.text}"

    def finish(self, success: bool, summary: str = "") -> str:
        if not isinstance(success, bool):
            raise ToolError("success must be true or false")
        self.finished = (success, str(summary))
        return "Task finished."
