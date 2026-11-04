"""Fault proxy for MCP tool servers that run over stdio.

Point your agent's MCP client at this command in place of the server, and it starts the real
server itself:

    chaosbench-mcp --config faults.json -- npx some-mcp-server --its-args

Tool calls go through the same fault engine as the HTTP proxy, and the log works with the same
report. Everything else passes through byte for byte.

Faults need to know which tools only read. A tool counts as a write unless `read_tools` lists it
or the server marks it readOnlyHint, the same default the MCP spec uses. List `write_tools` too if
the server's hints are wrong: the config wins. A tool error comes back with isError set, as a real
one would, so the agent can see and react to it.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import signal
import subprocess
import sys
import threading
from typing import Any, BinaryIO, Callable, Optional

from .engine import FORWARD_THEN_FAIL, FORWARD_THEN_MUTATE, RESPOND, Call, FaultEngine, load_specs

CONFIG_FIELDS = {"service", "seed", "log", "expected_calls", "faults", "read_tools", "write_tools"}


def _matches(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


def _tool_error(request_id: Any, body: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": {"content": [{"type": "text", "text": json.dumps(body)}], "isError": True}}


def _json_payload(result: dict[str, Any]) -> Optional[Any]:
    """The tool's data, from structuredContent or else from its first JSON text block. None if neither."""
    if result.get("structuredContent") is not None:
        return result["structuredContent"]
    for block in result.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            try:
                return json.loads(block["text"])
            except (ValueError, KeyError, TypeError):
                continue
    return None


def _with_payload(result: dict[str, Any], original: Any, delivered: Any) -> dict[str, Any]:
    """The result with its data replaced, everywhere that data appears."""
    out = dict(result)
    if out.get("structuredContent") is not None:
        out["structuredContent"] = delivered
    blocks = []
    for block in out.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            try:
                if json.loads(block["text"]) == original:
                    block = {**block, "text": json.dumps(delivered)}
            except (ValueError, KeyError, TypeError):
                pass
        blocks.append(block)
    if "content" in out:
        out["content"] = blocks
    return out


class McpProxy:
    def __init__(self, engine: FaultEngine, send_to_client: Callable[[bytes], None], send_to_server: Callable[[bytes], None],
                 service: str = "mcp", read_tools: Optional[list[str]] = None, write_tools: Optional[list[str]] = None):
        self.engine, self.service = engine, service
        self._to_client, self._to_server = send_to_client, send_to_server
        self.read_tools, self.write_tools = read_tools or [], write_tools or []
        self._read_only: set[str] = set()
        self._lists: set[Any] = set()
        self._pending: dict[Any, tuple[Call, Any]] = {}
        self._lock = threading.Lock()
        self._timers: list[threading.Timer] = []

    def method_for(self, tool: str) -> str:
        if _matches(tool, self.write_tools):
            return "WRITE"
        if _matches(tool, self.read_tools):
            return "READ"
        with self._lock:
            return "READ" if tool in self._read_only else "WRITE"

    def _reply(self, message: dict[str, Any]) -> None:
        self._to_client(json.dumps(message).encode() + b"\n")

    def from_client(self, line: bytes) -> None:
        message = _parse(line)
        if message is None or "id" not in message or "method" not in message:
            return self._to_server(line)
        if message["method"] == "tools/list":
            with self._lock:
                self._lists.add(message["id"])
            return self._to_server(line)
        if message["method"] != "tools/call" or not isinstance(message.get("params"), dict):
            return self._to_server(line)
        params = message["params"]
        tool, args = str(params.get("name")), params.get("arguments")
        path = f"{tool} {json.dumps(args, sort_keys=True)}" if args else tool
        call = Call(service=self.service, method=self.method_for(tool), path=path, channel="mcp")
        injection = self.engine.decide(call)
        if injection and injection.action == RESPOND:
            return self._respond_later(message["id"], call, injection)
        with self._lock:
            self._pending[message["id"]] = (call, injection)
        self._to_server(line)

    def _respond_later(self, request_id: Any, call: Call, injection: Any) -> None:
        def respond() -> None:
            self.engine.log_call(call, injection.status)
            self._reply(_tool_error(request_id, injection.body))
        if not injection.delay_s:
            return respond()
        timer = threading.Timer(injection.delay_s, respond)
        timer.daemon = True
        with self._lock:
            self._timers.append(timer)
        timer.start()

    def from_server(self, line: bytes) -> None:
        message = _parse(line)
        if message is None or "id" not in message or "method" in message:
            return self._to_client(line)
        with self._lock:
            is_list = message["id"] in self._lists
            self._lists.discard(message["id"])
            pending = self._pending.pop(message["id"], None)
        if is_list:
            self._learn_tools(message)
        if pending is None:
            return self._to_client(line)
        call, injection = pending
        result = message.get("result")
        if not isinstance(result, dict) or result.get("isError"):
            if injection:
                self.engine.cancel(call, injection, "the tool itself returned an error")
            self.engine.log_call(call, 500)
            return self._to_client(line)
        if injection and injection.action == FORWARD_THEN_FAIL:
            self.engine.confirm(call, injection)  # it really ran, but the agent is told it failed
            self.engine.log_call(call, injection.status)
            return self._reply(_tool_error(message["id"], injection.body))
        self.engine.log_call(call, 200)
        if injection is None and not self.engine.needs_replies:
            return self._to_client(line)
        payload = _json_payload(result)
        if payload is None:
            if injection and injection.action == FORWARD_THEN_MUTATE:
                self.engine.cancel(call, injection, "reply is not JSON")
            return self._to_client(line)
        delivered = self.engine.on_response(call, injection, payload)
        if delivered is payload:
            return self._to_client(line)
        self._reply({**message, "result": _with_payload(result, payload, delivered)})

    def _learn_tools(self, message: dict[str, Any]) -> None:
        result = message.get("result")
        tools = result.get("tools") if isinstance(result, dict) else None
        with self._lock:
            for tool in tools if isinstance(tools, list) else []:
                if isinstance(tool, dict) and isinstance(tool.get("annotations"), dict) and tool["annotations"].get("readOnlyHint") is True:
                    self._read_only.add(str(tool.get("name")))

    def cancel_timers(self) -> None:
        with self._lock:
            for timer in self._timers:
                timer.cancel()


def _parse(line: bytes) -> Optional[dict[str, Any]]:
    try:
        message = json.loads(line)
    except ValueError:
        return None
    return message if isinstance(message, dict) else None


def load_config(raw: dict[str, Any]) -> dict[str, Any]:
    unknown = set(raw) - CONFIG_FIELDS
    if unknown:
        raise ValueError(f"unknown config fields: {sorted(unknown)}")
    engine = FaultEngine(load_specs(raw.get("faults", [])), expected_calls=raw.get("expected_calls"),
                         seed=raw.get("seed", 0), log_path=raw.get("log"))
    return {"engine": engine, "service": raw.get("service", "mcp"), "read_tools": raw.get("read_tools"), "write_tools": raw.get("write_tools")}


def _writer(stream: BinaryIO) -> Callable[[bytes], None]:
    lock = threading.Lock()

    def write(data: bytes) -> None:
        with lock:
            try:
                stream.write(data if data.endswith(b"\n") else data + b"\n")
                stream.flush()
            except (BrokenPipeError, ValueError):
                pass  # the other side has gone, and the main loop will notice
    return write


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Fault-injecting proxy for a stdio MCP server.")
    ap.add_argument("--config", required=True, help="path to a JSON config file")
    ap.add_argument("server", nargs=argparse.REMAINDER, help="-- then the command that starts the real server")
    args = ap.parse_args(argv)
    command = args.server[1:] if args.server[:1] == ["--"] else args.server
    if not command:
        sys.exit("chaosbench-mcp: give the server command after --")
    try:
        with open(args.config) as f:
            settings = load_config(json.load(f))
    except (OSError, ValueError) as e:
        sys.exit(f"chaosbench-mcp: could not start with {args.config}: {e}")
    engine = settings.pop("engine")
    try:
        child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    except OSError as e:
        engine.close()
        sys.exit(f"chaosbench-mcp: could not start the server: {e}")
    proxy = McpProxy(engine, _writer(sys.stdout.buffer), _writer(child.stdin), **settings)

    def read_client() -> None:
        for line in sys.stdin.buffer:
            proxy.from_client(line)
        child.stdin.close()

    signal.signal(signal.SIGTERM, lambda *_: child.terminate())
    threading.Thread(target=read_client, daemon=True).start()
    try:
        for line in child.stdout:
            proxy.from_server(line)
    finally:
        proxy.cancel_timers()
        code = child.wait()
        engine.log_summary()
        # stdout belongs to the protocol, so the summary goes to stderr.
        print(json.dumps(engine.summary(), indent=2), file=sys.stderr)
        engine.close()
    sys.stdout.flush()
    sys.stderr.flush()
    # The client thread may be blocked reading stdin, and a normal exit would crash waiting for it.
    os._exit(code if code > 0 else 0)


if __name__ == "__main__":
    main()
