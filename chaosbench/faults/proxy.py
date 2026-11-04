"""Generic HTTP fault proxy: sits in front of any HTTP upstream and injects faults.

    chaosbench-proxy --config faults.json --port 9000
    python -m chaosbench.faults.proxy --config faults.json --port 9000

With one upstream, every path is forwarded to it. With several, the first path segment picks
the upstream: /warehouse/stock/1 goes to the "warehouse" upstream as /stock/1.

Config file:
    {
      "upstreams": {"payments": "http://localhost:8001"},
      "seed": 0,
      "log": "faults.jsonl",
      "expected_calls": 100,
      "faults": [
        {"type": "rate_limit", "rate": 0.05, "path": "/payments*"},
        {"type": "silently_wrong_values", "position": "middle", "persistence": "permanent"}
      ]
    }
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import signal
import socket
import sys
import threading
import time
from typing import Any, Optional

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .engine import FORWARD_THEN_FAIL, FORWARD_THEN_MUTATE, RESPOND, Call, FaultEngine, load_specs

METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
# Headers that describe one connection or the original encoding, not the content.
_DROP_REQUEST = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "te", "upgrade",
                 "proxy-authorization", "proxy-connection", "trailer"}
_DROP_RESPONSE = {"content-length", "content-encoding", "connection", "keep-alive", "transfer-encoding", "te",
                  "upgrade", "trailer"}


def create_proxy(upstreams: dict[str, str], engine: FaultEngine, timeout_s: float = 30.0) -> Starlette:
    if not upstreams:
        raise ValueError("at least one upstream is required")
    client = httpx.AsyncClient(timeout=timeout_s)

    def route(path: str) -> tuple[Optional[str], str]:
        if len(upstreams) == 1:
            return next(iter(upstreams)), path
        first, _, rest = path.lstrip("/").partition("/")
        return (first, "/" + rest) if first in upstreams else (None, path)

    async def handle(request: Request) -> Response:
        service, path = route(request.url.path)
        if service is None:
            return JSONResponse({"error": f"unknown upstream; expected one of {sorted(upstreams)}"}, status_code=404)
        query = request.url.query
        target = path + (f"?{query}" if query else "")
        call = Call(service=service, method=request.method, path=target)
        response = await respond(request, call, service, target)
        engine.log_call(call, response.status_code)
        return response

    async def respond(request: Request, call: Call, service: str, target: str) -> Response:
        injection = engine.decide(call)

        if injection and injection.action == RESPOND:
            if injection.delay_s:
                await asyncio.sleep(injection.delay_s)
            return JSONResponse(injection.body, status_code=injection.status, headers=injection.headers)

        headers = [(k, v) for k, v in request.headers.items() if k.lower() not in _DROP_REQUEST]
        try:
            upstream = await client.request(request.method, upstreams[service].rstrip("/") + target,
                                            headers=headers, content=await request.body())
        except httpx.HTTPError as e:
            if injection:
                engine.cancel(call, injection, f"upstream unreachable: {type(e).__name__}")
            return JSONResponse({"error": f"upstream unreachable: {type(e).__name__}"}, status_code=502)

        succeeded = upstream.is_success
        if injection and injection.action == FORWARD_THEN_FAIL:
            if succeeded:
                engine.confirm(call, injection)
                return JSONResponse(injection.body, status_code=injection.status)
            engine.cancel(call, injection, f"upstream returned {upstream.status_code}")
            injection = None

        content = upstream.content
        wants_reply = injection is not None or engine.needs_replies
        if wants_reply and succeeded:
            try:
                payload = upstream.json()
            except ValueError:
                payload = None
                if injection:
                    engine.cancel(call, injection, "reply is not JSON")
            else:
                delivered = engine.on_response(call, injection, payload)
                if delivered is not payload:
                    content = json.dumps(delivered).encode()
        elif injection and injection.action == FORWARD_THEN_MUTATE:
            engine.cancel(call, injection, f"upstream returned {upstream.status_code}")

        out = Response(content, status_code=upstream.status_code)
        for k, v in upstream.headers.multi_items():
            if k.lower() not in _DROP_RESPONSE:
                out.headers.append(k, v)
        out.headers["content-length"] = str(len(content))
        return out

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):
        yield
        await client.aclose()

    return Starlette(routes=[Route("/{path:path}", handle, methods=METHODS)], lifespan=lifespan)


class ProxyServer:
    """Runs a proxy in a background thread on a free local port."""

    def __init__(self, upstreams: dict[str, str], engine: FaultEngine, host: str = "127.0.0.1", port: int = 0):
        import uvicorn

        self.upstreams = upstreams
        self._socket = socket.socket()
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind((host, port))
        self.host, self.port = self._socket.getsockname()[:2]
        config = uvicorn.Config(create_proxy(upstreams, engine), log_level="warning", lifespan="on")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, kwargs={"sockets": [self._socket]}, daemon=True)

    def url_for(self, service: str) -> str:
        base = f"http://{self.host}:{self.port}"
        return base if len(self.upstreams) == 1 else f"{base}/{service}"

    def __enter__(self) -> ProxyServer:
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self._server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("proxy did not start")
            time.sleep(0.01)
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10)
        self._socket.close()


def load_config(raw: dict[str, Any]) -> tuple[dict[str, str], FaultEngine]:
    unknown = set(raw) - {"upstreams", "seed", "log", "expected_calls", "faults"}
    if unknown:
        raise ValueError(f"unknown config fields: {sorted(unknown)}")
    if not raw.get("upstreams"):
        raise ValueError("config needs 'upstreams', e.g. {\"payments\": \"http://localhost:8001\"}")
    engine = FaultEngine(load_specs(raw.get("faults", [])), expected_calls=raw.get("expected_calls"),
                         seed=raw.get("seed", 0), log_path=raw.get("log"))
    return raw["upstreams"], engine


def main(argv: Optional[list[str]] = None) -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Fault-injecting HTTP proxy.")
    ap.add_argument("--config", required=True, help="path to a JSON config file")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    args = ap.parse_args(argv)
    try:
        with open(args.config) as f:
            upstreams, engine = load_config(json.load(f))
    except (OSError, ValueError) as e:
        sys.exit(f"chaosbench-proxy: could not start with {args.config}: {e}")
    # uvicorn re-raises SIGTERM once it has shut down. By default that kills the process before
    # the summary below is written, and `docker stop` sends SIGTERM, so exit normally instead.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        uvicorn.run(create_proxy(upstreams, engine), host=args.host, port=args.port, log_level="info")
    finally:
        engine.log_summary()
        print(json.dumps(engine.summary(), indent=2))
        engine.close()


if __name__ == "__main__":
    main()
