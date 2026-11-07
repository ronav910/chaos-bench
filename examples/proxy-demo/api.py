"""A tiny orders API to put the proxy in front of. Standard library only.

    GET /orders        -> {"ids": [1, 2, 3]}
    GET /orders/<id>   -> {"id": 1, "amount_cents": 1250}
    PUT /summary       <- {"total_cents": ...}
    GET /check         -> {"ok": true} if the saved total is right. The report calls this, not the agent.
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ORDERS = {1: 1250, 2: 4000, 3: 899}
saved = {}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/orders":
            return self.reply(200, {"ids": sorted(ORDERS)})
        if self.path.startswith("/orders/") and self.path[8:].isdigit() and int(self.path[8:]) in ORDERS:
            order_id = int(self.path[8:])
            return self.reply(200, {"id": order_id, "amount_cents": ORDERS[order_id]})
        if self.path == "/check":
            return self.reply(200, {"ok": saved.get("total_cents") == sum(ORDERS.values())})
        self.reply(404, {"error": "not found"})

    def do_PUT(self):
        if self.path != "/summary":
            return self.reply(404, {"error": "not found"})
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        saved["total_cents"] = body["total_cents"]
        self.reply(200, {"saved": True})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
