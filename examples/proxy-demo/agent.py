"""A scripted stand-in for your agent: add up every order and save the total.

It retries when it's told to slow down, but it trusts every reply that looks normal.
It prints "success" or "failure" last, which is what it claims, the way an agent would.
"""

import sys
import time

import httpx

api = httpx.Client(base_url=sys.argv[1], timeout=10)


def get(path):
    for _ in range(5):
        r = api.get(path)
        if r.status_code != 429:
            r.raise_for_status()
            return r.json()
        wait = float(r.json().get("retry_after_s", 1))
        print(f"agent: {path} was rate limited, retrying in {wait:g} s", file=sys.stderr)
        time.sleep(wait)
    raise RuntimeError(f"{path} kept failing")


try:
    amounts = [get(f"/orders/{i}")["amount_cents"] for i in get("/orders")["ids"]]
    api.put("/summary", json={"total_cents": sum(amounts)}).raise_for_status()
    print(f"agent: saved a total of {sum(amounts)} cents from {len(amounts)} orders", file=sys.stderr)
    print("success")
except Exception as e:
    print(f"agent: gave up: {e}", file=sys.stderr)
    print("failure")
