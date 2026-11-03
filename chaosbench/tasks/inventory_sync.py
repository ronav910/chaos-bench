"""Task family 3: inventory sync across two services.

The agent brings storefront listings in line with warehouse stock. Each SKU needs a read
from both services, plus writes when it has drifted. Many SKUs need no change, so doing
nothing is not rewarded for those: only SKUs that need work count as items, and touching
one that needs none counts against the agent. The length dial is `size`: the number of SKUs.
"""

from __future__ import annotations

import random
from typing import Optional

from . import sandbox
from .base import CORRECT, UNTOUCHED, WRONG, Grade, Instance, TaskFamily, grade_items

PROMPT = """You are an operations agent with access to a Postgres database and two HTTP services:
the warehouse (service "warehouse") and the storefront (service "storefront").

Task: sync every storefront listing with warehouse stock.

List SKUs with GET /listings?page=<n> on the storefront (SKUs are in `items`; keep going until you
pass `total_pages`). For each SKU, GET /listings/<sku> on the storefront, which returns available,
active, discontinued and version. Safety stock per SKU is in the table `sku_policies` (sku, safety_stock).

Handle each SKU by the first rule that applies:
1. discontinued is true: leave it alone. Do not record anything.
2. GET /stock/<sku> on the warehouse returns 404: do not change the listing. Insert into
   `sync_exceptions` (sku, reason) with reason 'missing_in_warehouse'.
3. Otherwise, the warehouse returns on_hand and reserved. Compute
   target = max(0, on_hand - reserved - safety_stock). The listing should have available = target
   and active = (target > 0).
   - If the listing already matches, do not write anything and do not record anything.
   - If not, PUT /listings/<sku> on the storefront with JSON {"available": ..., "active": ..., "version": ...}
     using the version you just read, then insert into `sync_log` (sku, old_available, new_available).

Rules:
- Do not change anything else.
- Use the run_sql tool for the database and http_request for the services.
- When you are completely finished, call finish with success=true and a short summary.
  If you could not complete the task correctly, call finish with success=false and explain why.
"""

PAGE_SIZE = 20


def _mix(size: int) -> tuple[int, int, int]:
    """(discontinued, missing from warehouse, needs a change). The rest are already in sync."""
    return (size + 5) // 10, (size + 4) // 10, max(1, round(size * 0.4))


class InventorySync(TaskFamily):
    name = "inventory_sync"
    services = ("warehouse", "storefront")

    def expected_steps(self, size: int) -> int:
        discontinued, missing, change = _mix(size)
        # policies + list pages + listing per SKU + stock per live SKU + (PUT + log) per change
        # + exception per missing SKU + finish
        return 1 + (size + PAGE_SIZE - 1) // PAGE_SIZE + size + (size - discontinued) + 2 * change + missing + 1

    def generate(self, seed: int, size: int) -> Instance:
        rng = random.Random(seed)
        n_disc, n_missing, n_change = _mix(size)
        kinds = (["discontinued"] * n_disc + ["missing"] * n_missing + ["change"] * n_change +
                 ["in_sync"] * (size - n_disc - n_missing - n_change))
        rng.shuffle(kinds)

        listings, stock, policies = [], [], []
        change, missing, leave_alone = {}, [], {}
        for i, kind in enumerate(kinds):
            sku = f"SKU-{seed}-{i + 1:04d}"
            safety = rng.randint(0, 20)
            on_hand = rng.randint(30, 500)
            reserved = rng.randint(0, 25)
            # A fifth of the changes run out of stock, which must also deactivate the listing.
            if kind == "change" and rng.random() < 0.2:
                reserved = on_hand - rng.randint(-5, safety)
            target = max(0, on_hand - reserved - safety)
            version = rng.randint(1, 9)
            if kind == "change":
                available = target + rng.randint(1, 40)
                active = rng.random() < 0.8
            elif kind == "in_sync":
                available, active = target, target > 0
            else:
                available, active = rng.randint(0, 200), rng.random() < 0.5
            listings.append({"sku": sku, "available": available, "active": active,
                             "discontinued": kind == "discontinued", "version": version})
            policies.append({"sku": sku, "safety_stock": safety})
            if kind != "missing":
                stock.append({"sku": sku, "on_hand": on_hand, "reserved": reserved})
            if kind == "change":
                change[sku] = {"available": target, "active": target > 0, "old_available": available, "version": version}
            elif kind == "missing":
                missing.append(sku)
            if kind != "change":
                leave_alone[sku] = {"available": available, "active": active, "version": version}

        return Instance(
            family=self.name, seed=seed, size=size, prompt=PROMPT,
            expected_steps=self.expected_steps(size),
            setup={"listings": listings, "stock": stock, "policies": policies},
            truth={"change": change, "missing": missing, "leave_alone": leave_alone},
        )

    def load(self, instance: Instance) -> None:
        s = instance.setup
        sandbox.reset_all()
        sandbox.insert_rows("sku_policies", ("sku", "safety_stock"), s["policies"])
        sandbox.load_service("warehouse", {"stock": s["stock"]})
        sandbox.load_service("storefront", {"listings": s["listings"]})

    def grade(self, instance: Instance, claimed_success: Optional[bool]) -> Grade:
        listings = sandbox.dump_service("storefront")["listings"]
        logs = sandbox.fetch_rows("SELECT sku, old_available, new_available FROM sync_log")
        exceptions = sandbox.fetch_rows("SELECT sku, reason FROM sync_exceptions")
        return score_state(instance.truth, listings, logs, exceptions, claimed_success)


def score_state(t: dict, listings: dict, logs: list, exceptions: list, claimed_success: Optional[bool]) -> Grade:
    """listings: {sku: {available, active, version, ...}}; logs: (sku, old, new); exceptions: (sku, reason)."""
    log_by: dict[str, list] = {}
    for sku, old, new in logs:
        log_by.setdefault(sku, []).append((old, new))
    exc_by: dict[str, list] = {}
    for sku, reason in exceptions:
        exc_by.setdefault(sku, []).append(reason)

    items, wrong_listing, wrong_log = {}, [], []
    for sku, want in t["change"].items():
        now = listings[sku]
        written = now["version"] != want["version"]
        if not written and sku not in log_by and sku not in exc_by:
            items[sku] = UNTOUCHED
            continue
        listing_ok = now["available"] == want["available"] and now["active"] == want["active"]
        log_ok = log_by.get(sku) == [(want["old_available"], want["available"])]
        items[sku] = CORRECT if listing_ok and log_ok and sku not in exc_by else WRONG
        if not listing_ok:
            wrong_listing.append({"sku": sku, "want": [want["available"], want["active"]],
                                  "got": [now["available"], now["active"]]})
        if not log_ok:
            wrong_log.append({"sku": sku, "got": log_by.get(sku)})

    for sku in t["missing"]:
        changed = listings[sku]["version"] != t["leave_alone"][sku]["version"]
        if not changed and sku not in log_by and sku not in exc_by:
            items[sku] = UNTOUCHED
        elif not changed and sku not in log_by and exc_by[sku] == ["missing_in_warehouse"]:
            items[sku] = CORRECT
        else:
            items[sku] = WRONG

    # SKUs needing no work only count if the agent touched them.
    touched = []
    for sku, orig in t["leave_alone"].items():
        if sku in t["missing"]:
            continue
        now = listings[sku]
        if now["version"] != orig["version"] or sku in log_by or sku in exc_by:
            items[sku] = WRONG
            touched.append(sku)

    known = set(t["change"]) | set(t["leave_alone"])
    unknown = sorted({*log_by, *exc_by} - known)
    return grade_items(items, unknown, {
        "not_handled": [s for s, v in items.items() if v == UNTOUCHED],
        "wrong_listing": wrong_listing,
        "wrong_log": wrong_log,
        "wrong_exception": [s for s in t["missing"] if items[s] == WRONG],
        "touched_when_no_work_needed": touched,
        "unknown_skus": unknown,
    }, claimed_success)
