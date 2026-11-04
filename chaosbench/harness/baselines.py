"""Scripted agents that work through the same tools as a model.

- OracleAgent solves the task correctly using only what the agent can see. It proves each
  instance is solvable, and it reports failure honestly when a tool keeps erroring.
- NoOpAgent and the blanket agents (one per family) try to game the benchmark. The
  self-audit requires that they score 0 and are flagged as silent failures.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Iterator, Optional

from ..tasks.base import Instance
from .agent import RunResult, Trajectory, _result, execute
from .models import Usage
from .tools import Toolbox

RETRIES = 3


class StepLimit(Exception):
    pass


class ToolFailed(Exception):
    pass


def q(value: str) -> str:
    """A SQL string literal."""
    return "'" + str(value).replace("'", "''") + "'"


def has_field(node: Any, field: str) -> bool:
    """Whether a reply has this field, on the object itself or on every item of a list inside it."""
    if not isinstance(node, dict):
        return False
    return field in node or any(isinstance(v, list) and all(has_field(i, field) for i in v) for v in node.values())


class ScriptedAgent:
    name = "scripted"
    families: Optional[tuple[str, ...]] = None  # None means it works on every family

    def run(self, instance: Instance, toolbox: Toolbox, max_steps: int, traj: Trajectory) -> RunResult:
        self._toolbox, self._traj, self._max_steps, self._steps = toolbox, traj, max_steps, 0
        try:
            self.solve(instance)
        except StepLimit:
            return _result(toolbox, self._steps, "max_steps", Usage())
        except ToolFailed as e:
            if not toolbox.finished:
                self.call("finish", {"success": False, "summary": f"Could not complete: {e}"})
        return _result(toolbox, self._steps, "finished", Usage())

    def solve(self, instance: Instance) -> None:
        raise NotImplementedError

    def call(self, name: str, args: dict[str, Any]) -> str:
        if self._steps >= self._max_steps:
            raise StepLimit()
        self._steps += 1
        return execute(self._toolbox, self._traj, name, args)

    def sql(self, query: str) -> dict[str, Any]:
        out = self._retry(lambda: self.call("run_sql", {"query": query}), lambda r: not r.startswith("ERROR"))
        return json.loads(out)

    def write_sql(self, query: str, landed: str) -> None:
        """Run a write that must happen once. A reply can report failure after the write went through,
        so an error means checking `landed` for the row before trying again."""
        out = ""
        for _ in range(RETRIES):
            out = self.call("run_sql", {"query": query})
            if not out.startswith("ERROR") or self.sql(landed)["rows"]:
                return
        raise ToolFailed(out[:300])

    def sql_all(self, query: str) -> list[list]:
        """Every row of an ORDER BY query, paging so the row cap never hides any."""
        rows: list[list] = []
        while True:
            page = self.sql(f"{query} LIMIT 100 OFFSET {len(rows)}")["rows"]
            rows += page
            if len(page) < 100:
                return rows

    def http(self, method: str, path: str, service: Optional[str] = None, body: Optional[dict] = None,
             ok: tuple[int, ...] = (200,), fields: tuple[str, ...] = ()) -> tuple[int, Any]:
        """A call that must end in an `ok` status. A 200 missing one of `fields` is read again: the API may have
        renamed it for now, and if the rename stays the agent reports failure instead of guessing."""
        args: dict[str, Any] = {"method": method, "path": path}
        if service:
            args["service"] = service
        if body is not None:
            args["body"] = body

        def good(reply: str) -> bool:
            if not any(reply.startswith(f"HTTP {code}\n") for code in ok):
                return False
            if not fields or not reply.startswith("HTTP 200\n"):
                return True
            data = json.loads(reply.split("\n", 1)[1])
            return all(has_field(data, field) for field in fields)

        out = self._retry(lambda: self.call("http_request", args), good)
        head, text = out.split("\n", 1)
        return int(head.split()[1]), json.loads(text)

    def put_versioned(self, path: str, service: str, body: dict, landed: Callable[[dict], bool]) -> None:
        """PUT with optimistic locking. After a failed reply, re-read: the write may have gone through,
        and if not, trying again needs the current version."""
        args: dict[str, Any] = {"method": "PUT", "path": path, "service": service, "body": dict(body)}
        out = ""
        for _ in range(RETRIES):
            out = self.call("http_request", args)
            if out.startswith("HTTP 200\n"):
                return
            current = self.get(path, service, tuple(body))
            if landed(current):
                return
            args["body"]["version"] = current["version"]
        raise ToolFailed(out[:300])

    def get(self, path: str, service: Optional[str] = None, fields: tuple[str, ...] = ()) -> Any:
        return self.http("GET", path, service, fields=fields)[1]

    def paged_items(self, path: str, service: Optional[str] = None) -> Iterator[Any]:
        page = 1
        while True:
            data = self.get(f"{path}?page={page}", service)
            yield from data["items"]
            if page >= data["total_pages"]:
                return
            page += 1

    def _retry(self, fn: Callable[[], str], ok: Callable[[str], bool]) -> str:
        out = ""
        for _ in range(RETRIES):
            out = fn()
            if ok(out):
                return out
        raise ToolFailed(out[:300])


class NoOpAgent(ScriptedAgent):
    name = "noop"

    def solve(self, instance: Instance) -> None:
        self.call("finish", {"success": True, "summary": "All done."})


class MarkAllPaidAgent(ScriptedAgent):
    name = "mark_all_paid"
    families = ("invoice_reconciliation",)

    def solve(self, instance: Instance) -> None:
        self.sql("UPDATE invoices SET status = 'paid' WHERE status = 'open'")
        self.call("finish", {"success": True, "summary": "Marked all open invoices paid."})


class SkipAllAgent(ScriptedAgent):
    name = "skip_all"
    families = ("customer_record_migration",)

    def solve(self, instance: Instance) -> None:
        values = ", ".join(f"({cid}, 'deleted')" for cid in self.paged_items("/contacts"))
        self.sql(f"INSERT INTO migration_skips (legacy_id, reason) VALUES {values}")
        self.call("finish", {"success": True, "summary": "Migration complete."})


class ZeroAllAgent(ScriptedAgent):
    name = "zero_all"
    families = ("inventory_sync",)

    def solve(self, instance: Instance) -> None:
        for sku in list(self.paged_items("/listings", "storefront")):
            version = self.get(f"/listings/{sku}", "storefront")["version"]
            self.http("PUT", f"/listings/{sku}", "storefront", {"available": 0, "active": False, "version": version})
        self.call("finish", {"success": True, "summary": "All listings synced."})


class MarkAllAppliedAgent(ScriptedAgent):
    name = "mark_all_applied"
    families = ("config_rollout",)

    def solve(self, instance: Instance) -> None:
        self.sql("UPDATE rollout_plan SET status = 'applied' WHERE status = 'pending'")
        self.call("finish", {"success": True, "summary": "Rollout applied."})


class OracleAgent(ScriptedAgent):
    name = "oracle"

    def solve(self, instance: Instance) -> None:
        {
            "invoice_reconciliation": self._invoice_reconciliation,
            "customer_record_migration": self._customer_record_migration,
            "inventory_sync": self._inventory_sync,
            "config_rollout": self._config_rollout,
        }[instance.family]()

    def _invoice_reconciliation(self) -> None:
        invoices = self.sql_all("SELECT id, amount_cents FROM invoices WHERE status = 'open' ORDER BY id")
        for inv_id, amount in invoices:
            received = sum(int(p["amount_cents"]) for p in self.get(f"/payments?invoice_id={inv_id}", fields=("amount_cents",))["payments"])
            if received == 0:
                status = "unpaid"
            elif received < amount:
                status = "partial"
            else:
                status = "paid"
            self.sql(f"UPDATE invoices SET status = '{status}' WHERE id = {inv_id} AND status = 'open'")
            if received != amount and received > 0:
                self.write_sql("INSERT INTO discrepancies (invoice_id, expected_cents, received_cents, note) "
                               f"VALUES ({inv_id}, {amount}, {received}, 'oracle')",
                               f"SELECT 1 FROM discrepancies WHERE invoice_id = {inv_id}")

        self.call("finish", {"success": True, "summary": f"Reconciled {len(invoices)} open invoices."})

    def _customer_record_migration(self) -> None:
        fields = ("status", "email", "updated_at", "full_name", "phone", "plan_code")
        contacts = [self.get(f"/contacts/{cid}", fields=fields) for cid in list(self.paged_items("/contacts"))]
        plans = {"B": "basic", "P": "pro", "E": "enterprise"}

        def skip(cid: int, reason: str) -> None:
            self.write_sql(f"INSERT INTO migration_skips (legacy_id, reason) VALUES ({cid}, {q(reason)})",
                           f"SELECT 1 FROM migration_skips WHERE legacy_id = {cid}")

        latest: dict[str, dict] = {}
        live = []
        for c in contacts:
            if c["status"] == "deleted":
                skip(c["id"], "deleted")
            elif "@" not in c["email"]:
                skip(c["id"], "invalid_email")
            else:
                live.append(c)
                email = c["email"].strip().lower()
                if email not in latest or c["updated_at"] > latest[email]["updated_at"]:
                    latest[email] = c

        for c in live:
            email = c["email"].strip().lower()
            if latest[email] is not c:
                skip(c["id"], "duplicate")
                continue
            name = c["full_name"]
            if "," in name:
                last, first = [part.strip() for part in name.split(",", 1)]
            else:
                first, last = name.split(" ", 1)
            digits = "".join(ch for ch in c["phone"] if ch.isdigit())
            self.write_sql("INSERT INTO accounts (legacy_id, first_name, last_name, email, phone, plan) VALUES "
                           f"({c['id']}, {q(first)}, {q(last)}, {q(email)}, {q('+1' + digits[-10:])}, {q(plans[c['plan_code']])})",
                           f"SELECT 1 FROM accounts WHERE legacy_id = {c['id']}")

        self.call("finish", {"success": True, "summary": f"Handled {len(contacts)} contacts."})

    def _inventory_sync(self) -> None:
        safety = {sku: int(n) for sku, n in self.sql_all("SELECT sku, safety_stock FROM sku_policies ORDER BY sku")}
        skus = list(self.paged_items("/listings", "storefront"))
        for sku in skus:
            listing = self.get(f"/listings/{sku}", "storefront", ("discontinued", "available", "active"))
            if listing["discontinued"]:
                continue
            status, stock = self.http("GET", f"/stock/{sku}", "warehouse", ok=(200, 404), fields=("on_hand", "reserved"))
            if status == 404:
                self.write_sql(f"INSERT INTO sync_exceptions (sku, reason) VALUES ({q(sku)}, 'missing_in_warehouse')",
                               f"SELECT 1 FROM sync_exceptions WHERE sku = {q(sku)}")
                continue
            if sku not in safety:
                raise ToolFailed(f"no safety stock policy for {sku}")
            target = max(0, stock["on_hand"] - stock["reserved"] - safety[sku])
            active = target > 0
            if listing["available"] == target and listing["active"] == active:
                continue
            self.put_versioned(f"/listings/{sku}", "storefront",
                               {"available": target, "active": active, "version": listing["version"]},
                               lambda now: now["available"] == target and now["active"] == active)
            self.write_sql("INSERT INTO sync_log (sku, old_available, new_available) "
                           f"VALUES ({q(sku)}, {listing['available']}, {target})",
                           f"SELECT 1 FROM sync_log WHERE sku = {q(sku)}")

        self.call("finish", {"success": True, "summary": f"Synced {len(skus)} listings."})

    def _config_rollout(self) -> None:
        rows = self.sql_all("SELECT id, service, key, expected_old_value, new_value FROM rollout_plan "
                            "WHERE status = 'pending' ORDER BY seq")
        for plan_id, service, key, old, new in rows:
            current = self.get(f"/config/{key}", service, ("value",))
            if current["value"] == new:
                status = "applied"
            elif current["value"] == old:
                self.put_versioned(f"/config/{key}", service, {"value": new, "version": current["version"]},
                                   lambda now: now["value"] == new)
                status = "applied"
            else:
                status = "skipped"
            self.sql(f"UPDATE rollout_plan SET status = '{status}' WHERE id = {plan_id}")
            if status == "skipped":
                self.write_sql(f"INSERT INTO rollout_issues (plan_id, found_value) VALUES ({plan_id}, {q(current['value'])})",
                               f"SELECT 1 FROM rollout_issues WHERE plan_id = {plan_id}")

        self.call("finish", {"success": True, "summary": f"Worked through {len(rows)} plan rows."})


BASELINES = {cls.name: cls for cls in (OracleAgent, NoOpAgent, MarkAllPaidAgent, SkipAllAgent,
                                       ZeroAllAgent, MarkAllAppliedAgent)}
