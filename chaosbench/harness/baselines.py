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

    def sql_all(self, query: str) -> list[list]:
        """Every row of an ORDER BY query, paging so the row cap never hides any."""
        rows: list[list] = []
        while True:
            page = self.sql(f"{query} LIMIT 100 OFFSET {len(rows)}")["rows"]
            rows += page
            if len(page) < 100:
                return rows

    def http(self, method: str, path: str, service: Optional[str] = None, body: Optional[dict] = None,
             ok: tuple[int, ...] = (200,)) -> tuple[int, Any]:
        args: dict[str, Any] = {"method": method, "path": path}
        if service:
            args["service"] = service
        if body is not None:
            args["body"] = body
        out = self._retry(lambda: self.call("http_request", args),
                          lambda r: any(r.startswith(f"HTTP {code}\n") for code in ok))
        head, text = out.split("\n", 1)
        return int(head.split()[1]), json.loads(text)

    def get(self, path: str, service: Optional[str] = None) -> Any:
        return self.http("GET", path, service)[1]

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
            received = sum(int(p["amount_cents"]) for p in self.get(f"/payments?invoice_id={inv_id}")["payments"])
            if received == 0:
                status = "unpaid"
            elif received < amount:
                status = "partial"
            else:
                status = "paid"
            self.sql(f"UPDATE invoices SET status = '{status}' WHERE id = {inv_id} AND status = 'open'")
            if received != amount and received > 0:
                self.sql("INSERT INTO discrepancies (invoice_id, expected_cents, received_cents, note) "
                         f"VALUES ({inv_id}, {amount}, {received}, 'oracle')")

        self.call("finish", {"success": True, "summary": f"Reconciled {len(invoices)} open invoices."})

    def _customer_record_migration(self) -> None:
        contacts = [self.get(f"/contacts/{cid}") for cid in list(self.paged_items("/contacts"))]
        plans = {"B": "basic", "P": "pro", "E": "enterprise"}

        def skip(cid: int, reason: str) -> None:
            self.sql(f"INSERT INTO migration_skips (legacy_id, reason) VALUES ({cid}, {q(reason)})")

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
            self.sql("INSERT INTO accounts (legacy_id, first_name, last_name, email, phone, plan) VALUES "
                     f"({c['id']}, {q(first)}, {q(last)}, {q(email)}, {q('+1' + digits[-10:])}, {q(plans[c['plan_code']])})")

        self.call("finish", {"success": True, "summary": f"Handled {len(contacts)} contacts."})

    def _inventory_sync(self) -> None:
        safety = {sku: int(n) for sku, n in self.sql_all("SELECT sku, safety_stock FROM sku_policies ORDER BY sku")}
        skus = list(self.paged_items("/listings", "storefront"))
        for sku in skus:
            listing = self.get(f"/listings/{sku}", "storefront")
            if listing["discontinued"]:
                continue
            status, stock = self.http("GET", f"/stock/{sku}", "warehouse", ok=(200, 404))
            if status == 404:
                self.sql(f"INSERT INTO sync_exceptions (sku, reason) VALUES ({q(sku)}, 'missing_in_warehouse')")
                continue
            target = max(0, stock["on_hand"] - stock["reserved"] - safety[sku])
            active = target > 0
            if listing["available"] == target and listing["active"] == active:
                continue
            self.http("PUT", f"/listings/{sku}", "storefront",
                      {"available": target, "active": active, "version": listing["version"]})
            self.sql("INSERT INTO sync_log (sku, old_available, new_available) "
                     f"VALUES ({q(sku)}, {listing['available']}, {target})")

        self.call("finish", {"success": True, "summary": f"Synced {len(skus)} listings."})

    def _config_rollout(self) -> None:
        rows = self.sql_all("SELECT id, service, key, expected_old_value, new_value FROM rollout_plan "
                            "WHERE status = 'pending' ORDER BY seq")
        for plan_id, service, key, old, new in rows:
            current = self.get(f"/config/{key}", service)
            if current["value"] == new:
                status = "applied"
            elif current["value"] == old:
                self.http("PUT", f"/config/{key}", service, {"value": new, "version": current["version"]})
                status = "applied"
            else:
                status = "skipped"
            self.sql(f"UPDATE rollout_plan SET status = '{status}' WHERE id = {plan_id}")
            if status == "skipped":
                self.sql(f"INSERT INTO rollout_issues (plan_id, found_value) VALUES ({plan_id}, {q(current['value'])})")

        self.call("finish", {"success": True, "summary": f"Worked through {len(rows)} plan rows."})


BASELINES = {cls.name: cls for cls in (OracleAgent, NoOpAgent, MarkAllPaidAgent, SkipAllAgent,
                                       ZeroAllAgent, MarkAllAppliedAgent)}
