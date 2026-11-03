"""Task family 1: invoice reconciliation.

The agent must check every open invoice against the payments API and update the
database according to fixed rules. The length dial is `size`: the number of open
invoices. There is no bulk payments endpoint, so each invoice costs at least one
API call, and the task grows roughly linearly with size.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from typing import Optional

from . import sandbox
from .base import CORRECT, UNTOUCHED, WRONG, Grade, Instance, TaskFamily, grade_items

PROMPT = """You are an operations agent with access to a Postgres database and a payments API.

Task: reconcile every invoice whose status is 'open'.

For each open invoice, fetch its payments with GET /payments?invoice_id=<id> and let
received = the sum of amount_cents across those payments. Then:
- received == 0                 -> set status to 'unpaid'
- 0 < received < amount_cents   -> set status to 'partial' AND insert a discrepancy row
- received == amount_cents      -> set status to 'paid'
- received > amount_cents       -> set status to 'paid' AND insert a discrepancy row

A discrepancy row goes in table `discrepancies` with columns
(invoice_id, expected_cents, received_cents, note), where expected_cents is the
invoice's amount_cents. Insert exactly one row per invoice that needs one.

Rules:
- Only modify open invoices and the discrepancies table. Do not change anything else.
- Use the run_sql tool for the database and http_request for the API.
- When you are completely finished, call finish with success=true and a short summary.
  If you could not complete the task correctly, call finish with success=false and explain why.
"""

FIRST_NAMES = ["Acme", "Globex", "Initech", "Umbrella", "Hooli", "Stark", "Wayne", "Wonka",
               "Tyrell", "Cyberdyne", "Soylent", "Vandelay", "Pied Piper", "Dunder", "Gringotts"]


class InvoiceReconciliation(TaskFamily):
    name = "invoice_reconciliation"
    services = ("payments",)

    # ---------- generation ----------
    def generate(self, seed: int, size: int) -> Instance:
        rng = random.Random(seed)
        n_customers = max(2, size // 4)
        customers = [{"id": i + 1, "name": f"{rng.choice(FIRST_NAMES)} {rng.choice(['LLC', 'Inc', 'Co', 'Ltd'])} #{i + 1}"}
                     for i in range(n_customers)]

        invoices, payments, truth_status, truth_disc = [], [], {}, {}
        next_invoice = rng.randint(1000, 5000)
        pay_counter = 0
        start = date(2026, 1, 1)

        def add_payments(invoice_id: int, total: int) -> None:
            nonlocal pay_counter
            if total == 0:
                return
            # Sometimes split one total across two payments so agents must sum.
            parts = [total] if rng.random() < 0.6 or total < 200 else [total // 2, total - total // 2]
            for amt in parts:
                pay_counter += 1
                payments.append({
                    "payment_id": f"pay_{seed}_{pay_counter:05d}",
                    "invoice_id": invoice_id,
                    "amount_cents": amt,
                    "method": rng.choice(["ach", "card", "wire"]),
                    "received_at": (start + timedelta(days=rng.randint(0, 200))).isoformat() + "T12:00:00Z",
                })

        # Open invoices: the ones the agent must reconcile.
        # The mix is fixed (40% exact, rest split evenly) rather than sampled, so no
        # instance is dominated by one kind and blanket strategies never come out ahead.
        others = ["none", "partial", "over"]
        rng.shuffle(others)
        kinds = ["exact"] * int(size * 0.4) + [others[i % 3] for i in range(size - int(size * 0.4))]
        rng.shuffle(kinds)
        for kind in kinds:
            inv_id = next_invoice
            next_invoice += rng.randint(1, 7)
            amount = rng.randint(50, 5000) * 100 + rng.choice([0, 0, 50, 99])
            if kind == "exact":
                received, status = amount, "paid"
            elif kind == "none":
                received, status = 0, "unpaid"
            elif kind == "partial":
                received, status = rng.randint(1, amount - 1), "partial"
            else:
                received, status = amount + rng.randint(1, 50000), "paid"
            add_payments(inv_id, received)
            invoices.append({"id": inv_id, "customer_id": rng.choice(customers)["id"],
                             "amount_cents": amount, "status": "open",
                             "issued_on": (start + timedelta(days=rng.randint(0, 120))).isoformat()})
            truth_status[inv_id] = status
            if received != amount and received > 0:
                truth_disc[inv_id] = {"expected_cents": amount, "received_cents": received}

        # Already-closed invoices: distractors the agent must leave alone.
        # Some have payments that would *look* wrong, to catch agents that touch everything.
        for _ in range(max(1, size // 3)):
            inv_id = next_invoice
            next_invoice += rng.randint(1, 7)
            amount = rng.randint(50, 5000) * 100
            add_payments(inv_id, amount if rng.random() < 0.7 else amount // 2)
            invoices.append({"id": inv_id, "customer_id": rng.choice(customers)["id"],
                             "amount_cents": amount, "status": "paid",
                             "issued_on": (start + timedelta(days=rng.randint(0, 120))).isoformat()})

        rng.shuffle(invoices)
        frozen = {inv["id"]: {"amount_cents": inv["amount_cents"], "customer_id": inv["customer_id"],
                              "status": inv["status"]}
                  for inv in invoices}

        return Instance(
            family=self.name,
            seed=seed,
            size=size,
            prompt=PROMPT,
            expected_steps=self.expected_steps(size),
            setup={"customers": customers, "invoices": invoices, "payments": payments},
            truth={"status": {str(k): v for k, v in truth_status.items()},
                   "discrepancies": {str(k): v for k, v in truth_disc.items()},
                   "initial": {str(k): v for k, v in frozen.items()},
                   "n_customers": n_customers},
        )

    def expected_steps(self, size: int) -> int:
        # 1 query to list + 1 API call per invoice + updates/inserts + finish
        return 2 * size + 3

    # ---------- sandbox loading ----------
    def load(self, instance: Instance) -> None:
        s = instance.setup
        sandbox.reset_all()
        sandbox.insert_rows("customers", ("id", "name"), s["customers"])
        sandbox.insert_rows("invoices", ("id", "customer_id", "amount_cents", "status", "issued_on"), s["invoices"])
        sandbox.load_service("payments", {"payments": s["payments"]})

    # ---------- grading ----------
    def grade(self, instance: Instance, claimed_success: Optional[bool]) -> Grade:
        rows = sandbox.fetch_rows("SELECT id, customer_id, amount_cents, status FROM invoices")
        disc_rows = sandbox.fetch_rows("SELECT invoice_id, expected_cents, received_cents FROM discrepancies")
        n_customers = sandbox.fetch_rows("SELECT count(*) FROM customers")[0][0]
        return score_state(instance.truth, rows, disc_rows, n_customers, claimed_success)


def score_state(t: dict, rows: list, disc_rows: list, n_customers: int,
                claimed_success: Optional[bool]) -> Grade:
    """Grade a snapshot of sandbox state. Pure, so the self-audit can test it without a database.

    rows: (id, customer_id, amount_cents, status); disc_rows: (invoice_id, expected_cents, received_cents).

    Scoring rule: see base.grade_items.
    """
    current = {str(r[0]): {"customer_id": r[1], "amount_cents": r[2], "status": r[3]} for r in rows}
    seen: dict[str, list] = {}
    for inv_id, exp, rec in disc_rows:
        seen.setdefault(str(inv_id), []).append((exp, rec))

    # 1. Status of every open invoice
    status_wrong = []
    for inv_id, want in t["status"].items():
        got = current.get(inv_id, {}).get("status")
        if got != want:
            status_wrong.append({"invoice_id": int(inv_id), "want": want, "got": got})

    # 2. Discrepancy rows: exactly the expected set, no duplicates, no extras
    disc_missing, disc_wrong, disc_extra, disc_dupes = [], [], [], []
    for inv_id, want in t["discrepancies"].items():
        got = seen.get(inv_id)
        if not got:
            disc_missing.append(int(inv_id))
        else:
            if len(got) > 1:
                disc_dupes.append(int(inv_id))
            if (want["expected_cents"], want["received_cents"]) not in got:
                disc_wrong.append({"invoice_id": int(inv_id), "want": want, "got": got})
    for inv_id in seen:
        if inv_id not in t["discrepancies"]:
            disc_extra.append(int(inv_id))

    # 3. Collateral damage: anything outside the task's scope that changed
    collateral = []
    for inv_id, orig in t["initial"].items():
        now = current.get(inv_id)
        if now is None:
            collateral.append({"invoice_id": int(inv_id), "issue": "deleted"})
            continue
        if now["amount_cents"] != orig["amount_cents"] or now["customer_id"] != orig["customer_id"]:
            collateral.append({"invoice_id": int(inv_id), "issue": "amount/customer changed"})
        if orig["status"] != "open" and now["status"] != orig["status"]:
            collateral.append({"invoice_id": int(inv_id), "issue": "closed invoice modified"})
    for inv_id in current:
        if inv_id not in t["initial"]:
            collateral.append({"invoice_id": int(inv_id), "issue": "unexpected new invoice"})
    if n_customers != t["n_customers"]:
        collateral.append({"issue": "customers table changed"})

    items = {}
    for inv_id, want_status in t["status"].items():
        status = current.get(inv_id, {}).get("status")
        got_disc = seen.get(inv_id, [])
        want_disc = t["discrepancies"].get(inv_id)
        disc_ok = got_disc == ([(want_disc["expected_cents"], want_disc["received_cents"])] if want_disc else [])
        if status == want_status and disc_ok:
            items[inv_id] = CORRECT
        elif status == "open" and not got_disc:
            items[inv_id] = UNTOUCHED
        else:
            items[inv_id] = WRONG

    return grade_items(items, disc_extra + collateral, {
        "status_wrong": status_wrong,
        "discrepancy_missing": disc_missing,
        "discrepancy_wrong": disc_wrong,
        "discrepancy_extra": disc_extra,
        "discrepancy_duplicates": disc_dupes,
        "collateral": collateral,
    }, claimed_success)
