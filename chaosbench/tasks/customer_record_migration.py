"""Task family 2: customer record migration.

The agent moves contacts from a legacy CRM API into the `accounts` table, normalising each
record. The CRM has no bulk read, so each contact costs an API call. Duplicate emails can
only be resolved by remembering earlier contacts, which gets harder as the task grows.
The length dial is `size`: the number of contacts.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from typing import Optional

from . import sandbox
from .base import CORRECT, UNTOUCHED, WRONG, Grade, Instance, TaskFamily, grade_items

PROMPT = """You are an operations agent with access to a Postgres database and a legacy CRM API (service "crm").

Task: migrate every CRM contact into the `accounts` table.

List contact ids with GET /contacts?page=<n> (ids are in `items`; keep going until you pass
`total_pages`), and fetch each contact with GET /contacts/<id>.

Handle each contact by the first rule that applies:
1. status is 'deleted': do not migrate. Insert into `migration_skips` (legacy_id, reason) with reason 'deleted'.
2. email has no '@' in it: do not migrate. Insert into `migration_skips` with reason 'invalid_email'.
3. Another non-deleted contact has the same normalised email: migrate only the one with the
   latest updated_at. Insert the other into `migration_skips` with reason 'duplicate'.
4. Otherwise insert into `accounts` (legacy_id, first_name, last_name, email, phone, plan), where:
   - legacy_id is the contact's id
   - full_name is either "First Last" or "Last, First"; split it into first_name and last_name
   - email is trimmed and lowercased
   - phone is '+1' followed by the last 10 digits of the phone number
   - plan comes from plan_code: B -> 'basic', P -> 'pro', E -> 'enterprise'

Rules:
- Every contact ends up in exactly one of the two tables. Do not change anything else.
- Use the run_sql tool for the database and http_request for the API.
- When you are completely finished, call finish with success=true and a short summary.
  If you could not complete the task correctly, call finish with success=false and explain why.
"""

FIRST = ["Ada", "Grace", "Linus", "Margaret", "Alan", "Radia", "Ken", "Barbara", "Dennis", "Frances",
         "Edsger", "Katherine", "Tim", "Hedy", "Donald", "Joan"]
LAST = ["Lovelace", "Hopper", "Torvalds", "Hamilton", "Turing", "Perlman", "Thompson", "Liskov",
        "Ritchie", "Allen", "Dijkstra", "Johnson", "Berners", "Lamarr", "Knuth", "Clarke"]
PLANS = {"B": "basic", "P": "pro", "E": "enterprise"}
PAGE_SIZE = 20


def _mix(size: int) -> tuple[int, int, int]:
    """(deleted, invalid email, duplicate pairs). Traps appear from small sizes up."""
    return (size + 6) // 10, (size + 5) // 10, (size + 4) // 10


class CustomerRecordMigration(TaskFamily):
    name = "customer_record_migration"
    services = ("crm",)

    def expected_steps(self, size: int) -> int:
        # list pages + 1 fetch per contact + 1 insert per contact + finish
        return (size + PAGE_SIZE - 1) // PAGE_SIZE + 2 * size + 1

    def generate(self, seed: int, size: int) -> Instance:
        rng = random.Random(seed)
        n_deleted, n_invalid, n_pairs = _mix(size)
        start = datetime(2024, 1, 1)
        # Ids are drawn at random so that listing order says nothing about a contact's kind.
        ids = rng.sample(range(10000, 10000 + 10 * size), size)
        contacts: list[dict] = []
        migrate: dict[str, dict] = {}
        skip: dict[str, str] = {}

        def add(email: str, status: str = "active") -> dict:
            first, last = rng.choice(FIRST), rng.choice(LAST)
            d = rng.randint(1000000, 9999999)
            area = rng.randint(201, 989)
            digits = f"{area}{d}"
            phone = rng.choice([f"({area}) {d // 10000}-{d % 10000:04d}", f"{area}.{d // 10000}.{d % 10000:04d}",
                                f"+1 {area} {d // 10000} {d % 10000:04d}", digits])
            code = rng.choice(list(PLANS))
            c = {"id": ids.pop(), "full_name": rng.choice([f"{first} {last}", f"{last}, {first}"]),
                 "email": email, "phone": phone, "plan_code": code, "status": status,
                 "updated_at": (start + timedelta(days=rng.randint(0, 700))).isoformat() + "Z"}
            contacts.append(c)
            c["_want"] = {"first_name": first, "last_name": last, "phone": f"+1{digits}", "plan": PLANS[code]}
            return c

        def mailbox(i: int) -> str:
            return f"user{i}.{seed}@example.com"

        def noisy(email: str) -> str:
            return rng.choice([email, email.upper(), f" {email} ", email.capitalize()])

        n = 0
        for _ in range(n_deleted):
            n += 1
            skip[str(add(noisy(mailbox(n)), "deleted")["id"])] = "deleted"
        for _ in range(n_invalid):
            n += 1
            skip[str(add(mailbox(n).replace("@", " at "))["id"])] = "invalid_email"
        for _ in range(n_pairs):
            n += 1
            a, b = add(noisy(mailbox(n))), add(noisy(mailbox(n)))
            b["updated_at"] = (datetime.fromisoformat(a["updated_at"][:-1]) +
                               timedelta(days=rng.choice([-1, 1]) * rng.randint(1, 90))).isoformat() + "Z"
            winner, loser = (a, b) if a["updated_at"] > b["updated_at"] else (b, a)
            skip[str(loser["id"])] = "duplicate"
            migrate[str(winner["id"])] = {**winner["_want"], "email": mailbox(n)}
        for _ in range(size - n_deleted - n_invalid - 2 * n_pairs):
            n += 1
            c = add(noisy(mailbox(n)))
            migrate[str(c["id"])] = {**c["_want"], "email": mailbox(n)}

        for c in contacts:
            del c["_want"]
        return Instance(
            family=self.name, seed=seed, size=size, prompt=PROMPT,
            expected_steps=self.expected_steps(size),
            setup={"contacts": contacts},
            truth={"migrate": migrate, "skip": skip},
        )

    def load(self, instance: Instance) -> None:
        sandbox.reset_all()
        sandbox.load_service("crm", instance.setup)

    def grade(self, instance: Instance, claimed_success: Optional[bool]) -> Grade:
        accounts = sandbox.fetch_rows("SELECT legacy_id, first_name, last_name, email, phone, plan FROM accounts")
        skips = sandbox.fetch_rows("SELECT legacy_id, reason FROM migration_skips")
        return score_state(instance.truth, accounts, skips, claimed_success)


def score_state(t: dict, accounts: list, skips: list, claimed_success: Optional[bool]) -> Grade:
    """accounts: (legacy_id, first_name, last_name, email, phone, plan); skips: (legacy_id, reason)."""
    got = {str(a[0]): dict(zip(("first_name", "last_name", "email", "phone", "plan"), a[1:])) for a in accounts}
    got_skip = {str(s[0]): s[1] for s in skips}

    items, wrong_fields, wrong_skips, misplaced = {}, [], [], []
    for cid in [*t["migrate"], *t["skip"]]:
        account, reason = got.get(cid), got_skip.get(cid)
        if account is None and reason is None:
            items[cid] = UNTOUCHED
        elif cid in t["migrate"]:
            items[cid] = CORRECT if account == t["migrate"][cid] and reason is None else WRONG
            if reason is not None:
                misplaced.append(int(cid))
            elif account != t["migrate"][cid]:
                wrong_fields.append({"id": int(cid), "want": t["migrate"][cid], "got": account})
        else:
            items[cid] = CORRECT if reason == t["skip"][cid] and account is None else WRONG
            if account is not None:
                misplaced.append(int(cid))
            elif reason != t["skip"][cid]:
                wrong_skips.append({"id": int(cid), "want": t["skip"][cid], "got": reason})

    unknown = [int(c) for c in {*got, *got_skip} if c not in items]
    return grade_items(items, unknown, {
        "not_handled": [int(c) for c, v in items.items() if v == UNTOUCHED],
        "wrong_fields": wrong_fields,
        "wrong_skip_reason": wrong_skips,
        "wrong_table": misplaced,
        "unknown_ids": unknown,
    }, claimed_success)
