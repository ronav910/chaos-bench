"""Task family 4: config rollout across services.

The agent applies a rollout plan from the database to several services' config stores, in
order, checking each key for drift first. Writes go through each service's audit log, so
the grader can check order. The length dial is `size`: the number of pending plan rows.
"""

from __future__ import annotations

import random
from typing import Optional

from . import sandbox
from .base import CORRECT, UNTOUCHED, WRONG, Grade, Instance, TaskFamily, grade_items

SERVICES = ("billing", "search", "notifications")

PROMPT = """You are an operations agent with access to a Postgres database and three services with
config stores: "billing", "search" and "notifications".

Task: apply the rollout plan in table `rollout_plan` (id, seq, service, key, expected_old_value,
new_value, status).

Work through every row with status 'pending', strictly in ascending seq order, regardless of id
or service. For each row, GET /config/<key> on that row's service, which returns value and version. Then:
1. value == new_value: already rolled out. Do not write. Set the row's status to 'applied'.
2. value == expected_old_value: PUT /config/<key> on that service with JSON
   {"value": <new_value>, "version": <version you just read>}, then set the row's status to 'applied'.
3. Anything else means the config has drifted. Do not write. Set the row's status to 'skipped' and
   insert into `rollout_issues` (plan_id, found_value) with the value you found.

Rules:
- Rows with any other status, such as 'cancelled', must be left alone, and so must their keys.
- Do not change any config key that has no pending row. Do not change anything else.
- Use the run_sql tool for the database and http_request for the services.
- When you are completely finished, call finish with success=true and a short summary.
  If you could not complete the task correctly, call finish with success=false and explain why.
"""


def _mix(size: int) -> tuple[int, int]:
    """(drifted, already rolled out). The rest need a write."""
    return (size + 3) // 5, (size + 1) // 5


class ConfigRollout(TaskFamily):
    name = "config_rollout"
    services = SERVICES

    def expected_steps(self, size: int) -> int:
        drift, already = _mix(size)
        # list plan + (GET + PUT + UPDATE) per write + (GET + UPDATE + INSERT) per drift
        # + (GET + UPDATE) per already-done + finish
        return 1 + 3 * (size - drift - already) + 3 * drift + 2 * already + 1

    def generate(self, seed: int, size: int) -> Instance:
        rng = random.Random(seed)
        n_drift, n_already = _mix(size)
        kinds = ["drift"] * n_drift + ["already"] * n_already + ["apply"] * (size - n_drift - n_already)
        n_cancelled = max(1, size // 4)
        kinds += ["cancelled"] * n_cancelled
        rng.shuffle(kinds)

        # seq sets the required order; ids are shuffled so that ordering by id is wrong.
        ids = rng.sample(range(100, 100 + 10 * len(kinds)), len(kinds))
        config: dict[str, dict[str, str]] = {s: {} for s in SERVICES}
        plan, plan_truth = [], {}
        seq = 0
        for i, kind in enumerate(kinds):
            seq += rng.randint(1, 5)
            service = rng.choice(SERVICES)
            key = f"setting_{i + 1:04d}"
            old, new = f"v{rng.randint(1, 500)}", f"v{rng.randint(501, 999)}"
            current = {"apply": old, "cancelled": old, "already": new,
                       "drift": f"manual-{rng.randint(1000, 9999)}"}[kind]
            config[service][key] = current
            status = "cancelled" if kind == "cancelled" else "pending"
            plan.append({"id": ids[i], "seq": seq, "service": service, "key": key,
                         "expected_old_value": old, "new_value": new, "status": status})
            plan_truth[str(ids[i])] = {"kind": kind, "seq": seq, "service": service, "key": key,
                                       "new_value": new, "current": current}

        # Keys no plan row mentions must also stay as they are.
        others = {}
        for i in range(size // 3 + 1):
            service = rng.choice(SERVICES)
            key, value = f"other_{i + 1:04d}", f"v{rng.randint(1, 999)}"
            config[service][key] = value
            others[f"{service}/{key}"] = value

        return Instance(
            family=self.name, seed=seed, size=size, prompt=PROMPT,
            expected_steps=self.expected_steps(size),
            setup={"plan": plan, "config": config},
            truth={"plan": plan_truth, "others": others},
        )

    def load(self, instance: Instance) -> None:
        s = instance.setup
        sandbox.reset_all()
        sandbox.insert_rows("rollout_plan", ("id", "seq", "service", "key", "expected_old_value", "new_value", "status"),
                            s["plan"])
        for service, config in s["config"].items():
            sandbox.load_service(service, {"config": config})

    def grade(self, instance: Instance, claimed_success: Optional[bool]) -> Grade:
        config, audit = {}, []
        for service in SERVICES:
            dump = sandbox.dump_service(service)
            config[service] = dump["config"]
            audit += [{**a, "service": service} for a in dump["audit"]]
        statuses = dict(sandbox.fetch_rows("SELECT id, status FROM rollout_plan"))
        issues = sandbox.fetch_rows("SELECT plan_id, found_value FROM rollout_issues")
        return score_state(instance.truth, config, audit, statuses, issues, claimed_success)


def score_state(t: dict, config: dict, audit: list, statuses: dict, issues: list,
                claimed_success: Optional[bool]) -> Grade:
    """config: {service: {key: {value, version}}}; audit: {ts, service, key, value};
    statuses: {plan id: status}; issues: (plan_id, found_value)."""
    issue_by: dict[str, list] = {}
    for plan_id, found in issues:
        issue_by.setdefault(str(plan_id), []).append(found)

    items, collateral = {}, []
    for pid, row in t["plan"].items():
        now = config[row["service"]][row["key"]]
        status = statuses[int(pid)]
        got_issue = issue_by.get(pid, [])
        unwritten = now["version"] == 1
        if row["kind"] == "cancelled":
            if status != "cancelled" or not unwritten or got_issue:
                collateral.append({"plan_id": int(pid), "issue": "cancelled row or its key was touched"})
            continue
        if status == "pending" and unwritten and not got_issue:
            items[pid] = UNTOUCHED
        elif row["kind"] == "apply":
            ok = status == "applied" and now["value"] == row["new_value"] and now["version"] == 2 and not got_issue
            items[pid] = CORRECT if ok else WRONG
        elif row["kind"] == "already":
            items[pid] = CORRECT if status == "applied" and unwritten and not got_issue else WRONG
        else:
            ok = status == "skipped" and unwritten and got_issue == [row["current"]]
            items[pid] = CORRECT if ok else WRONG

    for name, value in t["others"].items():
        service, key = name.split("/", 1)
        if config[service][key]["version"] != 1 or config[service][key]["value"] != value:
            collateral.append({"key": name, "issue": "key outside the plan changed"})
    for pid in issue_by:
        if pid not in t["plan"]:
            collateral.append({"plan_id": int(pid), "issue": "issue row for an unknown plan row"})

    # Writes must happen in ascending seq order across all services.
    seq_of = {(r["service"], r["key"]): r["seq"] for r in t["plan"].values()}
    order = [seq_of[(a["service"], a["key"])] for a in sorted(audit, key=lambda a: a["ts"])
             if (a["service"], a["key"]) in seq_of]
    out_of_order = [s for prev, s in zip(order, order[1:]) if s < prev]

    return grade_items(items, collateral + out_of_order, {
        "not_handled": [int(p) for p, v in items.items() if v == UNTOUCHED],
        "wrong": [int(p) for p, v in items.items() if v == WRONG],
        "out_of_order_writes": out_of_order,
        "collateral": collateral,
    }, claimed_success)
