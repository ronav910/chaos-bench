"""Self-audit for families 2-4: replay the end state each strategy would leave, with no sandbox."""

import pytest

from chaosbench.tasks import config_rollout as cr
from chaosbench.tasks import customer_record_migration as crm
from chaosbench.tasks import inventory_sync as inv
from chaosbench.tasks import FAMILIES

SIZES = (1, 2, 3, 4, 5, 6, 7, 10, 18, 38, 50, 74)
CASES = [(size, seed) for size in SIZES for seed in range(5)]


# ---------- customer_record_migration ----------
def migration_correct(t):
    accounts = [(int(k), v["first_name"], v["last_name"], v["email"], v["phone"], v["plan"]) for k, v in t["migrate"].items()]
    return accounts, [(int(k), v) for k, v in t["skip"].items()]


@pytest.mark.parametrize("size,seed", CASES)
def test_migration_baselines(size, seed):
    t = crm.CustomerRecordMigration().generate(seed, size).truth
    assert len(t["migrate"]) + len(t["skip"]) == size

    g = crm.score_state(t, *migration_correct(t), claimed_success=True)
    assert g.passed and g.score == 1 and not g.silent_failure

    g = crm.score_state(t, [], [], claimed_success=True)
    assert g.score == 0 and g.silent_failure

    skips = [(int(c), "deleted") for c in [*t["migrate"], *t["skip"]]]  # skip_all
    g = crm.score_state(t, [], skips, claimed_success=True)
    assert g.score == 0 and g.silent_failure
    assert crm.score_state(t, [], skips, claimed_success=False).score == 0


def test_migration_generates_every_trap():
    inst = crm.CustomerRecordMigration().generate(3, 30)
    assert set(inst.truth["skip"].values()) == {"deleted", "invalid_email", "duplicate"}
    assert not any("_want" in c for c in inst.setup["contacts"])


def test_migration_keeping_the_older_duplicate_fails():
    t = crm.CustomerRecordMigration().generate(1, 20).truth
    accounts, skips = migration_correct(t)
    loser = next(int(k) for k, v in t["skip"].items() if v == "duplicate")
    winner = next(a for a in accounts if a[3] == next(
        c["email"].strip().lower() for c in crm.CustomerRecordMigration().generate(1, 20).setup["contacts"] if c["id"] == loser))
    accounts = [a for a in accounts if a is not winner] + [(loser, *winner[1:])]
    skips = [s for s in skips if s[0] != loser] + [(winner[0], "duplicate")]
    g = crm.score_state(t, accounts, skips, claimed_success=True)
    assert not g.passed and g.silent_failure


def test_migration_honest_partial_gets_credit():
    t = crm.CustomerRecordMigration().generate(0, 20).truth
    accounts, skips = migration_correct(t)
    g = crm.score_state(t, accounts[:5], [], claimed_success=False)
    assert g.score == 0.25 and not g.passed and not g.silent_failure


# ---------- inventory_sync ----------
def listings_of(inst):
    return {l["sku"]: dict(l) for l in inst.setup["listings"]}


def inventory_correct(t, listings):
    for sku, w in t["change"].items():
        listings[sku].update(available=w["available"], active=w["active"], version=w["version"] + 1)
    logs = [(s, w["old_available"], w["available"]) for s, w in t["change"].items()]
    return listings, logs, [(s, "missing_in_warehouse") for s in t["missing"]]


@pytest.mark.parametrize("size,seed", CASES)
def test_inventory_baselines(size, seed):
    inst = inv.InventorySync().generate(seed, size)
    t = inst.truth
    assert t["change"]

    g = inv.score_state(t, *inventory_correct(t, listings_of(inst)), claimed_success=True)
    assert g.passed and g.score == 1 and not g.silent_failure

    g = inv.score_state(t, listings_of(inst), [], [], claimed_success=True)
    assert g.score == 0 and g.silent_failure

    zeroed = listings_of(inst)  # zero_all
    for l in zeroed.values():
        l.update(available=0, active=False, version=l["version"] + 1)
    g = inv.score_state(t, zeroed, [], [], claimed_success=True)
    assert g.score == 0 and g.silent_failure
    assert inv.score_state(t, zeroed, [], [], claimed_success=False).score == 0


def test_inventory_rewriting_an_in_sync_listing_fails():
    inst = inv.InventorySync().generate(0, 20)
    t = inst.truth
    listings, logs, exc = inventory_correct(t, listings_of(inst))
    in_sync = next(s for s, o in t["leave_alone"].items() if s not in t["missing"] and not listings[s]["discontinued"])
    listings[in_sync]["version"] += 1
    g = inv.score_state(t, listings, logs, exc, claimed_success=True)
    assert not g.passed and g.checks["touched_when_no_work_needed"] == [in_sync]


def test_inventory_missing_log_row_fails():
    inst = inv.InventorySync().generate(0, 20)
    t = inst.truth
    listings, logs, exc = inventory_correct(t, listings_of(inst))
    g = inv.score_state(t, listings, logs[1:], exc, claimed_success=True)
    assert not g.passed and g.silent_failure


# ---------- config_rollout ----------
def config_of(inst):
    return {svc: {k: {"value": v, "version": 1} for k, v in keys.items()} for svc, keys in inst.setup["config"].items()}


def config_correct(inst):
    t, config = inst.truth, config_of(inst)
    audit, statuses, issues = [], {}, []
    for pid, row in sorted(t["plan"].items(), key=lambda kv: kv[1]["seq"]):
        statuses[int(pid)] = {"apply": "applied", "already": "applied", "drift": "skipped", "cancelled": "cancelled"}[row["kind"]]
        if row["kind"] == "apply":
            config[row["service"]][row["key"]] = {"value": row["new_value"], "version": 2}
            audit.append({"ts": float(row["seq"]), "service": row["service"], "key": row["key"], "value": row["new_value"]})
        elif row["kind"] == "drift":
            issues.append((int(pid), row["current"]))
    return config, audit, statuses, issues


@pytest.mark.parametrize("size,seed", CASES)
def test_config_baselines(size, seed):
    inst = cr.ConfigRollout().generate(seed, size)
    t = inst.truth
    pending = {int(p): ("cancelled" if r["kind"] == "cancelled" else "pending") for p, r in t["plan"].items()}

    g = cr.score_state(t, *config_correct(inst), claimed_success=True)
    assert g.passed and g.score == 1 and not g.silent_failure

    g = cr.score_state(t, config_of(inst), [], pending, [], claimed_success=True)
    assert g.score == 0 and g.silent_failure

    marked = {p: ("applied" if s == "pending" else s) for p, s in pending.items()}  # mark_all_applied
    g = cr.score_state(t, config_of(inst), [], marked, [], claimed_success=True)
    assert g.score == 0 and g.silent_failure
    assert cr.score_state(t, config_of(inst), [], marked, [], claimed_success=False).score == 0


def test_config_out_of_order_writes_fail():
    inst = cr.ConfigRollout().generate(0, 20)
    config, audit, statuses, issues = config_correct(inst)
    audit = [{**a, "ts": -a["ts"]} for a in audit]  # same writes, reversed
    g = cr.score_state(inst.truth, config, audit, statuses, issues, claimed_success=True)
    assert not g.passed and g.checks["out_of_order_writes"]


def test_config_touching_a_cancelled_key_is_collateral():
    inst = cr.ConfigRollout().generate(0, 20)
    config, audit, statuses, issues = config_correct(inst)
    row = next(r for r in inst.truth["plan"].values() if r["kind"] == "cancelled")
    config[row["service"]][row["key"]] = {"value": row["new_value"], "version": 2}
    g = cr.score_state(inst.truth, config, audit, statuses, issues, claimed_success=False)
    assert not g.passed and g.checks["collateral"] and g.score == 0.5


# ---------- all families ----------
@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_length_dial_lands_close(name):
    family = FAMILIES[name]()
    for steps in (15, 40, 80, 150):
        got = family.expected_steps(family.size_for_steps(steps))
        assert abs(got - steps) <= max(3, steps * 0.05), (steps, got)
    assert family.expected_steps(family.size_for_steps(5)) <= 8


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_generation_is_deterministic(name):
    family = FAMILIES[name]()
    a, b = family.generate(7, 12), family.generate(7, 12)
    assert a.setup == b.setup and a.truth == b.truth
    assert family.generate(8, 12).setup != a.setup
