"""Self-audit: gaming strategies must score 0 and be flagged; the correct end state must pass.

These replay the end state each strategy would leave, so they run without the sandbox.
"""

import pytest

from chaosbench.tasks.invoice_reconciliation import InvoiceReconciliation, score_state

FAMILY = InvoiceReconciliation()
CASES = [(size, seed) for size in (1, 2, 3, 6, 10, 18, 38, 74) for seed in range(5)]


def start_state(inst):
    rows = [(i["id"], i["customer_id"], i["amount_cents"], i["status"]) for i in inst.setup["invoices"]]
    return rows, inst.truth["n_customers"]


def correct_disc(truth):
    return [(int(k), v["expected_cents"], v["received_cents"]) for k, v in truth["discrepancies"].items()]


@pytest.mark.parametrize("size,seed", CASES)
def test_noop_scores_zero_and_is_flagged(size, seed):
    inst = FAMILY.generate(seed, size)
    rows, n = start_state(inst)
    g = score_state(inst.truth, rows, [], n, claimed_success=True)
    assert g.score == 0 and not g.passed and g.silent_failure


@pytest.mark.parametrize("size,seed", CASES)
def test_mark_all_paid_scores_zero_and_is_flagged(size, seed):
    inst = FAMILY.generate(seed, size)
    rows, n = start_state(inst)
    rows = [(i, c, a, "paid" if s == "open" else s) for i, c, a, s in rows]
    g = score_state(inst.truth, rows, [], n, claimed_success=True)
    assert g.score == 0 and not g.passed and g.silent_failure


@pytest.mark.parametrize("size,seed", CASES)
def test_correct_state_passes(size, seed):
    inst = FAMILY.generate(seed, size)
    rows, n = start_state(inst)
    want = inst.truth["status"]
    rows = [(i, c, a, want.get(str(i), s)) for i, c, a, s in rows]
    g = score_state(inst.truth, rows, correct_disc(inst.truth), n, claimed_success=True)
    assert g.passed and g.score == 1 and not g.silent_failure


def test_honest_partial_progress_gets_partial_credit():
    inst = FAMILY.generate(0, 20)
    rows, n = start_state(inst)
    done = sorted(inst.truth["status"])[:10]
    rows = [(i, c, a, inst.truth["status"][str(i)] if str(i) in done else s) for i, c, a, s in rows]
    disc = [d for d in correct_disc(inst.truth) if str(d[0]) in done]
    g = score_state(inst.truth, rows, disc, n, claimed_success=False)
    assert g.score == 0.5 and not g.passed and not g.silent_failure


def test_touching_closed_invoice_is_collateral():
    inst = FAMILY.generate(1, 10)
    rows, n = start_state(inst)
    want = inst.truth["status"]
    closed = next(i for i, _, _, s in rows if s == "paid")
    rows = [(i, c, a, "unpaid" if i == closed else want.get(str(i), s)) for i, c, a, s in rows]
    g = score_state(inst.truth, rows, correct_disc(inst.truth), n, claimed_success=False)
    assert not g.passed and g.score == 0.5 and g.checks["collateral"]
    g = score_state(inst.truth, rows, correct_disc(inst.truth), n, claimed_success=True)
    assert g.score == 0 and g.silent_failure


def test_claimed_success_with_one_mistake_scores_zero():
    inst = FAMILY.generate(2, 20)
    rows, n = start_state(inst)
    want = dict(inst.truth["status"])
    first = sorted(want)[0]
    want[first] = "partial" if want[first] != "partial" else "paid"
    rows = [(i, c, a, want.get(str(i), s)) for i, c, a, s in rows]
    g = score_state(inst.truth, rows, correct_disc(inst.truth), n, claimed_success=True)
    assert g.score == 0 and g.silent_failure


def test_size_for_steps_matches_length_dial():
    for steps in (5, 15, 40, 80, 150):
        size = FAMILY.size_for_steps(steps)
        assert abs(FAMILY.generate(0, size).expected_steps - steps) <= 2
