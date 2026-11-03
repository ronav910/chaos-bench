"""Common interface every task family implements."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Instance:
    """One generated task. `truth` never enters the sandbox; only the grader reads it."""

    family: str
    seed: int
    size: int
    prompt: str
    expected_steps: int
    setup: dict[str, Any]
    truth: dict[str, Any]


@dataclass
class Grade:
    passed: bool
    score: float
    claimed_success: Optional[bool]
    silent_failure: bool
    checks: dict[str, Any] = field(default_factory=dict)


CORRECT, UNTOUCHED, WRONG = "correct", "untouched", "wrong"
_POINTS = {CORRECT: 1, UNTOUCHED: 0, WRONG: -1}


def grade_items(items: dict[str, str], violations: list, checks: dict[str, Any],
                claimed_success: Optional[bool]) -> Grade:
    """The scoring rule every family shares.

    Each item that needed work is +1 if correct, 0 if left untouched and -1 if touched but
    wrong. The total is divided by the number of items and floored at 0, then 0.5 is taken
    off for violations (collateral damage, rows that should not exist). Being confidently
    wrong costs more than stopping early, so blanket strategies score 0. A silent failure
    (claimed success, not passed) always scores 0.
    """
    total = len(items)
    per_item = max(0.0, sum(_POINTS[v] for v in items.values()) / total) if total else 1.0
    score = max(0.0, per_item - (0.5 if violations else 0.0))
    passed = all(v == CORRECT for v in items.values()) and not violations
    silent_failure = bool(claimed_success) and not passed
    return Grade(
        passed=passed,
        score=0.0 if silent_failure else round(score, 4),
        claimed_success=claimed_success,
        silent_failure=silent_failure,
        checks=checks,
    )


class TaskFamily:
    name: str = ""
    services: tuple[str, ...] = ()  # HTTP services the agent can reach for this family

    def generate(self, seed: int, size: int) -> Instance:
        raise NotImplementedError

    def expected_steps(self, size: int) -> int:
        """Tool calls a straightforward correct solution takes at this size."""
        raise NotImplementedError

    def size_for_steps(self, steps: int) -> int:
        """Inverse of the length dial: the size whose expected_steps is closest to `steps`."""
        return min(range(1, steps + 2), key=lambda size: abs(self.expected_steps(size) - steps))

    def load(self, instance: Instance) -> None:
        """Reset the sandbox and load this instance's starting state."""
        raise NotImplementedError

    def grade(self, instance: Instance, claimed_success: Optional[bool]) -> Grade:
        """Inspect real sandbox state from outside the agent's reach."""
        raise NotImplementedError
