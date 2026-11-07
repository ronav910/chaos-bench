import threading
import time

import psycopg
import pytest

from chaosbench.harness import tools
from chaosbench.harness.tools import ToolError, check_path


@pytest.mark.parametrize("path", [
    "/payments?invoice_id=1042",
    "/payments/pay_0_00001",
    "/health",
    "/payments?next=/admin/reset",  # query strings are not routed
])
def test_allowed_paths(path):
    assert check_path(path) == path


@pytest.mark.parametrize("path", [
    "/admin/reset", "/ADMIN/load", "/Admin", "/payments/../admin/reset", "//admin/reset",
    "/%61dmin/reset", "/%2561dmin/reset", "/payments/%2e%2e/admin", "/payments\\..\\admin",
    "/./admin", "http://localhost:8001/admin/reset", "//evil.example/x", "https://example.com/",
    "payments?invoice_id=1", "", None, 42,
])
def test_blocked_paths(path):
    with pytest.raises(ToolError):
        check_path(path)


class HangingConn:
    """A connection whose statement runs until it's cancelled, as if the agent had lifted the server timeout."""

    def __init__(self):
        self.cancelled = threading.Event()

    def cursor(self):
        conn = self

        class Cursor:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def execute(self, query):
                if not conn.cancelled.wait(timeout=10):
                    raise AssertionError("never cancelled")
                raise psycopg.errors.QueryCanceled("canceling statement due to user request")

        return Cursor()

    def cancel_safe(self):
        self.cancelled.set()

    def close(self):
        pass


def test_sql_is_cancelled_even_if_the_agent_lifts_the_timeout(monkeypatch):
    monkeypatch.setattr("chaosbench.harness.tools.psycopg.connect", lambda *a, **k: HangingConn())
    monkeypatch.setattr(tools, "STATEMENT_TIMEOUT_MS", 10)
    with tools.Toolbox() as toolbox:
        start = time.monotonic()
        out = toolbox.run_sql("SET statement_timeout = 0; SELECT pg_sleep(60)")
    assert out == "ERROR: canceling statement due to statement timeout"
    assert time.monotonic() - start < 5
