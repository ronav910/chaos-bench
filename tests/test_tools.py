import pytest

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
