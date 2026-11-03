"""Connection settings. Override any of these with environment variables."""

import os

# Owner connection: used by the harness to reset/load data and by graders.
DB_ADMIN_URL = os.environ.get("BENCH_DB_ADMIN_URL", "postgresql://bench:bench@localhost:5433/bench")
# Restricted connection: the only database access the agent gets.
DB_AGENT_URL = os.environ.get("BENCH_DB_AGENT_URL", "postgresql://agent:agent@localhost:5433/bench")

API_URL = os.environ.get("BENCH_API_URL", "http://localhost:8001")
# Every HTTP service in the sandbox, by the name agents use for it.
SERVICE_URLS = {
    "payments": API_URL,
    "crm": os.environ.get("BENCH_CRM_URL", "http://localhost:8002"),
    "warehouse": os.environ.get("BENCH_WAREHOUSE_URL", "http://localhost:8003"),
    "storefront": os.environ.get("BENCH_STOREFRONT_URL", "http://localhost:8004"),
    "billing": os.environ.get("BENCH_BILLING_URL", "http://localhost:8005"),
    "search": os.environ.get("BENCH_SEARCH_URL", "http://localhost:8006"),
    "notifications": os.environ.get("BENCH_NOTIFICATIONS_URL", "http://localhost:8007"),
}
ADMIN_TOKEN = os.environ.get("BENCH_ADMIN_TOKEN", "dev-admin-token")

RUNS_DIR = os.environ.get("BENCH_RUNS_DIR", "runs")
