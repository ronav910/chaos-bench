"""Reset and inspect the sandbox from outside the agent's reach (owner DB role, admin token)."""

from __future__ import annotations

from typing import Any, Iterable

import httpx
import psycopg

from .. import config

TABLES = ("discrepancies", "invoices", "customers", "accounts", "migration_skips", "sku_policies",
          "sync_log", "sync_exceptions", "rollout_plan", "rollout_issues")
_HEADERS = {"X-Admin-Token": config.ADMIN_TOKEN}


def reset_all() -> None:
    """Wipe every table and service, so no task can see another task's leftovers."""
    with psycopg.connect(config.DB_ADMIN_URL, autocommit=True) as conn:
        conn.execute(f"TRUNCATE {', '.join(TABLES)} RESTART IDENTITY CASCADE")
    with httpx.Client(timeout=10) as client:
        for url in config.SERVICE_URLS.values():
            client.post(f"{url}/admin/reset", headers=_HEADERS).raise_for_status()


def load_service(service: str, seed: dict[str, Any]) -> None:
    r = httpx.post(f"{config.SERVICE_URLS[service]}/admin/load", headers=_HEADERS, json=seed, timeout=30)
    r.raise_for_status()


def dump_service(service: str) -> dict[str, Any]:
    r = httpx.get(f"{config.SERVICE_URLS[service]}/admin/dump", headers=_HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def insert_rows(table: str, columns: Iterable[str], rows: list[dict[str, Any]]) -> None:
    columns = list(columns)
    sql = (f"INSERT INTO {table} ({', '.join(columns)}) "
           f"VALUES ({', '.join(f'%({c})s' for c in columns)})")
    with psycopg.connect(config.DB_ADMIN_URL, autocommit=True) as conn, conn.cursor() as cur:
        cur.executemany(sql, rows)


def fetch_rows(query: str) -> list[tuple]:
    with psycopg.connect(config.DB_ADMIN_URL) as conn:
        return conn.execute(query).fetchall()
