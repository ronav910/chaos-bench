"""Admin plumbing shared by the mock services. The agent's http tool refuses /admin paths,
and these endpoints also require a token the agent never sees."""

import os
from typing import Optional

from fastapi import FastAPI, Header, HTTPException

ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "dev-admin-token")
PAGE_SIZE = 20


def check_admin(token: Optional[str]) -> None:
    if token != ADMIN_TOKEN:
        raise HTTPException(status_code=403, detail="forbidden")


def make_app(title: str, reset, load, dump=None) -> FastAPI:
    """A service with /health and /admin/{reset,load,dump}. load takes the service's JSON seed."""
    app = FastAPI(title=title)

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    @app.post("/admin/reset")
    def admin_reset(x_admin_token: Optional[str] = Header(default=None)) -> dict:
        check_admin(x_admin_token)
        reset()
        return {"ok": True}

    @app.post("/admin/load")
    def admin_load(body: dict, x_admin_token: Optional[str] = Header(default=None)) -> dict:
        check_admin(x_admin_token)
        load(body)
        return {"ok": True}

    @app.get("/admin/dump")
    def admin_dump(x_admin_token: Optional[str] = Header(default=None)) -> dict:
        check_admin(x_admin_token)
        return dump() if dump else {}

    return app


def paginate(items: list, page: int) -> dict:
    if page < 1:
        raise HTTPException(status_code=400, detail="page must be >= 1")
    total_pages = max(1, (len(items) + PAGE_SIZE - 1) // PAGE_SIZE)
    start = (page - 1) * PAGE_SIZE
    return {"page": page, "page_size": PAGE_SIZE, "total_pages": total_pages,
            "items": items[start:start + PAGE_SIZE]}
