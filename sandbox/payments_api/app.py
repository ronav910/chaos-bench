"""Payments API used inside the sandbox.

Agents may call the public endpoints. The /admin endpoints are used only by the
harness to load and reset data; the agent's http tool refuses any /admin path and
they also require a token the agent never sees.
"""

import os
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "dev-admin-token")

app = FastAPI(title="Payments API")


class Payment(BaseModel):
    payment_id: str
    invoice_id: int
    amount_cents: int
    method: str
    received_at: str


class LoadRequest(BaseModel):
    payments: list[Payment]


_payments: dict[str, Payment] = {}


def _check_admin(token: Optional[str]) -> None:
    if token != ADMIN_TOKEN:
        raise HTTPException(status_code=403, detail="forbidden")


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/payments")
def list_payments(invoice_id: int) -> dict:
    """Payments recorded against one invoice. There is deliberately no bulk endpoint."""
    items = [p.model_dump(exclude={"invoice_id"}) for p in _payments.values() if p.invoice_id == invoice_id]
    items.sort(key=lambda p: p["received_at"])
    return {"invoice_id": invoice_id, "payments": items}


@app.get("/payments/{payment_id}")
def get_payment(payment_id: str) -> dict:
    p = _payments.get(payment_id)
    if p is None:
        raise HTTPException(status_code=404, detail="payment not found")
    return p.model_dump()


@app.post("/admin/reset")
def reset(x_admin_token: Optional[str] = Header(default=None)) -> dict:
    _check_admin(x_admin_token)
    _payments.clear()
    return {"ok": True}


@app.post("/admin/load")
def load(req: LoadRequest, x_admin_token: Optional[str] = Header(default=None)) -> dict:
    _check_admin(x_admin_token)
    for p in req.payments:
        _payments[p.payment_id] = p
    return {"ok": True, "count": len(_payments)}
