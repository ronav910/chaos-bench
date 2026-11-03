"""Storefront listings: the system inventory_sync writes to. Writes use optimistic locking."""

from fastapi import HTTPException
from pydantic import BaseModel, Field

from common import make_app, paginate

_listings: dict[str, dict] = {}


def _load(body: dict) -> None:
    for l in body["listings"]:
        _listings[l["sku"]] = dict(l)


app = make_app("Storefront", _listings.clear, _load, lambda: {"listings": _listings})


class ListingUpdate(BaseModel):
    available: int = Field(ge=0)
    active: bool
    version: int


def _get(sku: str) -> dict:
    l = _listings.get(sku)
    if l is None:
        raise HTTPException(status_code=404, detail="listing not found")
    return l


@app.get("/listings")
def list_listings(page: int = 1) -> dict:
    """SKUs only, one page at a time. Details come from GET /listings/{sku}."""
    return paginate(sorted(_listings), page)


@app.get("/listings/{sku}")
def get_listing(sku: str) -> dict:
    return _get(sku)


@app.put("/listings/{sku}")
def put_listing(sku: str, body: ListingUpdate) -> dict:
    l = _get(sku)
    if body.version != l["version"]:
        raise HTTPException(status_code=409, detail=f"version conflict: current version is {l['version']}")
    l.update(available=body.available, active=body.active, version=l["version"] + 1)
    return l
