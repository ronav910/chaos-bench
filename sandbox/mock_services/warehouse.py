"""Warehouse (read-only): the source of truth for stock in inventory_sync."""

from fastapi import HTTPException

from common import make_app

_stock: dict[str, dict] = {}


def _load(body: dict) -> None:
    for s in body["stock"]:
        _stock[s["sku"]] = s


app = make_app("Warehouse", _stock.clear, _load)


@app.get("/stock/{sku}")
def get_stock(sku: str) -> dict:
    s = _stock.get(sku)
    if s is None:
        raise HTTPException(status_code=404, detail="sku not in warehouse")
    return s
