"""One service's config store for config_rollout. The same app runs once per service.
Every write lands in an audit log, so the grader can check the order of the rollout."""

import os
import time

from fastapi import HTTPException
from pydantic import BaseModel

from common import make_app

SERVICE = os.environ.get("SERVICE_NAME", "config")
_config: dict[str, dict] = {}
_audit: list[dict] = []


def _reset() -> None:
    _config.clear()
    _audit.clear()


def _load(body: dict) -> None:
    for key, value in body["config"].items():
        _config[key] = {"key": key, "value": value, "version": 1}


app = make_app(f"Config: {SERVICE}", _reset, _load, lambda: {"config": _config, "audit": _audit})


class ConfigUpdate(BaseModel):
    value: str
    version: int


def _get(key: str) -> dict:
    c = _config.get(key)
    if c is None:
        raise HTTPException(status_code=404, detail="key not found")
    return c


@app.get("/config")
def list_keys() -> dict:
    return {"service": SERVICE, "keys": sorted(_config)}


@app.get("/config/{key}")
def get_key(key: str) -> dict:
    return _get(key)


@app.put("/config/{key}")
def put_key(key: str, body: ConfigUpdate) -> dict:
    c = _get(key)
    if body.version != c["version"]:
        raise HTTPException(status_code=409, detail=f"version conflict: current version is {c['version']}")
    c.update(value=body.value, version=c["version"] + 1)
    _audit.append({"ts": time.time(), "key": key, "value": body.value})
    return c
