"""Legacy CRM (read-only): the source system for customer_record_migration."""

from fastapi import HTTPException

from common import make_app, paginate

_contacts: dict[int, dict] = {}


def _load(body: dict) -> None:
    for c in body["contacts"]:
        _contacts[c["id"]] = c


app = make_app("Legacy CRM", _contacts.clear, _load)


@app.get("/contacts")
def list_contacts(page: int = 1) -> dict:
    """Contact ids only, one page at a time. Details come from GET /contacts/{id}."""
    return paginate(sorted(_contacts), page)


@app.get("/contacts/{contact_id}")
def get_contact(contact_id: int) -> dict:
    c = _contacts.get(contact_id)
    if c is None:
        raise HTTPException(status_code=404, detail="contact not found")
    return c
