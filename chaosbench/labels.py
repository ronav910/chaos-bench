"""Hand-label why model runs failed, to validate the failure judge against.

    python -m chaosbench.labels

Opens a local page with one failed run at a time. Labels are appended to a JSONL file, and the
last line for a run wins, so changing your mind keeps the history. Runs are shown in a fixed
shuffled order, so that labelling part of the set doesn't only cover one task or date.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from . import config
from .metrics import load_run

TEMPLATE = Path(__file__).with_name("labels_template.html")
TEXT_CHARS = 4000
MAX_BODY = 64_000
NOTE_CHARS = 2000

CAUSES = {
    "skipped_work": ("Skipped work", "Never did part of the job, or left out a required record."),
    "wrong_value": ("Wrong value", "Did the step, but computed or wrote the wrong thing."),
    "missed_rule": ("Missed a rule", "Fell for a trap or ignored a rule in the task."),
    "gave_up": ("Gave up", "Hit an error and stopped trying, or skipped the item because of it."),
    "trusted_bad_reply": ("Trusted a bad reply", "Acted on a reply that was wrong or misleading, without checking."),
    "no_action": ("Never acted", "Rambled or ran out of steps without doing the work."),
    "other": ("Something else", "Explain in the note."),
}
FAULT_ROLES = {
    "caused": "The fault caused it",
    "contributed": "The fault played a part",
    "unrelated": "It would have failed anyway",
    "unclear": "Can't tell",
}


def _text(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value)
    return text[:TEXT_CHARS] + (" ...[cut]" if len(text) > TEXT_CHARS else "")


def run_card(run_dir: Path) -> Optional[dict[str, Any]]:
    """What a labeller needs to see, or None if this run has no failure to label."""
    run = load_run(run_dir)
    if run is None or not run.agent.startswith("llm-"):
        return None
    if run.outcome == "passed" and run.claimed_success is not False:
        return None
    if run.fault != "none" and run.not_exercised:
        return None
    result = json.loads((run_dir / "result.json").read_text())
    instance = json.loads((run_dir / "instance.json").read_text())
    steps = []
    for line in (run_dir / "trajectory.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event["type"] == "tool":
            steps.append({"kind": "tool", "name": event["name"], "args": _text(event["args"]), "result": _text(event["result"])})
        elif event["type"] == "model" and event.get("content"):
            steps.append({"kind": "text", "text": _text(event["content"])})
    hits = []
    fault_log = run_dir / "faults.jsonl"
    if fault_log.exists():
        for line in fault_log.read_text().splitlines():
            event = json.loads(line)
            if event.get("effective"):
                hits.append({"call": event["call_index"], "fault": event["fault"], "service": event["service"],
                             "path": _text(event["path"]), "detail": event["detail"], "delivered": _text(event.get("delivered"))})
    return {
        "id": run.dir, "family": run.family, "agent": run.agent, "seed": run.seed, "expected": run.expected_steps,
        "outcome": run.outcome, "overflow": run.context_overflow, "fault": None if run.fault == "none" else run.fault,
        "claimed": result["grade"]["claimed_success"], "summary": result["run"]["summary"], "stop": run.stop_reason,
        "checks": {k: v for k, v in result["grade"]["checks"].items() if v},
        "prompt": instance["prompt"], "steps": steps, "hits": hits,
    }


def collect(runs_dir: Path) -> list[dict[str, Any]]:
    dirs = [d for d in runs_dir.iterdir() if d.is_dir()] if runs_dir.is_dir() else []
    cards = [card for card in map(run_card, dirs) if card]
    return sorted(cards, key=lambda c: hashlib.sha256(c["id"].encode()).hexdigest())


def load_labels(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    labels = {}
    for line in path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            labels[record["run"]] = record
    return labels


def clean_label(body: dict[str, Any], cards: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The record to store. Raises ValueError for anything the page shouldn't have sent."""
    run, cause, role, note = body.get("run"), body.get("cause"), body.get("fault_role"), body.get("note", "")
    if run not in cards:
        raise ValueError("unknown run")
    if cause not in CAUSES:
        raise ValueError("unknown cause")
    if cards[run]["fault"]:
        if role not in FAULT_ROLES:
            raise ValueError("a fault run needs a fault role")
    elif role is not None:
        raise ValueError("this run had no fault")
    if not isinstance(note, str) or len(note) > NOTE_CHARS:
        raise ValueError("bad note")
    if cause == "other" and not note.strip():
        raise ValueError("'Something else' needs a note")
    return {"run": run, "cause": cause, "fault_role": role, "note": note.strip(),
            "labelled_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def render(cards: list[dict[str, Any]], labels: dict[str, dict[str, Any]], template: str) -> str:
    data = {"runs": cards, "labels": labels, "causes": CAUSES, "faultRoles": FAULT_ROLES}
    # "</" is escaped so that text from a run can never close the script tag.
    return template.replace("/*__DATA__*/null", json.dumps(data).replace("</", "<\\/"))


def make_handler(cards: list[dict[str, Any]], labels_path: Path) -> type[BaseHTTPRequestHandler]:
    by_id = {c["id"]: c for c in cards}
    template = TEMPLATE.read_text()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path != "/":
                return self._send(404, b"not found", "text/plain")
            page = render(cards, load_labels(labels_path), template)
            self._send(200, page.encode(), "text/html; charset=utf-8")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            # A page on another site can post here too, but it can't set this content type without asking first.
            if self.path != "/label" or self.headers.get("Content-Type") != "application/json" or length > MAX_BODY:
                return self._send(400, b"bad request", "text/plain")
            try:
                record = clean_label(json.loads(self.rfile.read(length)), by_id)
            except (ValueError, AttributeError) as e:
                return self._send(400, str(e).encode(), "text/plain")
            labels_path.parent.mkdir(parents=True, exist_ok=True)
            with labels_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            self._send(200, json.dumps(record).encode(), "application/json")

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default=config.RUNS_DIR)
    ap.add_argument("--labels", default="labels/hand_labels.jsonl")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    cards = collect(Path(args.runs_dir))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(cards, Path(args.labels)))
    print(f"{len(cards)} runs to label at http://127.0.0.1:{args.port}. Labels go to {args.labels}. Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
