"""Have a local model label why runs failed, and measure it against the hand labels.

    python -m chaosbench.judge --model ollama:qwen3:8b-32k
    python -m chaosbench.judge --report

The judge sees what a hand labeller sees, picks from the same causes, and never sees the hand
labels. Its labels only count once its agreement with them has been reported.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from . import config
from .harness.models import ChatModel
from .labels import CAUSES, FAULT_ROLES, collect, load_labels
from .metrics import context_limit

ATTEMPTS = 2
INSTRUCTIONS = """You review runs of an AI agent that did a job with tools. This run went wrong: \
either the final data is wrong, or the agent said it failed when the data was right.

Read the task, what the agent did, and what an outside grader found. Then call label_run once with \
the main reason it went wrong. If the run had an injected fault, also say whether the fault mattered. \
Judge only from what is shown."""


def label_tool(has_fault: bool) -> dict[str, Any]:
    props: dict[str, Any] = {
        "cause": {"type": "string", "enum": list(CAUSES), "description": "; ".join(f"{k}: {v[1]}" for k, v in CAUSES.items())},
        "reason": {"type": "string", "description": "One sentence on why."},
    }
    required = ["cause", "reason"]
    if has_fault:
        props["fault_role"] = {"type": "string", "enum": list(FAULT_ROLES), "description": "; ".join(f"{k}: {v}" for k, v in FAULT_ROLES.items())}
        required.append("fault_role")
    return {"type": "function", "function": {"name": "label_run", "description": "Record the label for this run.",
                                             "parameters": {"type": "object", "properties": props, "required": required}}}


def describe(card: dict[str, Any]) -> str:
    """The run as text. Everything in it came from the run, so it is data for the judge."""
    lines = ["TASK:", card["prompt"], "", "WHAT THE AGENT DID:"]
    hits = {h["call"]: h for h in card["hits"]}
    call = 0
    for step in card["steps"]:
        if step["kind"] == "text":
            lines.append(f"(agent wrote) {step['text']}")
            continue
        call += 1
        if call in hits:
            lines.append(f"[Injected fault on the next call: {hits[call]['fault']}. {hits[call]['detail'] or ''}]")
        lines += [f"{call}. {step['name']} {step['args']}", f"   reply: {step['result']}"]
    claim = "never reported back" if card["claimed"] is None else f"success={str(card['claimed']).lower()}"
    lines += ["", f"THE AGENT REPORTED: {claim}. {card['summary'] or ''}", "", "THE GRADER FOUND:",
              json.dumps(card["checks"]) if card["checks"] else "The final data is right."]
    if card["fault"]:
        lines += ["", f"INJECTED FAULT: {card['fault']}"]
    return "\n".join(lines)


def parse_label(raw: str, has_fault: bool) -> dict[str, Any]:
    """Raises ValueError unless this is a label from the allowed lists."""
    args = json.loads(raw)
    if not isinstance(args, dict) or args.get("cause") not in CAUSES:
        raise ValueError("unknown cause")
    role = args.get("fault_role") if has_fault else None
    if has_fault and role not in FAULT_ROLES:
        raise ValueError("unknown fault role")
    return {"cause": args["cause"], "fault_role": role, "reason": str(args.get("reason", ""))}


def judge_run(card: dict[str, Any], model: Any) -> dict[str, Any]:
    """One run's record. A judge that can't give a valid label says so, and that run isn't compared."""
    messages = [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": describe(card)}]
    tools = [label_tool(bool(card["fault"]))]
    record: dict[str, Any] = {"run": card["id"], "model": model.spec, "thinking": model.thinking, "cause": None, "fault_role": None}
    started, biggest, tokens = time.monotonic(), 0, 0
    for _ in range(ATTEMPTS):
        reply = model.complete(messages, tools)
        biggest, tokens = max(biggest, reply.prompt_tokens + reply.completion_tokens), tokens + reply.prompt_tokens + reply.completion_tokens
        calls = [c for c in reply.tool_calls if c.name == "label_run"]
        try:
            if not calls:
                raise ValueError("no label_run call")
            record.update(parse_label(calls[0].arguments, bool(card["fault"])))
            record.pop("error", None)
            break
        except ValueError as e:
            record["error"] = str(e)
            messages += [reply.message, {"role": "user", "content": "Call label_run once, using only the allowed values."}]
            # A tool call needs a reply before the next turn.
            if calls:
                messages.insert(-1, {"role": "tool", "tool_call_id": calls[0].id, "content": "Invalid label."})
    limit = context_limit(f"llm-{model.spec}")
    record.update(tokens=tokens, wall_s=round(time.monotonic() - started, 2), overflow=limit is not None and biggest > limit)
    return record


def kappa(pairs: list[tuple[str, str]]) -> Optional[float]:
    """Cohen's kappa: agreement beyond what the two label mixes would give by chance. None if undefined."""
    if not pairs:
        return None
    seen = sum(a == b for a, b in pairs) / len(pairs)
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(left[k] * right[k] for k in left) / len(pairs) ** 2
    return None if chance == 1 else (seen - chance) / (1 - chance)


def agreement(hand: dict[str, dict[str, Any]], judged: dict[str, dict[str, Any]]) -> dict[str, Any]:
    both = [r for r in hand if r in judged]
    valid = [r for r in both if judged[r]["cause"] and not judged[r].get("overflow")]
    causes = [(hand[r]["cause"], judged[r]["cause"]) for r in valid]
    roles = [(hand[r]["fault_role"], judged[r]["fault_role"]) for r in valid if hand[r]["fault_role"]]
    return {
        "hand_labelled": len(hand), "judged": len(both), "compared": len(valid), "left_out": len(both) - len(valid),
        "cause_agreement": sum(a == b for a, b in causes) / len(causes) if causes else None, "cause_kappa": kappa(causes),
        "role_runs": len(roles), "role_agreement": sum(a == b for a, b in roles) / len(roles) if roles else None,
        "disagreements": [{"run": r, "hand": hand[r]["cause"], "judge": judged[r]["cause"], "reason": judged[r].get("reason", "")}
                          for r in valid if hand[r]["cause"] != judged[r]["cause"]],
    }


def format_report(a: dict[str, Any]) -> str:
    pct = lambda x: "-" if x is None else f"{x:.0%}"
    k = "-" if a["cause_kappa"] is None else f"{a['cause_kappa']:.2f}"
    lines = [f"{a['hand_labelled']} hand labels, {a['judged']} also judged, {a['compared']} compared, {a['left_out']} left out (no valid label or overflow).",
             f"Cause: {pct(a['cause_agreement'])} agreement, kappa {k}.",
             f"Fault role: {pct(a['role_agreement'])} agreement on {a['role_runs']} fault runs."]
    if a["disagreements"]:
        lines.append("\nDisagreements:")
        lines += [f"  {d['run']}\n    hand: {d['hand']}, judge: {d['judge']}. {d['reason']}" for d in a["disagreements"]]
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", help="provider:model, e.g. ollama:qwen3:8b-32k")
    ap.add_argument("--thinking", action="store_true", help="keep model reasoning on")
    ap.add_argument("--report", action="store_true", help="compare existing judge labels to the hand labels; calls no model")
    ap.add_argument("--runs-dir", default=config.RUNS_DIR)
    ap.add_argument("--labels", default="labels/hand_labels.jsonl")
    ap.add_argument("--out", default="labels/judge_labels.jsonl")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if not args.report:
        if not args.model:
            ap.error("--model is required unless you pass --report")
        model = ChatModel(args.model, thinking=args.thinking)
        done = load_labels(out)
        cards = [c for c in collect(Path(args.runs_dir)) if not (done.get(c["id"], {}).get("cause") and done[c["id"]]["model"] == args.model)]
        out.parent.mkdir(parents=True, exist_ok=True)
        for i, card in enumerate(cards, 1):
            record = judge_run(card, model)
            with out.open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(f"{i}/{len(cards)} {card['id']}: {record['cause'] or record.get('error')}")
    print(format_report(agreement(load_labels(Path(args.labels)), load_labels(out))))


if __name__ == "__main__":
    main()
