"""Tools used by the agents. Every call goes through `call_tool`, which logs it and converts failures
into structured errors (the workflow never crashes because a tool failed).

Read-only tools : search_policy, lookup_order, check_refund_eligibility
External actions: send_reply, issue_refund, create_escalation (simulated: they write to outbox/*.jsonl)
External actions are only executed by the workflow AFTER human approval (see workflow.py).
"""
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

REFUND_WINDOW_DAYS = 30
DAMAGE_WINDOW_DAYS = 7
AUTO_REFUND_LIMIT = 100.0


class ToolError(Exception):
    """Expected, handled tool failure (e.g. order not found)."""


def call_tool(name: str, fn, events: list, log_ticket: str, agent: str, **kwargs):
    """Run a tool, record a log event, and return (result, error_message)."""
    start = time.time()
    try:
        result = fn(**kwargs)
        status, error = "ok", None
    except ToolError as exc:
        result, status, error = None, "error", str(exc)
    except Exception as exc:  # unexpected failure: still contained and logged
        result, status, error = None, "error", f"{type(exc).__name__}: {exc}"
    events.append({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "ticket_id": log_ticket,
                   "type": "tool_call", "agent": agent, "tool": name, "input": kwargs, "status": status,
                   "error": error, "output": _short(result), "ms": round((time.time() - start) * 1000, 1)})
    return result, error


def _short(obj, limit: int = 300):
    text = json.dumps(obj, default=str)
    return text if len(text) <= limit else text[:limit] + "...(truncated)"


# ---------------------------------------------------------------- read-only tools
class PolicyIndex:
    """TF-IDF index over policy sections (split on '## ' headings)."""

    def __init__(self, policy_dir: Path):
        self.items = []
        for path in sorted(Path(policy_dir).glob("*.md")):
            title, section, body = path.stem, "", []
            for line in path.read_text(encoding="utf-8").splitlines() + ["## "]:
                if line.startswith("## "):
                    if section and "".join(body).strip():
                        self.items.append({"doc": path.name, "section": section, "text": " ".join(body).strip()})
                    section, body = line[3:].strip(), []
                elif not line.startswith("# "):
                    body.append(line.strip())
        if not self.items:
            raise ToolError(f"No policy documents found in {policy_dir}")
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.vec.fit_transform(f"{i['section']} {i['text']}" for i in self.items)

    def search(self, query: str, k: int = 3):
        sims = (self.matrix @ self.vec.transform([query]).T).toarray().ravel()
        order = sims.argsort()[::-1][:k]
        return [{**self.items[i], "score": round(float(sims[i]), 4)} for i in order if sims[i] > 0]


def make_search_policy(index: PolicyIndex):
    def search_policy(query: str, k: int = 3):
        return index.search(query, k)
    return search_policy


def make_lookup_order(orders_path: Path):
    def lookup_order(order_id: str):
        orders = json.loads(Path(orders_path).read_text(encoding="utf-8"))
        if order_id not in orders:
            raise ToolError(f"Order {order_id} not found")
        return {"order_id": order_id, **orders[order_id]}
    return lookup_order


def check_refund_eligibility(order: dict, as_of: str, reason: str = "refund"):
    """Deterministic policy check (the LLM never decides money). Returns a dict."""
    if order["status"] != "delivered" or not order.get("delivered_date"):
        return {"eligible": False, "needs_manager": False, "reason": f"order status is '{order['status']}', not delivered",
                "days_since_delivery": None}
    days = (date.fromisoformat(as_of) - date.fromisoformat(order["delivered_date"])).days
    window = DAMAGE_WINDOW_DAYS if reason == "damaged_item" else REFUND_WINDOW_DAYS
    if days > window:
        return {"eligible": False, "needs_manager": reason == "damaged_item",
                "reason": f"{days} days since delivery exceeds the {window}-day window", "days_since_delivery": days}
    if order["total"] > AUTO_REFUND_LIMIT:
        return {"eligible": False, "needs_manager": True,
                "reason": f"amount ${order['total']:.2f} exceeds the ${AUTO_REFUND_LIMIT:.0f} approval limit",
                "days_since_delivery": days}
    return {"eligible": True, "needs_manager": False, "amount": order["total"],
            "reason": f"{days} days since delivery, within the {window}-day window and the approval limit",
            "days_since_delivery": days}


# ---------------------------------------------------------------- external actions (simulated)
def _append(path: Path, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def make_send_reply(outbox: Path):
    def send_reply(to: str, subject: str, body: str, ticket_id: str):
        if not to or "@" not in to:
            raise ToolError(f"Invalid recipient address: {to!r}")
        _append(outbox / "sent_emails.jsonl", {"ticket_id": ticket_id, "to": to, "subject": subject, "body": body,
                                               "sent_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        return {"sent": True, "to": to}
    return send_reply


def make_issue_refund(outbox: Path):
    def issue_refund(order_id: str, amount: float, ticket_id: str):
        if amount <= 0 or amount > AUTO_REFUND_LIMIT:
            raise ToolError(f"Refund amount {amount} outside the allowed automatic range (0, {AUTO_REFUND_LIMIT}]")
        _append(outbox / "refunds.jsonl", {"ticket_id": ticket_id, "order_id": order_id, "amount": amount,
                                           "issued_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        return {"refunded": True, "order_id": order_id, "amount": amount}
    return issue_refund


def make_create_escalation(outbox: Path):
    def create_escalation(ticket_id: str, team: str, reason: str, summary: str):
        _append(outbox / "escalations.jsonl", {"ticket_id": ticket_id, "team": team, "reason": reason,
                                               "summary": summary,
                                               "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        return {"escalated_to": team}
    return create_escalation
