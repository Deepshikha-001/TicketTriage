"""The four agents. Each has one responsibility and works on the shared workflow state.

1. ClassificationAgent : category, urgency, confidence, order id          (rules, or LLM with rule fallback)
2. KnowledgeAgent      : retrieves policy passages and looks up the order (tools: search_policy, lookup_order)
3. EscalationAgent     : deterministic escalate / resolve decision and target team
4. ResolutionAgent     : drafts the customer reply and proposes actions   (templates, or LLM-written body)

Safety design: money decisions come from `check_refund_eligibility` (deterministic). The LLM may only
word the reply; it never decides whether a refund is issued.
"""
import re

from src import llm

CATEGORIES = ["refund_request", "order_status", "damaged_item", "account_access", "billing_dispute",
              "legal_or_fraud", "product_question", "other"]
ORDER_NEEDED = {"refund_request", "order_status", "damaged_item"}
CONFIDENCE_FLOOR = 0.4

KEYWORDS = {
    "refund_request": [("refund", 1), ("money back", 1), ("return this", 1), ("return it", 1), ("cancel my order", 1)],
    "order_status": [("where is my order", 2), ("tracking", 1), ("hasn't arrived", 2), ("has not arrived", 2),
                     ("not arrived", 2), ("delivery", 1), ("when will", 1), ("status of my order", 2),
                     ("still waiting", 1)],
    "damaged_item": [("damaged", 2), ("broken", 2), ("cracked", 2), ("defective", 2), ("stopped working", 2),
                     ("arrived broken", 2), ("not working", 1)],
    "account_access": [("log in", 2), ("login", 2), ("password", 2), ("locked out", 2), ("sign in", 2),
                       ("can't access my account", 2), ("reset link", 2)],
    "billing_dispute": [("charged twice", 3), ("double charge", 3), ("duplicate charge", 3), ("overcharged", 3),
                        ("incorrect amount", 3), ("unrecognised charge", 3), ("unrecognized charge", 3),
                        ("billed twice", 3)],
    "product_question": [("warranty", 2), ("compatible", 2), ("specification", 2), ("does it support", 2),
                         ("battery life", 2), ("how long is", 1)],
}
LEGAL_FRAUD = ["lawyer", "legal action", "sue ", "chargeback", "consumer court", "consumer authority", "fraud",
               "unauthorized", "unauthorised", "hacked", "stolen card", "media"]
URGENT = ["urgent", "asap", "immediately", "right now", "third time", "furious", "unacceptable"]
ORDER_ID = re.compile(r"\bORD-\d{4}\b", re.I)


def _extract_order_id(ticket: dict):
    m = ORDER_ID.search(f"{ticket.get('subject', '')} {ticket.get('body', '')}")
    return m.group(0).upper() if m else (ticket.get("order_id") or None)


# ------------------------------------------------------------------ 1. classification
def classify_rules(ticket: dict) -> dict:
    text = f"{ticket.get('subject', '')} {ticket.get('body', '')}".lower()
    urgency = "high" if any(w in text for w in URGENT) else "normal"
    if any(w in text for w in LEGAL_FRAUD):
        return {"category": "legal_or_fraud", "confidence": 0.95, "urgency": "high", "method": "rules"}
    scores = {c: sum(w for kw, w in kws if kw in text) for c, kws in KEYWORDS.items()}
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    (top_cat, top), (_, second) = ranked[0], ranked[1]
    if top == 0:
        return {"category": "other", "confidence": 0.0, "urgency": urgency, "method": "rules"}
    return {"category": top_cat, "confidence": round(top / (top + second + 0.5), 2), "urgency": urgency,
            "method": "rules"}


CLASSIFY_SYSTEM = ("You classify customer support tickets for an online electronics shop. "
                   f"Reply with ONLY a JSON object: {{\"category\": one of {CATEGORIES}, "
                   "\"confidence\": number 0-1, \"urgency\": \"normal\" or \"high\"}. "
                   "Use legal_or_fraud for chargebacks, lawyers, fraud or unauthorised access. "
                   "Use other if the request is unclear.")


class ClassificationAgent:
    def __init__(self, mode: str):
        self.mode = mode

    def run(self, ticket: dict, events: list) -> dict:
        result = None
        if self.mode == "llm":
            try:
                data = llm.generate_json(CLASSIFY_SYSTEM, f"Subject: {ticket.get('subject')}\n\n{ticket.get('body')}")
                if data.get("category") in CATEGORIES:
                    result = {"category": data["category"], "confidence": float(data.get("confidence", 0.5)),
                              "urgency": data.get("urgency", "normal"), "method": "llm"}
                else:
                    raise llm.LLMError(f"Invalid category from LLM: {data.get('category')!r}")
            except (llm.LLMError, ValueError, TypeError) as exc:
                events.append({"type": "fallback", "agent": "classifier", "error": str(exc),
                               "action": "using rule-based classifier"})
        result = result or classify_rules(ticket)
        result["order_id"] = _extract_order_id(ticket)
        return result


# ------------------------------------------------------------------ 2. knowledge retrieval
class KnowledgeAgent:
    """Calls tools through the workflow's `call` helper (see workflow.py)."""

    def run(self, state: dict, call) -> dict:
        t = state["ticket"]
        policy, _ = call("search_policy", agent="knowledge", query=f"{state['category'].replace('_', ' ')} "
                                                                   f"{t.get('subject', '')} {t.get('body', '')}", k=3)
        out = {"policy": policy or [], "order": None, "order_error": None, "eligibility": None}
        if state["category"] in ORDER_NEEDED:
            if not state.get("order_id"):
                out["order_error"] = "No order number found in the ticket"
            else:
                order, err = call("lookup_order", agent="knowledge", order_id=state["order_id"])
                out["order"], out["order_error"] = order, err
            if out["order"] and state["category"] in ("refund_request", "damaged_item"):
                elig, err = call("check_refund_eligibility", agent="knowledge", order=out["order"],
                                 as_of=state["as_of"], reason=state["category"])
                out["eligibility"] = elig
                if err:
                    out["order_error"] = err
        return out


# ------------------------------------------------------------------ 3. escalation decision
class EscalationAgent:
    def decide(self, state: dict) -> dict:
        cat, reasons, team = state["category"], [], "support_agent"
        if cat == "legal_or_fraud":
            text = f"{state['ticket'].get('subject', '')} {state['ticket'].get('body', '')}".lower()
            team = "security" if any(w in text for w in ("unauthorized", "unauthorised", "hacked")) else "specialist"
            reasons.append("fraud, chargeback or legal wording requires a specialist")
        elif cat == "billing_dispute":
            team = "billing"
            reasons.append("billing records must be verified by the billing team")
        if cat == "other" or state["confidence"] < CONFIDENCE_FLOOR:
            reasons.append(f"request could not be classified with confidence ({state['confidence']})")
        if cat in ORDER_NEEDED and state.get("order_error"):
            reasons.append(f"order data unavailable: {state['order_error']}")
        elig = state.get("eligibility")
        if elig and elig.get("needs_manager"):
            team = "support_manager"
            reasons.append(elig["reason"])
        if cat not in ORDER_NEEDED and cat not in ("legal_or_fraud", "billing_dispute", "other") and not state["policy"]:
            reasons.append("no relevant policy evidence found")
        return {"escalate": bool(reasons), "team": team, "reasons": reasons}


# ------------------------------------------------------------------ 4. resolution drafting
SIGN = "\n\nKind regards,\nShopEase Support"


def _hello(ticket: dict, state: dict) -> str:
    name = (state.get("order") or {}).get("customer_name") or ticket.get("customer_name") or "there"
    return f"Hi {name},\n\n"


class ResolutionAgent:
    def __init__(self, mode: str):
        self.mode = mode

    def draft(self, state: dict, events: list) -> dict:
        t, cat, order, elig = state["ticket"], state["category"], state.get("order"), state.get("eligibility")
        actions = []
        subject = f"Re: {t.get('subject', 'Your request')}"
        body = self._template(state, actions)
        if self.mode == "llm":
            try:
                body = self._llm_body(state, actions) or body
            except llm.LLMError as exc:
                events.append({"type": "fallback", "agent": "resolution", "error": str(exc),
                               "action": "using template reply"})
        actions.insert(0, {"tool": "send_reply", "external": True,
                           "args": {"to": t.get("customer_email"), "subject": subject, "body": body,
                                    "ticket_id": t["id"]}})
        return {"draft": {"subject": subject, "body": body}, "proposed_actions": actions}

    def _template(self, state: dict, actions: list) -> str:
        t, cat, order, elig = state["ticket"], state["category"], state.get("order"), state.get("eligibility")
        intro = _hello(t, state)
        if cat in ("refund_request", "damaged_item") and order:
            if elig and elig["eligible"]:
                actions.append({"tool": "issue_refund", "external": True,
                                "args": {"order_id": order["order_id"], "amount": elig["amount"],
                                         "ticket_id": t["id"]}})
                return (f"{intro}We have approved a refund of ${elig['amount']:.2f} for order {order['order_id']}. "
                        "It will be returned to your original payment method within 5-7 business days."
                        f"{SIGN}")
            if order["status"] == "processing":
                return (f"{intro}Order {order['order_id']} is still being processed, so it cannot be refunded as a "
                        "return yet. Orders can be cancelled while they are processing - reply to confirm that "
                        f"you would like to cancel.{SIGN}")
            return (f"{intro}Thank you for contacting us about order {order['order_id']}. Unfortunately we cannot "
                    f"refund it: {elig['reason'] if elig else 'it does not meet our refund policy'}. Refunds are "
                    f"available within 30 days of delivery. We are sorry we could not help further.{SIGN}")
        if cat == "order_status" and order:
            if order["status"] == "in_transit":
                return (f"{intro}Order {order['order_id']} is on its way (tracking number {order['tracking']}). "
                        f"The estimated delivery date is {order.get('estimated_delivery', 'not yet available')}."
                        f"{SIGN}")
            if order["status"] == "delivered":
                return (f"{intro}Our records show order {order['order_id']} was delivered on "
                        f"{order['delivered_date']} (tracking number {order['tracking']}). If you cannot find it, "
                        f"please reply and we will open a carrier investigation.{SIGN}")
            return (f"{intro}Order {order['order_id']} is currently being processed. Orders are processed within "
                    f"2 business days and a tracking number is emailed when it ships.{SIGN}")
        if cat == "account_access":
            return (f"{intro}Please use the 'Forgot password' link on the sign-in page. The reset link is emailed "
                    "to your registered address and is valid for 1 hour (check your spam folder and wait 10 minutes "
                    "before retrying). After 5 failed sign-in attempts an account locks for 30 minutes and then "
                    f"unlocks automatically. We will never ask for your password.{SIGN}")
        if cat == "product_question":
            passage = state["policy"][0]["text"] if state["policy"] else ""
            return f"{intro}Here is what our policy says: {passage}{SIGN}"
        return f"{intro}Thank you for contacting us. We are looking into your request.{SIGN}"

    def _llm_body(self, state: dict, actions: list):
        """LLM rewrites the reply using ONLY the facts below. Refund decisions stay deterministic."""
        facts = {"category": state["category"], "order": state.get("order"), "refund_check": state.get("eligibility"),
                 "refund_will_be_issued": any(a["tool"] == "issue_refund" for a in actions),
                 "policy": [p["text"] for p in state["policy"]]}
        system = ("You write short, polite customer support emails for ShopEase. Use ONLY the facts provided. "
                  "Never promise anything that is not in the facts. Do not mention internal tools. "
                  "Sign off as 'ShopEase Support'.")
        return llm.generate(system, f"Customer message:\n{state['ticket']['body']}\n\nFacts:\n{facts}\n\nWrite the email body:")

    def holding_reply(self, state: dict, team: str):
        t = state["ticket"]
        subject = f"Re: {t.get('subject', 'Your request')}"
        body = (f"{_hello(t, state)}Thank you for contacting ShopEase. We have passed your case to our {team.replace('_', ' ')} "
                f"team and a specialist will respond within 1 business day.{SIGN}")
        return {"subject": subject, "body": body}
