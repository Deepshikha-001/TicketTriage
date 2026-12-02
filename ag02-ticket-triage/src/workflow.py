"""LangGraph workflow:

  classify -> gather (policy + order) -> decide --escalate?--> draft_escalation --\\
                                                \\--resolve-->  draft_resolution ---> approval -> execute -> END

* State holds every decision, tool call, output and failure (`events`).
* External actions (send_reply, issue_refund) are executed ONLY if a human reviewer approved them.
  `execute` re-checks the approval itself, so the guard holds even if the graph wiring changes.
* Tool failures never crash the run: they are logged and push the ticket to a human (fail-safe).
"""
import json
import operator
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Callable, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from src import tools
from src.agents import ClassificationAgent, EscalationAgent, KnowledgeAgent, ResolutionAgent

DEFAULT_AS_OF = "2026-11-20"  # fixed "today" so runs and tests are reproducible; override with --as-of


class TicketState(TypedDict, total=False):
    ticket: dict
    as_of: str
    category: str
    confidence: float
    urgency: str
    order_id: Optional[str]
    method: str
    policy: list
    order: Optional[dict]
    order_error: Optional[str]
    eligibility: Optional[dict]
    escalate: bool
    team: str
    reasons: list
    draft: dict
    proposed_actions: list
    approval: dict
    executed: list
    status: str
    events: Annotated[list, operator.add]


# ---------------------------------------------------------------- approvers (the human-in-the-loop hook)
def auto_approver(state: dict) -> dict:
    """EVALUATION ONLY: simulates a reviewer who approves everything. Never use it for real tickets."""
    return {"status": "approved", "reviewer": "auto-approver (evaluation only)", "note": ""}


def auto_rejecter(state: dict) -> dict:
    return {"status": "rejected", "reviewer": "auto-rejecter (evaluation only)", "note": "simulated rejection"}


def cli_approver(state: dict) -> dict:
    print("\n" + "=" * 70 + "\nHUMAN APPROVAL REQUIRED")
    print(f"Ticket {state['ticket']['id']} | category={state['category']} | route="
          f"{'ESCALATE to ' + state['team'] if state['escalate'] else 'RESOLVE'}")
    for r in state.get("reasons", []):
        print(f"  reason: {r}")
    print("\nProposed external actions:")
    for a in state["proposed_actions"]:
        if a.get("external"):
            shown = {k: v for k, v in a["args"].items() if k != "body"}
            print(f"  - {a['tool']}: {shown}")
    print("\n--- Draft reply ---\n" + state["draft"]["body"] + "\n-------------------")
    answer = input("Approve and execute these actions? [y/N]: ").strip().lower()
    return {"status": "approved" if answer == "y" else "rejected", "reviewer": "human (CLI)", "note": ""}


# ---------------------------------------------------------------- workflow
class TicketWorkflow:
    def __init__(self, data_dir="data", outbox="outbox", log_path="logs/workflow.jsonl",
                 mode: Optional[str] = None, approver: Callable = cli_approver):
        self.mode = (mode or os.environ.get("AGENT_MODE", "rules")).lower()
        self.approver, self.log_path, self.outbox = approver, Path(log_path), Path(outbox)
        data = Path(data_dir)
        self.tools = {
            "search_policy": tools.make_search_policy(tools.PolicyIndex(data / "policies")),
            "lookup_order": tools.make_lookup_order(data / "orders.json"),
            "check_refund_eligibility": tools.check_refund_eligibility,
            "send_reply": tools.make_send_reply(self.outbox),
            "issue_refund": tools.make_issue_refund(self.outbox),
            "create_escalation": tools.make_create_escalation(self.outbox),
        }
        self.classifier, self.knowledge = ClassificationAgent(self.mode), KnowledgeAgent()
        self.escalation, self.resolution = EscalationAgent(), ResolutionAgent(self.mode)
        self.graph = self._build()

    # -- helpers
    def _caller(self, state: dict, events: list):
        def call(name, agent, **kwargs):
            return tools.call_tool(name, self.tools[name], events, state["ticket"]["id"], agent, **kwargs)
        return call

    @staticmethod
    def _event(state, type_, agent, **kw):
        return {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "ticket_id": state["ticket"]["id"],
                "type": type_, "agent": agent, **kw}

    # -- nodes
    def _classify(self, state):
        events = []
        res = self.classifier.run(state["ticket"], events)
        events.append(self._event(state, "decision", "classifier", output={k: res[k] for k in
                                  ("category", "confidence", "urgency", "order_id", "method")}))
        return {**res, "events": events}

    def _gather(self, state):
        events = []
        out = self.knowledge.run(state, self._caller(state, events))
        return {**out, "events": events}

    def _decide(self, state):
        d = self.escalation.decide(state)
        ev = self._event(state, "decision", "escalation", output=d)
        return {**d, "events": [ev]}

    def _draft_resolution(self, state):
        events = []
        out = self.resolution.draft(state, events)
        events.append(self._event(state, "decision", "resolution", output={"actions": [a["tool"] for a in
                                                                                       out["proposed_actions"]]}))
        return {**out, "events": events}

    def _draft_escalation(self, state):
        draft = self.resolution.holding_reply(state, state["team"])
        summary = f"{state['category']} | " + "; ".join(state["reasons"])
        actions = [
            {"tool": "create_escalation", "external": False,
             "args": {"ticket_id": state["ticket"]["id"], "team": state["team"], "reason": "; ".join(state["reasons"]),
                      "summary": summary}},
            {"tool": "send_reply", "external": True,
             "args": {"to": state["ticket"].get("customer_email"), "subject": draft["subject"], "body": draft["body"],
                      "ticket_id": state["ticket"]["id"]}}]
        ev = self._event(state, "decision", "escalation", output={"actions": [a["tool"] for a in actions]})
        return {"draft": draft, "proposed_actions": actions, "events": [ev]}

    def _approval(self, state):
        if not any(a["external"] for a in state["proposed_actions"]):
            result = {"status": "not_required", "reviewer": None, "note": ""}
        else:
            result = self.approver(state)
        return {"approval": result, "events": [self._event(state, "approval", "human", output=result)]}

    def _execute(self, state):
        events, executed = [], []
        call = self._caller(state, events)
        for a in state["proposed_actions"]:
            if a["external"] and state["approval"]["status"] != "approved":
                events.append(self._event(state, "blocked", "executor", tool=a["tool"],
                                          reason="no human approval"))
                continue
            _, err = call(a["tool"], agent="executor", **a["args"])
            executed.append({"tool": a["tool"], "ok": err is None, "error": err})
        if state["approval"]["status"] == "rejected":
            status = "rejected_by_human"
        elif state["escalate"]:
            status = "escalated"
        else:
            status = "resolved"
        if any(not e["ok"] for e in executed):
            status += "_with_errors"
        return {"executed": executed, "status": status, "events": events}

    def _build(self):
        g = StateGraph(TicketState)
        for name, fn in [("classify", self._classify), ("gather", self._gather), ("decide", self._decide),
                         ("draft_resolution", self._draft_resolution), ("draft_escalation", self._draft_escalation),
                         ("approval", self._approval), ("execute", self._execute)]:
            g.add_node(name, fn)
        g.add_edge(START, "classify")
        g.add_edge("classify", "gather")
        g.add_edge("gather", "decide")
        g.add_conditional_edges("decide", lambda s: "draft_escalation" if s["escalate"] else "draft_resolution",
                                {"draft_escalation": "draft_escalation", "draft_resolution": "draft_resolution"})
        g.add_edge("draft_resolution", "approval")
        g.add_edge("draft_escalation", "approval")
        g.add_edge("approval", "execute")
        g.add_edge("execute", END)
        return g.compile()

    # -- public API
    def run(self, ticket: dict, as_of: str = DEFAULT_AS_OF) -> dict:
        final = self.graph.invoke({"ticket": ticket, "as_of": as_of, "events": []})
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            for ev in final["events"]:
                f.write(json.dumps(ev, default=str) + "\n")
        return final
