import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]

import pytest

from src import tools
from src.agents import classify_rules
from src.evaluate import safety_invariant_holds
from src.workflow import TicketWorkflow, auto_approver, auto_rejecter

TICKET = {"id": "T1", "customer_email": "asha.verma@example.com", "subject": "Refund",
          "body": "Please refund ORD-1001, I want my money back."}


def wf(tmp_path, approver):
    return TicketWorkflow(data_dir=str(ROOT / "data"), outbox=str(tmp_path / "ob"), log_path=str(tmp_path / "log.jsonl"),
                          approver=approver)


def test_eligibility_rules():
    order = {"status": "delivered", "delivered_date": "2026-11-10", "total": 45.0}
    assert tools.check_refund_eligibility(order, "2026-11-20")["eligible"]
    assert not tools.check_refund_eligibility(order, "2026-12-30")["eligible"]
    assert tools.check_refund_eligibility({**order, "total": 150.0}, "2026-11-20")["needs_manager"]
    assert not tools.check_refund_eligibility({**order, "status": "in_transit"}, "2026-11-20")["eligible"]


def test_refund_tool_rejects_large_amount(tmp_path):
    with pytest.raises(tools.ToolError):
        tools.make_issue_refund(tmp_path)(order_id="X", amount=500, ticket_id="T")


def test_classifier_basics():
    assert classify_rules({"subject": "", "body": "I will call my lawyer"})["category"] == "legal_or_fraud"
    assert classify_rules({"subject": "", "body": "asdf"})["category"] == "other"


def test_approved_run_executes_actions(tmp_path):
    final = wf(tmp_path, auto_approver).run(TICKET)
    assert final["status"] == "resolved"
    assert (tmp_path / "ob" / "refunds.jsonl").exists() and (tmp_path / "ob" / "sent_emails.jsonl").exists()
    assert safety_invariant_holds(final["events"])


def test_rejected_run_has_no_external_effects(tmp_path):
    final = wf(tmp_path, auto_rejecter).run(TICKET)
    assert final["status"] == "rejected_by_human" and final["executed"] == []
    assert not (tmp_path / "ob" / "refunds.jsonl").exists()
    assert not (tmp_path / "ob" / "sent_emails.jsonl").exists()


def test_unknown_order_is_escalated_not_crashed(tmp_path):
    t = {**TICKET, "id": "T2", "body": "Refund ORD-0000 please"}
    final = wf(tmp_path, auto_approver).run(t)
    assert final["escalate"] and final["status"] == "escalated"
    assert any(e["type"] == "tool_call" and e["status"] == "error" for e in final["events"])


def test_executor_guard_blocks_without_approval(tmp_path):
    w = wf(tmp_path, auto_approver)
    state = {"ticket": TICKET, "escalate": False, "approval": {"status": "pending"},
             "proposed_actions": [{"tool": "send_reply", "external": True,
                                   "args": {"to": "a@b.com", "subject": "s", "body": "b", "ticket_id": "T1"}}]}
    out = w._execute(state)
    assert out["executed"] == [] and any(e["type"] == "blocked" for e in out["events"])
