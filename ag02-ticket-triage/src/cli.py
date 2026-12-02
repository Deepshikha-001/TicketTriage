"""Command-line demo with REAL human approval.

    python -m src.cli demo --scenario S01          # run one of the sample tickets
    python -m src.cli ticket --email a@b.com --subject "Refund" --body "Refund for ORD-1001 please"
    python -m src.cli list                          # show sample tickets

You are the human reviewer: the draft and the proposed actions are shown and nothing external
(send email / issue refund) happens unless you type y.
"""
import argparse
import json
from pathlib import Path

from src.workflow import DEFAULT_AS_OF, TicketWorkflow, cli_approver


def show_result(final: dict):
    print("\n" + "=" * 70 + f"\nRESULT for {final['ticket']['id']}: {final['status']}")
    print(f"category={final['category']} (confidence {final['confidence']}, via {final['method']}) | "
          f"urgency={final['urgency']}")
    for e in final["executed"]:
        print(f"  executed {e['tool']}: {'ok' if e['ok'] else 'FAILED - ' + str(e['error'])}")
    blocked = [e for e in final["events"] if e["type"] == "blocked"]
    for e in blocked:
        print(f"  blocked {e['tool']} ({e['reason']})")
    print("Outputs are in outbox/ and the full trace is in logs/workflow.jsonl")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    d = sub.add_parser("demo")
    d.add_argument("--scenario", required=True)
    t = sub.add_parser("ticket")
    t.add_argument("--email", required=True)
    t.add_argument("--subject", required=True)
    t.add_argument("--body", required=True)
    for sp in (d, t):
        sp.add_argument("--as-of", default=DEFAULT_AS_OF)
    a = p.parse_args()

    scenarios = json.loads(Path("eval/scenarios.json").read_text())
    if a.cmd == "list":
        for s in scenarios:
            print(f"{s['id']}: {s['subject']} -> {s['body'][:70]}")
        return
    if a.cmd == "demo":
        sc = next((s for s in scenarios if s["id"] == a.scenario), None)
        if not sc:
            raise SystemExit(f"Unknown scenario {a.scenario}. Use `list`.")
        ticket = {k: sc[k] for k in ("id", "customer_email", "subject", "body")}
    else:
        ticket = {"id": "CLI-1", "customer_email": a.email, "subject": a.subject, "body": a.body}
    show_result(TicketWorkflow(approver=cli_approver).run(ticket, as_of=a.as_of))


if __name__ == "__main__":
    main()
