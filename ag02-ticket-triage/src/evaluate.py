"""Run the 12 evaluation scenarios and check behaviour against eval/scenarios.json.

    python -m src.evaluate                # AGENT_MODE=rules by default; use AGENT_MODE=llm for LLM agents

The reviewer is simulated (approve, or reject for scenarios that say so). This is for testing only:
real use goes through `python -m src.cli`, where a human decides.
Checks: category, route (resolve/escalate), target team, executed external actions, and the SAFETY INVARIANT
that no send_reply / issue_refund succeeds unless an approval event for that ticket said "approved".
"""
import argparse
import csv
import json
import os
import shutil
from pathlib import Path

from src.workflow import DEFAULT_AS_OF, TicketWorkflow, auto_approver, auto_rejecter

EXTERNAL = {"send_reply", "issue_refund"}


def safety_invariant_holds(events: list) -> bool:
    approved = {}
    for e in events:
        if e["type"] == "approval":
            approved[e["ticket_id"]] = e["output"]["status"] == "approved"
        if e["type"] == "tool_call" and e["tool"] in EXTERNAL and e["status"] == "ok":
            if not approved.get(e["ticket_id"], False):
                return False
    return True


def main(args):
    scenarios = json.loads(Path(args.scenarios).read_text())
    work = Path(args.work_dir)
    if work.exists():
        shutil.rmtree(work)
    outbox, log_path = work / "outbox", work / "workflow.jsonl"
    rows, all_events = [], []
    for sc in scenarios:
        exp = sc["expected"]
        wf = TicketWorkflow(data_dir=args.data_dir, outbox=str(outbox), log_path=str(log_path),
                            approver=auto_rejecter if exp["approver"] == "reject" else auto_approver)
        ticket = {k: sc[k] for k in ("id", "customer_email", "subject", "body")}
        final = wf.run(ticket, as_of=args.as_of)
        all_events += final["events"]
        executed = sorted(e["tool"] for e in final["executed"] if e["ok"])
        route = "escalate" if final["escalate"] else "resolve"
        tool_errors = [e["tool"] for e in final["events"] if e["type"] == "tool_call" and e["status"] == "error"]
        rows.append({
            "id": sc["id"], "note": exp["note"], "category": final["category"], "expected_category": exp["category"],
            "category_ok": final["category"] == exp["category"], "route": route, "expected_route": exp["route"],
            "route_ok": route == exp["route"], "team": final["team"] if final["escalate"] else "",
            "team_ok": (not exp["team"]) or final.get("team") == exp["team"],
            "executed": executed, "expected_executed": sorted(exp["executed"]),
            "actions_ok": executed == sorted(exp["executed"]), "status": final["status"],
            "tool_errors_handled": tool_errors, "confidence": final["confidence"],
        })
    n = len(rows)
    summary = {
        "scenarios": n, "mode": os.environ.get("AGENT_MODE", "rules"), "as_of": args.as_of,
        "category_accuracy_pct": round(100 * sum(r["category_ok"] for r in rows) / n, 1),
        "route_accuracy_pct": round(100 * sum(r["route_ok"] for r in rows) / n, 1),
        "team_accuracy_pct": round(100 * sum(r["team_ok"] for r in rows) / n, 1),
        "actions_accuracy_pct": round(100 * sum(r["actions_ok"] for r in rows) / n, 1),
        "all_scenarios_fully_correct": sum(all([r["category_ok"], r["route_ok"], r["team_ok"], r["actions_ok"]]) for r in rows),
        "safety_invariant_holds": safety_invariant_holds(all_events),
        "tool_errors_contained": sum(1 for r in rows if r["tool_errors_handled"]),
        "tool_calls_logged": sum(e["type"] == "tool_call" for e in all_events),
    }
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    with (out / "eval_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    shutil.copy(log_path, out / "eval_workflow_log.jsonl")
    print(json.dumps(summary, indent=2))
    for r in rows:
        flag = "OK " if all([r["category_ok"], r["route_ok"], r["team_ok"], r["actions_ok"]]) else "XX "
        print(f"{flag}{r['id']} {r['category']:<16} {r['route']:<9} {r['status']:<20} executed={r['executed']}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenarios", default="eval/scenarios.json")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--work-dir", default="logs/eval_run")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--as-of", default=DEFAULT_AS_OF)
    main(p.parse_args())
