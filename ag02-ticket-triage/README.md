# AG-02: Customer Support Ticket Triage (Agentic AI)

Bleep Education Internship, Week 4 (Agentic AI). Domain: Customer Service.
Fictional shop "ShopEase" with synthetic policies (`data/policies/`) and synthetic orders (`data/orders.json`).

## Problem statement
Classify support tickets, retrieve relevant policy guidance, and draft responses. Obtain human approval
before taking external actions.

## Agents (distinct responsibilities)
| Agent | Responsibility | Tools |
|---|---|---|
| ClassificationAgent | category, urgency, confidence, order id (rules, or LLM with rule fallback) | - |
| KnowledgeAgent | policy passages + order data + refund eligibility | `search_policy`, `lookup_order`, `check_refund_eligibility` |
| EscalationAgent | decide resolve vs escalate, choose the team (deterministic rules) | - |
| ResolutionAgent | draft the reply, propose actions (templates, or LLM wording) | - |

Executor actions: `send_reply`, `issue_refund` (external, need approval), `create_escalation` (internal handoff).
All are simulated: they append to `outbox/*.jsonl`; no real email or payment is touched.

## Workflow (LangGraph)
```
classify -> gather -> decide --escalate--> draft_escalation --\
                         \--resolve-----> draft_resolution ----> approval (human) -> execute -> END
```
* **State and logs:** `TicketState` holds every decision; every tool call is logged (tool, input, output,
  status, error, milliseconds) to `logs/workflow.jsonl`.
* **Error handling:** tool failures (unknown order, invalid refund) are contained and logged; the ticket is
  escalated to a human instead of crashing. LLM failures fall back to the rule-based path.
* **Safety:** the LLM never decides money: refund eligibility comes from `check_refund_eligibility`
  (30-day window, 7 days for damage, $100 limit). `send_reply` and `issue_refund` run only after an
  `approved` decision, and `execute` re-checks this itself (a "blocked" event is logged otherwise).

## Setup and run
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.cli list                                # sample tickets
python -m src.cli demo --scenario S01                 # YOU approve or reject the draft (type y / n)
python -m src.cli ticket --email a@b.com --subject "Refund" --body "Please refund ORD-1001"
python -m src.evaluate                                # 12 scenarios with a simulated reviewer
pytest -q tests
```
Optional LLM mode: copy `.env.example` to `.env`, set `AGENT_MODE=llm`, a provider and key, and export the
variables. The default `rules` mode needs no internet or key. The reference date is fixed to 2026-11-20
(`--as-of`) so results are reproducible.

## Evaluation (12 scenarios, `eval/scenarios.json`)
Covers: eligible refund, refund outside window, refund above limit, order status, damaged item, account access,
duplicate charge, legal/chargeback threat, product/warranty question, unknown order (tool failure), unclear request,
and a reviewer rejecting the draft. `python -m src.evaluate` checks category, route, team, executed actions
and the safety invariant, then writes `results/eval_results.json|csv` and the full log trace.

### Results
> Paste the summary from **your own** run. Read this caveat in your report:
> the rule-based classifier and the 12 scenarios were written together, so 100% accuracy in `rules` mode
> mainly proves the workflow logic works. It is **not** evidence that classification generalises.
> For a meaningful number, add 15-20 new tickets you did not design the rules around (or run `AGENT_MODE=llm`)
> and report those separately.

| Metric | Value |
|---|---|
| Category accuracy | |
| Route accuracy (resolve/escalate) | |
| Executed actions correct | |
| Safety invariant (no external action without approval) | |
| Tool errors contained | |

## Limitations
* Synthetic data and fixed policies; simulated email/refund tools.
* Keyword classifier is brittle (typos, mixed intents, other languages).
* One order per ticket; no conversation history; no authentication of the customer.
* Policy retrieval is TF-IDF over a handful of short documents.

## Future improvements
Real helpdesk/payment APIs behind the same approval gate, multi-turn tickets, LLM-judge evaluation of reply quality,
customer identity verification, a web UI for reviewers, SLA tracking.

## References
LangGraph documentation (LangChain); Anthropic, "Building effective agents" (2024); scikit-learn.
