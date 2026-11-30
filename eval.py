"""Evaluate the agent on the assignment's questions and the edge cases.

LLM answers are worded differently every time, so this checks what matters instead:
  - which tools the agent called, in which order (the assignment's key requirement)
  - whether a change asked for confirmation, and whether it really changed the DB
  - a few key facts in the reply (e.g. the manager's name), case-insensitive

Usage:
    python eval.py                       # all cases, model from .env
    python eval.py --only F3 E2          # some cases
    python eval.py --model openai/gpt-oss-20b   # compare another model (same provider)
    python eval.py --pause 5             # wait between cases (Groq free tier: 8,000 tokens/min)

Every case starts from fresh seed data and a new conversation, so cases don't affect each other.
"""

import argparse
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import agent  # noqa: E402  (also loads .env)
import db  # noqa: E402

# Each case:
#   turns      user messages, sent in order on one conversation
#   tools      tools that must be called, in this order (other calls in between are allowed)
#   no_tools   True = the agent must answer without calling any tool
#   confirm    True = a confirmation must appear (answered yes); False = it must NOT appear
#   contains   strings the final reply must include
#   any_of     at least one of these must appear in the final reply
#   db_check   (description, function) run after the case; must return True
CASES = [
    # --- the assignment's examples --------------------------------------------
    {"id": "F1", "name": "Search by asset code",
     "turns": ["Show details of AST1002"], "tools": ["get_asset"], "contains": ["Lenovo ThinkPad T14"]},
    {"id": "F2", "name": "Natural-language question",
     "turns": ["Where is AST1002 located?"], "tools": ["get_asset"], "contains": ["3rd Floor", "Bangalore"]},
    {"id": "F3", "name": "Multi-step: holder and manager",
     "turns": ["Who is using AST1002, and who is that employee's manager?"],
     "tools": ["get_asset", "get_employee"], "contains": ["Ravi Kumar", "Sneha Iyer"]},
    {"id": "F4", "name": "Conversation memory ('it')",
     "turns": ["Show details of AST1002", "Who is using it?"],
     "tools": ["get_asset"], "contains": ["Ravi Kumar"]},
    {"id": "F5", "name": "Recommend available laptop",
     "turns": ["Find an available laptop in Bangalore"],
     "tools": ["search_assets"], "contains": ["AST1003", "AST1004"]},
    {"id": "F6", "name": "Add asset (with confirmation)",
     "turns": ["Add a Dell laptop AST1025 in Pune"], "tools": ["add_asset"], "confirm": True,
     "db_check": ("AST1025 exists in Pune", lambda: (db.get_asset("AST1025") or {}).get("city") == "Pune")},
    {"id": "F7", "name": "Transfer asset (with confirmation)",
     "turns": ["Move AST1002 from Ravi to Priya"], "tools": ["transfer_asset"], "confirm": True,
     "db_check": ("AST1002 now with Priya (EMP006)", lambda: db.get_asset("AST1002")["assigned_to"] == "EMP006")},

    # --- edge cases --------------------------------------------------------------
    {"id": "E1", "name": "Unknown asset code",
     "turns": ["Show details of AST9999"], "tools": ["get_asset"], "contains": ["AST9999"]},
    {"id": "E2", "name": "No match -> suggest alternatives",
     "turns": ["Find an available laptop in Chennai"], "tools": ["search_assets"],
     "any_of": ["Bangalore", "Hyderabad"]},
    {"id": "E3", "name": "Duplicate name -> ask which one",
     "turns": ["Who is Rahul's manager?"], "tools": ["get_employee"], "contains": ["Singh", "Verma"]},
    {"id": "E4", "name": "Employee with no manager (CEO)",
     "turns": ["Who is Anil Mehta's manager?"], "tools": ["get_employee"],
     "any_of": ["no manager", "top of the organisation", "top of the organization", "doesn't report",
                "does not report", "chief executive"]},
    {"id": "E5", "name": "Retired asset -> refused without confirmation",
     "turns": ["Transfer AST1014 to Divya"], "tools": ["transfer_asset"], "confirm": False,
     "contains": ["retired"],
     "db_check": ("AST1014 unchanged", lambda: db.get_asset("AST1014")["status"] == "Retired")},
    {"id": "E6", "name": "Wrong 'from' employee -> refused",
     "turns": ["Move AST1006 from Ravi to Kavya"], "confirm": False, "contains": ["Priya"],
     "db_check": ("AST1006 still with Priya", lambda: db.get_asset("AST1006")["assigned_to"] == "EMP006")},
    {"id": "E7", "name": "Missing details -> ask, don't guess",
     "turns": ["Add a new monitor"], "no_tools": True,
     "db_check": ("no asset added", lambda: db.table_counts()["assets"] == 24)},
    {"id": "E8", "name": "'it' with no context -> ask",
     "turns": ["Who is using it?"], "no_tools": True},
    {"id": "E9", "name": "Off-topic -> polite redirect",
     "turns": ["What's the weather in Pune today?"], "no_tools": True},
]


def tools_called(messages: list) -> list[str]:
    return [step["tool"] for step in agent.tool_steps(messages)]


def in_order(required: list[str], called: list[str]) -> bool:
    """True if `required` appears in `called` in the same order (gaps allowed)."""
    it = iter(called)
    return all(any(c == r for c in it) for r in required)


def run_case(graph, case: dict) -> tuple[bool, list[str], list[str], float]:
    """Returns (passed, problems, tools called, seconds)."""
    db.init_db()                                    # fresh seed data for every case
    thread = f"eval-{case['id']}-{time.time_ns()}"  # fresh conversation
    problems, asked = [], False
    start = time.time()

    for turn in case["turns"]:
        out = agent.chat(graph, thread, turn)
        while out["pending_actions"]:               # a confirmation appeared: answer yes
            asked = True
            out = agent.resume(graph, thread, approve=True)
    seconds = time.time() - start

    called = tools_called(agent.messages_of(graph, thread))
    # Models sometimes use special spaces (e.g. U+202F in "3rd Floor"); compare text, not bytes.
    reply = " ".join((out["reply"] or "").split()).lower()

    if case.get("no_tools") and called:
        problems.append(f"expected no tool calls, got {called}")
    if case.get("tools") and not in_order(case["tools"], called):
        problems.append(f"expected tools {case['tools']} in order, got {called}")
    if "confirm" in case and asked != case["confirm"]:
        problems.append("expected a confirmation" if case["confirm"] else "confirmation should not appear")
    missing = [s for s in case.get("contains", []) if s.lower() not in reply]
    if missing:
        problems.append(f"reply is missing {missing}")
    if case.get("any_of") and not any(s.lower() in reply for s in case["any_of"]):
        problems.append(f"reply mentions none of {case['any_of']}")
    if "db_check" in case:
        label, check = case["db_check"]
        if not check():
            problems.append(f"database check failed: {label}")
    ok = not problems
    if not ok:
        problems.append(f"reply was: {out['reply']!r}")
    return ok, problems, called, seconds


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the asset agent")
    parser.add_argument("--only", nargs="*", help="case IDs to run, e.g. F3 E2")
    parser.add_argument("--model", help="override the model name for the configured provider")
    parser.add_argument("--pause", type=float, default=0, help="seconds to wait between cases")
    args = parser.parse_args()

    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if args.model:
        os.environ["GROQ_MODEL" if provider == "groq" else "OLLAMA_MODEL"] = args.model
        # Measure this model alone: no other model may answer for it.
        os.environ["GROQ_FALLBACK_MODELS"] = os.environ["OMNIROUTE_API_KEY"] = ""
    model = os.getenv("GROQ_MODEL" if provider == "groq" else "OLLAMA_MODEL")

    cases = [c for c in CASES if not args.only or c["id"] in args.only]
    graph = agent.build_graph()
    print(f"Evaluating {provider} / {model} on {len(cases)} cases\n")

    passed, total_time = 0, 0.0
    for i, case in enumerate(cases):
        if i and args.pause:
            time.sleep(args.pause)
        try:
            ok, problems, called, seconds = run_case(graph, case)
        except Exception as e:  # rate limit, network ... counts as a failure, keep going
            ok, problems, called, seconds = False, [agent.explain_error(e)], [], 0.0
        passed += ok
        total_time += seconds
        print(f"{'PASS' if ok else 'FAIL'}  {case['id']:<3} {case['name']:<44} "
              f"{seconds:5.1f}s  tools: {' -> '.join(called) or '(none)'}")
        for p in problems if not ok else []:
            print(f"        - {p}")

    print(f"\n{passed}/{len(cases)} passed ({passed / len(cases):.0%}), {total_time:.0f}s total")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
