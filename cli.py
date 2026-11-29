"""Chat with the Asset Management Assistant in the terminal.

Usage:
    python cli.py              # chat
    python cli.py --verbose    # also print every tool call and its result

Type 'new' to start a fresh conversation, 'exit' (or Ctrl+C) to quit.
"""

import argparse
import os
import sys
import uuid

# Windows consoles default to cp1252, which can't print characters some models
# use (e.g. U+202F narrow no-break space) and would crash with UnicodeEncodeError.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import agent  # noqa: E402  (also loads .env)
import db  # noqa: E402
from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402

EXIT_WORDS = {"exit", "quit", "bye"}


def model_label() -> str:
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    model = os.getenv("GROQ_MODEL" if provider == "groq" else "OLLAMA_MODEL", "default")
    backup = f" (fallback: omniroute / {os.getenv('OMNIROUTE_MODEL', 'free-chat')})" if agent.fallback_enabled() else ""
    return f"{provider} / {model}{backup}"


def print_trace(graph, thread_id: str, start: int) -> int:
    """--verbose: print tool calls and tool results added since message number `start`.
    Returns the new message count, so the next call prints only newer ones."""
    messages = agent.messages_of(graph, thread_id)
    for m in messages[start:]:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                args = ", ".join(f"{k}={v!r}" for k, v in tc["args"].items())
                print(f"  [tool call]   {tc['name']}({args})")
        elif isinstance(m, ToolMessage):
            print("  [tool result] " + m.content.replace("\n", "\n                "))
    return len(messages)


def ask_yes_no(actions: list[str]) -> bool:
    print("\nThis will change the database:")
    for a in actions:
        print(f"  - {a}")
    while True:
        answer = input("Proceed? [y/n]: ").strip().lower()
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("Please type y or n.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Asset Management Assistant (terminal chat)")
    parser.add_argument("--verbose", "-v", action="store_true", help="print each tool call and its result")
    args = parser.parse_args()

    # Fail early with a clear message if the setup is wrong.
    try:
        counts = db.table_counts()
        graph = agent.build_graph()
    except Exception as e:  # missing key, bad provider, unreadable CSV ...
        print(f"Setup problem: {e}")
        return 1

    print("XYZ Technologies - Asset Management Assistant")
    print(f"Model: {model_label()} | Data: {counts['assets']} assets, {counts['employees']} employees")
    print("Ask about assets, e.g. 'Where is AST1002?'. Type 'new' for a fresh chat, 'exit' to quit.\n")

    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text.lower() in EXIT_WORDS:
            return 0
        if text.lower() == "new":
            thread_id = f"cli-{uuid.uuid4().hex[:8]}"
            print("Started a new conversation.\n")
            continue

        seen = len(agent.messages_of(graph, thread_id))
        try:
            print("...", end="\r", flush=True)  # something on screen while the model works
            out = agent.chat(graph, thread_id, text)
            if args.verbose:
                seen = print_trace(graph, thread_id, seen)

            # A write tool paused the graph: ask, then resume (repeat if the model asks again).
            while out["pending_actions"]:
                approved = ask_yes_no(out["pending_actions"])
                out = agent.resume(graph, thread_id, approve=approved)
                if args.verbose:
                    seen = print_trace(graph, thread_id, seen)
        except KeyboardInterrupt:
            print("\n(cancelled)\n")
            continue
        except Exception as e:  # network, rate limit, model errors: keep the chat alive
            print(agent.explain_error(e) + "\n")
            continue

        print(f"Assistant: {out['reply']}\n")


if __name__ == "__main__":
    sys.exit(main())
