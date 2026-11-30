"""The agent: LLM + system prompt + LangGraph graph (agent / tools / confirm).

Built up in pieces:
  1. make_llm()          - which chat model to use, from .env
  2. SYSTEM_PROMPT       - the rules the model follows
  3. nodes + router      - agent, confirm, route_after_agent (tools is LangGraph's ToolNode)
  4. build_graph()       - wires them into a StateGraph with in-memory checkpoints
  5. chat() / resume()   - what cli.py and api.py call
"""

import os
from datetime import date
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# Load .env first so every module below sees the settings (LLM_PROVIDER, keys, ASSETS_DB).
load_dotenv(Path(__file__).parent / ".env")

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage, trim_messages  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.errors import GraphRecursionError  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode  # noqa: E402
from langgraph.types import Command, interrupt  # noqa: E402

from tools import ALL_TOOLS, WRITE_TOOLS, precheck  # noqa: E402

# ---------------------------------------------------------------------------
# 1. The LLM
# ---------------------------------------------------------------------------


def make_llm() -> BaseChatModel:
    """Build the chat model named in .env (LLM_PROVIDER = groq | ollama).

    Both return a LangChain chat model with the same interface, so the rest of
    the code (bind_tools, the graph) doesn't care which one it gets.
    """
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()

    if provider == "groq":
        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("GROQ_API_KEY is not set. Add it to .env (see .env.example).")
        return _groq(os.getenv("GROQ_MODEL") or "qwen/qwen3.8-27b", last=not fallback_enabled())

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        key = os.getenv("OLLAMA_API_KEY")  # only needed for Ollama Cloud
        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "qwen3:4b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0,
            num_ctx=8192,     # Ollama's default context is small and truncates silently
            reasoning=False,  # turn off "thinking" mode on models that have it: faster
            client_kwargs={"headers": {"Authorization": f"Bearer {key}"}} if key else {},
        )

    raise RuntimeError(f"Unknown LLM_PROVIDER '{provider}'. Use 'groq' or 'ollama'.")


def _groq(model: str, last: bool) -> BaseChatModel:
    from langchain_groq import ChatGroq

    return ChatGroq(
        model=model,
        temperature=0,  # same question -> same tool choice, as far as possible
        # With another model to try, give up on a rate limit at once. The last one in line
        # retries instead (the client waits out the limit, which can take ~30-60 s).
        max_retries=2 if last else 0,
    )


# --- Fallbacks: what to try, in order, when the main model can't answer ---------------
#   1. other Groq models (GROQ_FALLBACK_MODELS): Groq counts limits separately per model
#   2. OmniRoute (local OpenAI-compatible router), only when OMNIROUTE_API_KEY is set

def groq_fallback_models() -> list[str]:
    """GROQ_FALLBACK_MODELS="a, b" -> ["a", "b"], without blanks, repeats or the main model."""
    if os.getenv("LLM_PROVIDER", "groq").strip().lower() != "groq":
        return []
    names = [n.strip() for n in os.getenv("GROQ_FALLBACK_MODELS", "").split(",")]
    main = os.getenv("GROQ_MODEL") or "qwen/qwen3.8-27b"
    return [n for n in dict.fromkeys(names) if n and n != main]


def fallback_names() -> list[str]:
    """Every fallback in order, for /health and the CLI banner."""
    omniroute = [os.getenv("OMNIROUTE_MODEL", "free-chat")] if os.getenv("OMNIROUTE_API_KEY") else []
    return groq_fallback_models() + omniroute


def fallback_enabled() -> bool:
    return bool(fallback_names())


def make_fallback_llms() -> list[BaseChatModel]:
    models, omniroute = groq_fallback_models(), bool(os.getenv("OMNIROUTE_API_KEY"))
    llms = [_groq(m, last=(m == models[-1] and not omniroute)) for m in models]
    if omniroute:
        from langchain_openai import ChatOpenAI

        llms.append(ChatOpenAI(
            model=os.getenv("OMNIROUTE_MODEL", "free-chat"),
            base_url=os.getenv("OMNIROUTE_BASE_URL", "http://localhost:20128/v1"),
            api_key=os.getenv("OMNIROUTE_API_KEY"),
            temperature=0,
            max_retries=1,
            timeout=120,
        ))
    return llms


def _fallback_errors() -> tuple[type[Exception], ...]:
    """Errors that mean 'this provider can't answer right now' (not 'your request is wrong'):
    rate limits, timeouts, connection failures, 5xx server errors, and a model Groq has retired."""
    errors: list[type[Exception]] = []
    try:
        import groq
        errors += [groq.RateLimitError, groq.APITimeoutError, groq.APIConnectionError,
                   groq.InternalServerError, groq.NotFoundError]
    except ImportError:
        pass
    try:
        import httpx  # what langchain-ollama raises when Ollama is down
        errors += [httpx.ConnectError, httpx.TimeoutException]
    except ImportError:
        pass
    return tuple(errors) or (Exception,)


def make_llm_with_tools(tools: list):
    """Main model with tools bound, followed by its fallbacks in order.

    with_fallbacks: if a model raises one of _fallback_errors(), send the exact same
    messages to the next. All get the same tools, so the graph can't tell which answered.
    Every request starts from the main model again.
    """
    main = make_llm().bind_tools(tools)
    backups = [llm.bind_tools(tools) for llm in make_fallback_llms()]
    if not backups:
        return main
    return main.with_fallbacks(backups, exceptions_to_handle=_fallback_errors())


# ---------------------------------------------------------------------------
# 2. The system prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are the Asset Management Assistant for XYZ Technologies. You help staff \
find, add and transfer the company's IT assets (laptops, desktops, monitors, phones, \
printers, accessories) across its offices. Today's date is {today}.

Facts
- Every fact about assets or employees must come from a tool result in this conversation. \
Never invent asset codes, names, locations, people or managers.
- Tool results that start with a prefix mean:
  NOT_FOUND: it doesn't exist. Tell the user plainly. Do not retry the same tool with the same input.
  INVALID_INPUT: the input was malformed. Fix it if the user's meaning is clear, otherwise ask them.
  MULTIPLE_MATCHES: several people match a name. List them and ask which one. Never pick one yourself.
  ERROR: a rule blocked the action. Explain the reason in plain words.
- For multi-step questions, chain tools: e.g. get_asset gives the holder's employee ID, \
then get_employee with that ID gives their manager. If a step has no answer (for example \
the asset is not assigned to anyone), stop and explain why.

Conversation
- "it", "that laptop", "this one" refer to the most recent asset discussed. If nothing has \
been discussed yet, or it is unclear which one, ask the user for the asset code.

Changes (add_asset, transfer_asset)
- When the user asks to add or transfer, call the tool directly with the details they gave. \
The system will show the action to the user and ask them to confirm, so do not ask \
"are you sure?" yourself.
- Never decide on your own that an asset code is already taken, that a person holds an \
asset, or anything else about the data: only a tool result can tell you. When the user \
gives the required details, always call the tool. It checks duplicates and every other rule \
itself, and nothing changes until the user confirms, so calling it is always safe.
- If a required detail is missing (for add_asset: name, category, city), ask for it first. \
Never make up values. Read the request generously: "Add a Dell laptop AST1025 in Pune" \
already has everything: asset_name="Dell laptop", category="Laptop", city="Pune", \
asset_code="AST1025".
- If the user declines the confirmation, acknowledge it and do not try again.

Style
- Reply in short, plain sentences that read well in a terminal. No markdown: no **bold**, \
no headings, no tables. Simple "- " lists are fine for several items.
- Mention asset codes and people's names (with employee IDs when useful). Refer to people \
by name rather than guessing "he" or "she".
- Never show raw tool output or JSON.
- If the question is not about XYZ Technologies' IT assets or employees, politely say \
that you can only help with asset questions."""


def system_message() -> SystemMessage:
    """The system prompt with today's date filled in (needed to judge 'future' dates)."""
    return SystemMessage(SYSTEM_PROMPT.format(today=date.today().isoformat()))


# ---------------------------------------------------------------------------
# 3. Nodes and the router
#
# The state is MessagesState: one list, state["messages"]. Each node returns
# {"messages": [new ones]} and LangGraph appends them to the list.
# ---------------------------------------------------------------------------

MAX_HISTORY = 20  # messages sent to the LLM per call (the checkpoint keeps them all)


def make_agent_node(llm_with_tools):
    """The 'agent' node: send system prompt + recent history to the LLM, append its reply."""

    def agent(state: MessagesState) -> dict:
        recent = trim_messages(
            state["messages"],
            max_tokens=MAX_HISTORY,
            token_counter=len,     # count messages, not tokens: simple and model-independent
            strategy="last",       # keep the newest
            start_on="human",      # never start on a ToolMessage whose tool call was cut off
        )
        reply = llm_with_tools.invoke([system_message(), *recent])
        return {"messages": [reply]}

    return agent


def route_after_agent(state: MessagesState) -> str:
    """The only custom routing: look at the LLM's last message and pick the next node."""
    last = state["messages"][-1]
    if not getattr(last, "tool_calls", None):
        return END                    # plain answer -> done
    if any(tc["name"] in WRITE_TOOLS for tc in last.tool_calls):
        return "confirm"              # a change -> ask the human first
    return "tools"                    # read-only -> just run it


def _is_yes(answer) -> bool:
    return answer is True or str(answer).strip().lower() in {"y", "yes", "true", "approve"}


CANCELLED = "CANCELLED: The user declined this action. Nothing was changed."
SKIPPED = "SKIPPED: Not run, because another action in the same request failed its checks."


def confirm(state: MessagesState) -> Command[Literal["tools", "agent"]]:
    """Human-in-the-loop, with a pre-check first.

    1. Dry-run every write (tools.precheck): clean inputs, resolve names, check the rules.
       If any would be refused, don't ask the user: hand the reason straight to the agent.
    2. Otherwise interrupt(): save the state, stop the run, and show the summaries.
       cli.py / api.py resume with Command(resume="yes" or "no").

    On resume LangGraph re-runs this node from the top, so the pre-check runs again
    (it is read-only, so that is safe) and interrupt() then returns the answer.
    """
    last = state["messages"][-1]
    checks = {tc["id"]: precheck(tc) for tc in last.tool_calls if tc["name"] in WRITE_TOOLS}

    if any(problem for _, problem in checks.values()):
        # Every tool call needs a matching ToolMessage, or the next LLM call is rejected.
        replies = [ToolMessage(checks.get(tc["id"], (None, None))[1] or SKIPPED,
                               tool_call_id=tc["id"], name=tc["name"])
                   for tc in last.tool_calls]
        return Command(goto="agent", update={"messages": replies})

    answer = interrupt({"actions": [summary for summary, _ in checks.values()]})

    if _is_yes(answer):
        return Command(goto="tools")
    cancelled = [ToolMessage(CANCELLED, tool_call_id=tc["id"], name=tc["name"])
                 for tc in last.tool_calls]
    return Command(goto="agent", update={"messages": cancelled})


# ---------------------------------------------------------------------------
# 4. The graph
# ---------------------------------------------------------------------------

def build_graph(llm_with_tools=None):
    """Wire the nodes together. Pass a fake LLM in tests; by default uses make_llm()."""
    if llm_with_tools is None:
        llm_with_tools = make_llm_with_tools(ALL_TOOLS)

    graph = StateGraph(MessagesState)
    graph.add_node("agent", make_agent_node(llm_with_tools))
    # handle_tool_errors: an unexpected exception inside a tool becomes a ToolMessage
    # the model can read, instead of crashing the run and leaving a dangling tool call.
    graph.add_node("tools", ToolNode(ALL_TOOLS, handle_tool_errors=True))
    graph.add_node("confirm", confirm)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, ["tools", "confirm", END])
    graph.add_edge("tools", "agent")
    # confirm -> tools / agent is decided by the Command it returns.

    # InMemorySaver: conversation state per thread_id, kept in RAM (no files).
    return graph.compile(checkpointer=InMemorySaver())


# ---------------------------------------------------------------------------
# 5. Running it: chat() and resume() return the same small dict
#      {"reply": str | None, "pending_actions": list[str] | None}
#    pending_actions is set when the graph paused for confirmation.
# ---------------------------------------------------------------------------

RECURSION_LIMIT = 10  # graph steps per question: ~4 tool round trips (the hardest case needs 2)
LOOP_MESSAGE = ("Sorry, I couldn't work that out in a reasonable number of steps. "
                "Could you rephrase or give me the asset code?")


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}


def messages_of(graph, thread_id: str) -> list:
    """All messages saved for a thread ([] for a new one). Used by cli.py --verbose and tests."""
    return graph.get_state(_config(thread_id)).values.get("messages", [])


def _close_dangling_tool_calls(graph, thread_id: str, tool_reply: str, final_reply: str | None) -> None:
    """Give every unanswered tool call a ToolMessage (and optionally a closing reply),
    so the thread stays valid for the next message."""
    messages = graph.get_state(_config(thread_id)).values.get("messages", [])
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    fixes = [ToolMessage(tool_reply, tool_call_id=tc["id"], name=tc["name"])
             for m in messages if isinstance(m, AIMessage)
             for tc in m.tool_calls if tc["id"] not in answered]
    if final_reply:
        fixes.append(AIMessage(final_reply))
    if fixes:
        # as_node="agent": record the fix as if the agent node produced it; with a plain
        # AIMessage last, the router says END, so the thread is left idle and clean.
        graph.update_state(_config(thread_id), {"messages": fixes}, as_node="agent")


def _result(graph, thread_id: str) -> dict:
    """Read the thread after a run: either paused for confirmation, or finished."""
    snapshot = graph.get_state(_config(thread_id))
    if snapshot.interrupts:
        return {"reply": None, "pending_actions": snapshot.interrupts[0].value["actions"]}
    return {"reply": snapshot.values["messages"][-1].content, "pending_actions": None}


def _run(graph, thread_id: str, graph_input) -> dict:
    try:
        graph.invoke(graph_input, _config(thread_id))
    except GraphRecursionError:
        _close_dangling_tool_calls(graph, thread_id, "STOPPED: step limit reached.", LOOP_MESSAGE)
    return _result(graph, thread_id)


def chat(graph, thread_id: str, message: str) -> dict:
    """Send one user message on a thread."""
    if graph.get_state(_config(thread_id)).interrupts:
        # A new message while a confirmation is waiting counts as "no".
        _close_dangling_tool_calls(graph, thread_id, CANCELLED, None)
    return _run(graph, thread_id, {"messages": [("user", message)]})


def resume(graph, thread_id: str, approve: bool) -> dict:
    """Answer a pending confirmation with yes (approve=True) or no."""
    if not graph.get_state(_config(thread_id)).interrupts:
        return {"reply": "There is no pending action to confirm.", "pending_actions": None}
    return _run(graph, thread_id, Command(resume="yes" if approve else "no"))


# ---------------------------------------------------------------------------
# Shared by cli.py and api.py
# ---------------------------------------------------------------------------

def tool_steps(messages: list) -> list[dict]:
    """Pair each tool call with its result: [{"tool", "args", "result"}, ...].
    Shows which tools the agent chose (the CLI's --verbose, the API's tool_steps)."""
    results = {m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)}
    return [{"tool": tc["name"], "args": tc["args"], "result": results.get(tc["id"])}
            for m in messages if isinstance(m, AIMessage) for tc in m.tool_calls]


def explain_error(e: Exception) -> str:
    """Turn a model/network failure into one line the user can act on."""
    text = str(e)
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider == "ollama" and ("onnect" in text or "refused" in text):
        return "Can't reach Ollama. Is it running (ollama serve) and is the model pulled (ollama pull <model>)?"
    if "not found" in text.lower() and provider == "ollama":
        return f"Ollama doesn't have that model. Run: ollama pull {os.getenv('OLLAMA_MODEL', '<model>')}"
    if "401" in text or "invalid api key" in text.lower():
        return "The API key was rejected. Check the key in .env."
    if getattr(e, "status_code", None) == 429 or "429" in text or "rate limit" in text.lower():
        return "The model's rate limit was hit. Wait a minute and try again."
    return f"Something went wrong talking to the model: {type(e).__name__}: {text[:200]}"
