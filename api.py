"""HTTP API for the Asset Management Assistant.

Run:   uvicorn api:app --reload
Docs:  http://localhost:8000/docs   (interactive, generated from this file)

Flow for a change (add / transfer):
  1. POST /chat          -> {"pending_actions": ["Transfer AST1002 ..."], "reply": null}
  2. POST /chat/resume   -> {"approve": true}  -> the change runs, reply comes back
"""

import hmac
import os
import threading
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

import agent  # also loads .env
import db
import tools


_bearer = HTTPBearer(auto_error=False)


def require_token(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> None:
    """Every endpoint except /health needs "Authorization: Bearer <API_TOKEN>".
    With API_TOKEN unset (local use) the API is open."""
    expected = os.getenv("API_TOKEN", "")
    if not expected:
        return
    given = creds.credentials if creds else ""
    if not hmac.compare_digest(given.encode(), expected.encode()):  # constant-time
        raise HTTPException(status_code=401, detail="Missing or wrong API token.",
                            headers={"WWW-Authenticate": "Bearer"})


def is_deployed() -> bool:
    return os.getenv("DEPLOYED", "").strip().lower() in {"1", "true", "yes"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the database and the graph once, when the server starts.
    Tests put a fake-LLM graph on app.state.graph first, so it is only built if missing."""
    if is_deployed() and not os.getenv("API_TOKEN"):
        raise RuntimeError("DEPLOYED is set but API_TOKEN is not. Refusing to start an open API.")
    db.table_counts()  # builds the in-memory DB now, so the first request isn't slower
    if getattr(app.state, "graph", None) is None:
        app.state.graph = agent.build_graph()
    yield


app = FastAPI(
    title="XYZ Technologies - Asset Management Assistant",
    description="Chat with an AI agent that looks up, recommends, adds and transfers IT assets. "
                "Changes are never made until the client confirms them via /chat/resume.",
    version="1.0.0",
    lifespan=lifespan,
)

# Requests on the SAME conversation must run one at a time (two at once would
# interleave messages in its history). Different conversations still run in parallel.
_thread_locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)


# ---------------------------------------------------------------------------
# Request / response shapes (these also generate the /docs page)
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, examples=["Who is using AST1002, and who is their manager?"])
    thread_id: str | None = Field(None, description="Conversation ID. Leave empty to start a new one; "
                                                    "send the returned ID back to keep the context.")


class ResumeRequest(BaseModel):
    thread_id: str
    approve: bool = Field(..., description="true = make the change, false = cancel it")


class ToolStep(BaseModel):
    tool: str
    args: dict
    result: str | None = Field(None, description="null while the call waits for confirmation")


class ChatResponse(BaseModel):
    thread_id: str
    reply: str | None = Field(None, description="The assistant's answer; null while a confirmation is pending")
    pending_actions: list[str] | None = Field(None, description="Changes waiting for /chat/resume")
    tool_steps: list[ToolStep] = Field(default_factory=list, description="Tools the agent called for this message")


class ThreadMessage(BaseModel):
    role: str
    content: str


class ThreadStateResponse(BaseModel):
    thread_id: str
    messages: list[ThreadMessage]
    pending_actions: list[str] | None = None
    tool_steps: list[ToolStep] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

def _respond(thread_id: str, step, before: int) -> ChatResponse:
    """Run chat() or resume() and package the result, turning model failures into HTTP 502."""
    graph = app.state.graph
    try:
        out = step()
    except Exception as e:  # network, rate limit, bad key ...
        raise HTTPException(status_code=502, detail=agent.explain_error(e)) from e
    new_messages = agent.messages_of(graph, thread_id)[before:]
    return ChatResponse(thread_id=thread_id, tool_steps=agent.tool_steps(new_messages), **out)


@app.post("/chat", dependencies=[Depends(require_token)], response_model=ChatResponse, summary="Send a message")
def chat(req: ChatRequest) -> ChatResponse:
    """Ask a question or request a change. If the agent wants to add or transfer an
    asset, the response has `pending_actions` and nothing is changed yet."""
    thread_id = req.thread_id or uuid.uuid4().hex
    graph = app.state.graph
    with _thread_locks[thread_id]:
        before = len(agent.messages_of(graph, thread_id))
        return _respond(thread_id, lambda: agent.chat(graph, thread_id, req.message), before)


@app.post("/chat/resume", dependencies=[Depends(require_token)], response_model=ChatResponse, summary="Confirm or cancel a pending change",
          responses={409: {"description": "No change is waiting for confirmation on this thread"}})
def chat_resume(req: ResumeRequest) -> ChatResponse:
    """Answer the confirmation from /chat: `approve: true` runs the change, `false` cancels it."""
    graph = app.state.graph
    with _thread_locks[req.thread_id]:
        if not graph.get_state(agent._config(req.thread_id)).interrupts:
            raise HTTPException(status_code=409, detail="No pending action to confirm on this thread.")
        before = len(agent.messages_of(graph, req.thread_id))
        return _respond(req.thread_id, lambda: agent.resume(graph, req.thread_id, req.approve), before)


@app.get("/chat/{thread_id}", dependencies=[Depends(require_token)], response_model=ThreadStateResponse, summary="Read saved conversation state",
         responses={404: {"description": "No conversation found for this thread_id"}})
def get_chat(thread_id: str) -> ThreadStateResponse:
    """Return all user/assistant messages, tool calls with results, and pending confirmations for a thread."""
    graph = app.state.graph
    snapshot = graph.get_state(agent._config(thread_id))
    raw_messages = snapshot.values.get("messages", [])
    if not raw_messages:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    chat_messages = []
    for m in raw_messages:
        if isinstance(m, HumanMessage):
            chat_messages.append(ThreadMessage(role="user", content=str(m.content)))
        elif isinstance(m, AIMessage) and m.content:
            chat_messages.append(ThreadMessage(role="assistant", content=str(m.content)))
    pending = snapshot.interrupts[0].value["actions"] if snapshot.interrupts else None
    return ThreadStateResponse(
        thread_id=thread_id,
        messages=chat_messages,
        pending_actions=pending,
        tool_steps=agent.tool_steps(raw_messages),
    )


@app.get("/assets", dependencies=[Depends(require_token)], summary="List IT assets")
def list_assets(category: str | None = None, city: str | None = None,
                status: str | None = None, limit: int = 100) -> dict:
    """Return assets matching optional filters plus known cities."""
    cat = tools.normalize_category(category) if category else None
    st = tools.normalize_status(status) if status else None
    cty = tools.normalize_city(city) if city else None
    return {
        "assets": db.search_assets(category=cat, city=cty, status=st, limit=limit),
        "cities": db.list_cities(),
    }


@app.get("/tables", dependencies=[Depends(require_token)], summary="Every row of every table")
def tables() -> dict:
    """Assets, employees and transfer history in one consistent snapshot.
    The UI polls this to show changes as they happen."""
    return db.all_tables()


@app.get("/health", summary="Is the service up?")
def health() -> dict:
    """Which model is configured and how much data is loaded."""
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    model = os.getenv("GROQ_MODEL" if provider == "groq" else "OLLAMA_MODEL")
    fallback = os.getenv("OMNIROUTE_MODEL", "free-chat") if agent.fallback_enabled() else None
    return {"status": "ok", "provider": provider, "model": model, "fallback": fallback,
            "data": db.table_counts()}
