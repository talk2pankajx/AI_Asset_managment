"""Streamlit web UI for the Asset Management Assistant. It is a client of api.py.

Run (two terminals):
    uvicorn api:app --port 8000
    streamlit run ui.py --server.address localhost
(--server.address localhost: Streamlit otherwise listens on every network interface,
so anyone on your network could open the UI and change assets through it.)
Set API_URL if the API is not on http://localhost:8000.
"""

from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import uuid

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 180  # seconds; Groq's free tier may wait out its rate limit before answering
CHAT_HISTORY_DB = os.getenv("CHAT_HISTORY_DB", str(Path(__file__).parent / "chat_history.db"))

EXAMPLES = [
    "Show details of AST1002",
    "Who is using AST1002, and who is that employee's manager?",
    "Find an available laptop in Bangalore",
    "Move AST1002 from Ravi to Priya",
    "Add a Dell laptop AST1025 in Pune",
]

st.set_page_config(page_title="Asset Assistant", page_icon=":material/devices:")


# ---------------------------------------------------------------------------
# Local persistent chat history (survives completed tasks, new chats & F5)
# ---------------------------------------------------------------------------

_mem_conn: sqlite3.Connection | None = None


def _history_conn() -> sqlite3.Connection:
    global _mem_conn
    if CHAT_HISTORY_DB == ":memory:":
        if _mem_conn is None:
            _mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
            _init_history_table(_mem_conn)
        return _mem_conn
    conn = sqlite3.connect(CHAT_HISTORY_DB)
    _init_history_table(conn)
    return conn


def _init_history_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            thread_id TEXT,
            history_json TEXT NOT NULL,
            pending_json TEXT,
            updated_at TEXT NOT NULL
        )"""
    )
    conn.commit()


def _close_if_file(conn: sqlite3.Connection) -> None:
    if CHAT_HISTORY_DB != ":memory:":
        conn.close()


def _make_title(history: list[dict]) -> str:
    for item in history:
        if item.get("role") == "user" and item.get("content"):
            text = " ".join(str(item["content"]).split())
            return text[:42] + ("..." if len(text) > 42 else "")
    return "New chat"


def list_conversations(limit: int = 20) -> list[dict]:
    conn = _history_conn()
    try:
        rows = conn.execute(
            "SELECT id, title, thread_id, history_json, pending_json, updated_at "
            "FROM conversations ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    finally:
        _close_if_file(conn)
    return [
        {
            "id": r[0],
            "title": r[1],
            "thread_id": r[2],
            "history": json.loads(r[3]),
            "pending": json.loads(r[4]) if r[4] else None,
            "updated_at": r[5],
        }
        for r in rows
    ]


def load_conversation(conv_id: str) -> dict | None:
    conn = _history_conn()
    try:
        row = conn.execute(
            "SELECT id, title, thread_id, history_json, pending_json, updated_at "
            "FROM conversations WHERE id = ?",
            (conv_id,),
        ).fetchone()
    finally:
        _close_if_file(conn)
    if not row:
        return None
    return {
        "id": row[0],
        "title": row[1],
        "thread_id": row[2],
        "history": json.loads(row[3]),
        "pending": json.loads(row[4]) if row[4] else None,
        "updated_at": row[5],
    }


def save_current_conversation() -> None:
    if not st.session_state.history:
        return
    conv_id = st.session_state.conv_id
    title = _make_title(st.session_state.history)
    now = datetime.now().isoformat(timespec="seconds")
    conn = _history_conn()
    try:
        conn.execute(
            """INSERT INTO conversations (id, title, thread_id, history_json, pending_json, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                   title = excluded.title,
                   thread_id = excluded.thread_id,
                   history_json = excluded.history_json,
                   pending_json = excluded.pending_json,
                   updated_at = excluded.updated_at""",
            (
                conv_id,
                title,
                st.session_state.thread_id,
                json.dumps(st.session_state.history),
                json.dumps(st.session_state.pending) if st.session_state.pending else None,
                now,
            ),
        )
        conn.commit()
    finally:
        _close_if_file(conn)
    st.query_params["chat"] = conv_id


def delete_conversation(conv_id: str) -> None:
    conn = _history_conn()
    try:
        conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
        conn.commit()
    finally:
        _close_if_file(conn)
    if st.session_state.conv_id == conv_id:
        start_new_chat()


# ---------------------------------------------------------------------------
# Talking to the API
# ---------------------------------------------------------------------------

def post(path: str, payload: dict) -> tuple[dict | None, int | None]:
    """POST to the API; record the error in session state and return (None, status)."""
    try:
        r = requests.post(f"{API_URL}{path}", json=payload, timeout=TIMEOUT)
    except requests.ConnectionError:
        st.session_state.error = f"Can't reach the API at {API_URL}. Start it with: uvicorn api:app"
        return None, None
    except requests.Timeout:
        st.session_state.error = "The API took too long to answer. Try again."
        return None, None
    if r.status_code != 200:
        st.session_state.error = (
            r.json().get("detail", r.text)
            if r.headers.get("content-type", "").startswith("application/json")
            else r.text
        )
        return None, r.status_code
    st.session_state.error = None
    return r.json(), 200


def get(path: str, params: dict | None = None, timeout: int = 5) -> dict | None:
    try:
        r = requests.get(f"{API_URL}{path}", params=params, timeout=timeout)
        return r.json() if r.status_code == 200 else None
    except requests.RequestException:
        return None


def health() -> dict | None:
    return get("/health")


# ---------------------------------------------------------------------------
# Page state
# ---------------------------------------------------------------------------

def _apply_conversation(conv: dict) -> None:
    st.session_state.conv_id = conv["id"]
    st.session_state.thread_id = conv["thread_id"]
    st.session_state.history = conv["history"]
    st.session_state.pending = conv["pending"]
    st.session_state.pending_prompt = None
    st.session_state.error = None
    st.query_params["chat"] = conv["id"]


def start_new_chat() -> None:
    st.session_state.conv_id = uuid.uuid4().hex[:12]
    st.session_state.thread_id = None
    st.session_state.history = []
    st.session_state.pending = None
    st.session_state.pending_prompt = None
    st.session_state.error = None
    st.query_params.pop("chat", None)


def _sync_tool_results(thread_id: str) -> None:
    """Refresh completed tool outputs from GET /chat/{thread_id} after approval/cancel."""
    state = get(f"/chat/{thread_id}")
    if not state or not state.get("tool_steps"):
        return
    all_steps = state["tool_steps"]
    idx = len(all_steps) - 1
    for item in reversed(st.session_state.history):
        if item["role"] != "tools":
            continue
        for step in reversed(item["tools"]):
            if idx < 0:
                return
            if step["tool"] == all_steps[idx]["tool"] and step["result"] is None:
                step["result"] = all_steps[idx]["result"]
            idx -= 1


def _init_session() -> None:
    if "error" not in st.session_state:
        st.session_state.error = None
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "history" in st.session_state and "conv_id" in st.session_state:
        return

    requested = st.query_params.get("chat")
    if requested:
        saved = load_conversation(requested)
        if saved:
            _apply_conversation(saved)
            return

    existing = list_conversations(limit=1)
    if existing:
        _apply_conversation(existing[0])
    else:
        start_new_chat()


_init_session()


def handle(response: dict | None) -> None:
    """Store an API response in page state and persist it."""
    if response is None:
        save_current_conversation()
        return
    st.session_state.thread_id = response["thread_id"]
    st.session_state.pending = response["pending_actions"]
    if response["tool_steps"] and st.session_state.history and st.session_state.history[-1]["role"] == "tools":
        st.session_state.history[-1]["tools"] += response["tool_steps"]
    elif response["tool_steps"]:
        st.session_state.history.append({"role": "tools", "content": "", "tools": response["tool_steps"]})
    if response["reply"]:
        st.session_state.history.append({"role": "assistant", "content": response["reply"], "tools": []})
    save_current_conversation()


def send(message: str) -> None:
    """Append the user's message first and trigger an immediate rerun so it renders right away."""
    st.session_state.error = None
    st.session_state.history.append({"role": "user", "content": message, "tools": []})
    st.session_state.pending_prompt = message
    save_current_conversation()


def answer_pending(approve: bool) -> None:
    st.session_state.error = None
    with st.spinner("Working..." if approve else "Cancelling..."):
        resp, status = post("/chat/resume", {"thread_id": st.session_state.thread_id, "approve": approve})
        if status == 409:
            st.session_state.pending = None
            save_current_conversation()
            return
        if resp is not None:
            _sync_tool_results(resp["thread_id"])
        handle(resp)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Asset Assistant")
    info = health()
    if info:
        st.caption(f"Model: {info['provider']} / {info['model']}")
        d = info["data"]
        st.caption(f"Data: {d['assets']} assets, {d['employees']} employees, {d['transfer_history']} transfers")
    else:
        st.error(f"API not reachable at {API_URL}")

    show_tools = st.toggle("Show tool calls", value=True, help="See which tools the agent chose and what they returned")
    st.button("New conversation", on_click=start_new_chat, type="primary", use_container_width=True)

    saved_chats = list_conversations()
    if saved_chats:
        st.subheader("Saved chats")
        for conv in saved_chats:
            is_active = conv["id"] == st.session_state.conv_id
            col_open, col_del = st.columns([5, 1])
            label = f"▶ {conv['title']}" if is_active else conv["title"]
            if col_open.button(label, key=f"open_{conv['id']}", use_container_width=True,
                               disabled=bool(st.session_state.pending) and not is_active):
                _apply_conversation(conv)
                st.rerun()
            if col_del.button("✕", key=f"del_{conv['id']}", help="Delete chat",
                              disabled=bool(st.session_state.pending) and is_active):
                delete_conversation(conv["id"])
                st.rerun()

    st.subheader("Try asking")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True, disabled=bool(st.session_state.pending)):
            send(example)
            st.rerun()


# ---------------------------------------------------------------------------
# Conversation
# ---------------------------------------------------------------------------

st.title("XYZ Technologies - IT assets")

if not st.session_state.history:
    st.info("Ask a question below or pick an example in the sidebar.")

for item in st.session_state.history:
    if item["role"] == "tools":
        if show_tools:
            with st.expander(f"Tools used ({len(item['tools'])})", icon=":material/build:"):
                for step in item["tools"]:
                    args = ", ".join(f"{k}={v!r}" for k, v in step["args"].items())
                    st.markdown(f"**{step['tool']}**({args})")
                    st.code(step["result"] or "(waiting for confirmation)", language=None)
        continue
    with st.chat_message(item["role"]):
        st.write(item["content"])

    if st.session_state.pending_prompt:
        msg = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                resp, _ = post("/chat", {"message": msg, "thread_id": st.session_state.thread_id})
                handle(resp)
        st.rerun()

if st.session_state.error:
    st.error(st.session_state.error)

if st.session_state.pending:
    with st.container(border=True):
        st.warning("This will change the database:", icon=":material/warning:")
        for action in st.session_state.pending:
            st.write(f"- {action}")
        approve_col, cancel_col = st.columns(2)
        approve_col.button("Approve", type="primary", use_container_width=True,
                           on_click=answer_pending, args=(True,))
        cancel_col.button("Cancel", use_container_width=True, on_click=answer_pending, args=(False,))

if prompt := st.chat_input(
    "Click Approve or Cancel above..." if st.session_state.pending else "Ask about an asset, e.g. Where is AST1002?",
    disabled=bool(st.session_state.pending or st.session_state.pending_prompt),
):
    send(prompt)
    st.rerun()
