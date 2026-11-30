"""Streamlit web UI for the Asset Management Assistant. It is a client of api.py.

Left: the chat. Right: every table in the database, refreshed every couple of seconds,
with the cells that just changed highlighted.

Run (two terminals):
    uvicorn api:app --port 8000
    streamlit run ui.py --server.address localhost
(--server.address localhost: Streamlit otherwise listens on every network interface,
so anyone on your network could open the UI and change assets through it.)
Set API_URL if the API is not on http://127.0.0.1:8000.
"""

from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
import uuid

import pandas as pd
import requests
import streamlit as st

from live_tables import KEYS, describe, diff_tables

# 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 first, which uvicorn does not
# listen on, and every single request then takes 2 seconds instead of 0.02.
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 180  # seconds; Groq's free tier may wait out its rate limit before answering
CHAT_HISTORY_DB = os.getenv("CHAT_HISTORY_DB", str(Path(__file__).parent / "chat_history.db"))

EXAMPLES = [
    "Show details of AST1002",
    "Who is using AST1002, and who is that employee's manager?",
    "Find an available laptop in Bangalore",
    "Move AST1002 from Ravi to Priya",
    "Add a Dell laptop AST1025 in Pune",
]

REFRESH_SECONDS = 2     # how often the tables are re-read
HIGHLIGHT_SECONDS = 30  # how long a changed cell stays highlighted
PANEL_HEIGHT = 520      # chat and tables are about the same height, so both stay on screen

st.set_page_config(page_title="Asset Assistant", page_icon=":material/devices:", layout="wide")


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

def _request(path: str, payload: dict) -> dict:
    """POST to the API. Returns {"response", "status", "error"}.
    Runs on a background thread, so it must not touch Streamlit."""
    try:
        r = requests.post(f"{API_URL}{path}", json=payload, timeout=TIMEOUT)
    except requests.ConnectionError:
        return {"response": None, "status": None,
                "error": f"Can't reach the API at {API_URL}. Start it with: uvicorn api:app"}
    except requests.Timeout:
        return {"response": None, "status": None, "error": "The API took too long to answer. Try again."}
    except requests.RequestException as e:
        return {"response": None, "status": None, "error": f"Request failed: {e}"}
    try:
        body = r.json()
    except ValueError:
        body = {}
    if r.status_code != 200:
        return {"response": None, "status": r.status_code, "error": str(body.get("detail") or r.text)}
    return {"response": body, "status": 200, "error": None}


def start_job(path: str, payload: dict, label: str) -> None:
    """Send a request in the background. The script run ends at once, so the tables keep
    refreshing while the agent works; wait_for_reply() picks the answer up."""
    job = {"path": path, "label": label, "outcome": None}

    def work() -> None:
        job["outcome"] = _request(path, payload)

    st.session_state.job = job
    threading.Thread(target=work, daemon=True).start()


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
    st.session_state.error = None
    st.query_params["chat"] = conv["id"]


def start_new_chat() -> None:
    st.session_state.conv_id = uuid.uuid4().hex[:12]
    st.session_state.thread_id = None
    st.session_state.history = []
    st.session_state.pending = None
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
    st.session_state.setdefault("job", None)          # request running in the background
    st.session_state.setdefault("snapshot", None)     # last /tables result, to compare with
    st.session_state.setdefault("highlights", {})     # (table, key) -> {"at", "kind", "fields"}
    st.session_state.setdefault("activity", [])       # [(time, text)], newest first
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
    """Show the user's message straight away and ask the agent in the background."""
    st.session_state.error = None
    st.session_state.history.append({"role": "user", "content": message, "tools": []})
    save_current_conversation()
    start_job("/chat", {"message": message, "thread_id": st.session_state.thread_id}, "Thinking...")


def answer_pending(approve: bool) -> None:
    st.session_state.error = None
    start_job("/chat/resume", {"thread_id": st.session_state.thread_id, "approve": approve},
              "Making the change..." if approve else "Cancelling...")


def finish_job(job: dict) -> None:
    """Store the result of a finished background request in the page state."""
    st.session_state.job = None
    outcome = job["outcome"]
    if job["path"] == "/chat/resume" and outcome["status"] == 409:
        st.session_state.pending = None   # already answered, e.g. in another tab
        save_current_conversation()
        return
    st.session_state.error = outcome["error"]
    response = outcome["response"]
    if response is not None and job["path"] == "/chat/resume":
        _sync_tool_results(response["thread_id"])
    handle(response)


@st.fragment(run_every=0.5)
def wait_for_reply() -> None:
    """Only drawn while a job is running: checks every half second whether it finished."""
    job = st.session_state.job
    if job is None or job["outcome"] is not None:
        if job is not None:
            finish_job(job)
        st.rerun()
    with st.chat_message("assistant"):
        st.markdown(f":material/hourglass_top: *{job['label']}*")


# ---------------------------------------------------------------------------
# Live tables
# ---------------------------------------------------------------------------

# Columns shown per table: {database column: heading}
COLUMNS = {
    "assets": {"asset_code": "Code", "asset_name": "Asset", "status": "Status",
               "assigned_to_name": "Held by", "assigned_to": "Employee ID", "category": "Category",
               "city": "City", "location_detail": "Location", "purchase_date": "Purchased"},
    "employees": {"employee_id": "ID", "name": "Name", "designation": "Role", "department": "Department",
                  "city": "City", "manager_name": "Manager", "email": "Email"},
    "transfer_history": {"id": "#", "asset_code": "Code", "asset_name": "Asset", "from_name": "From",
                         "to_name": "To", "transferred_at": "When (UTC)", "note": "Note"},
}
ADDED_STYLE = "background-color: rgba(34, 197, 94, 0.30)"     # green: new row
UPDATED_STYLE = "background-color: rgba(245, 158, 11, 0.45)"  # amber: changed cell


def record_changes(tables: dict) -> None:
    """Compare with the previous snapshot; remember what to highlight and log it."""
    now = time.time()
    previous, st.session_state.snapshot = st.session_state.snapshot, tables
    changes = diff_tables(previous, tables) if previous else []
    for change in changes:
        st.session_state.highlights[change["table"], change["key"]] = {"at": now, **change}
        text = describe(change, tables)
        if text:
            st.session_state.activity.insert(0, (datetime.now().strftime("%H:%M:%S"), text))
            st.toast(text, icon=":material/sync:")
    del st.session_state.activity[20:]
    st.session_state.highlights = {
        k: h for k, h in st.session_state.highlights.items() if now - h["at"] < HIGHLIGHT_SECONDS
    }


def draw_table(table: str, rows: list[dict]) -> None:
    """Draw one table, recently changed rows first, with the changed cells coloured."""
    columns, key_col = COLUMNS[table], KEYS[table]
    if not rows:
        st.info("No rows match.")
        return
    recent = {k: h for (t, k), h in st.session_state.highlights.items() if t == table}
    rows = sorted(rows, key=lambda r: r[key_col] not in recent)  # stable: otherwise keeps its order
    frame = pd.DataFrame(rows, columns=list(columns), dtype=object)
    frame = frame.where(frame.notna(), "")
    styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
    for i, row in enumerate(rows):
        hit = recent.get(row[key_col])
        if hit and hit["kind"] == "added":
            styles.iloc[i] = ADDED_STYLE
        elif hit:
            styles.loc[i, [c for c in hit["fields"] if c in columns]] = UPDATED_STYLE
    styled = frame.style.apply(lambda _: styles, axis=None)
    st.dataframe(styled, hide_index=True, width="stretch", height=PANEL_HEIGHT - 190,
                 column_config=dict(columns))


def asset_filters(assets: list[dict]) -> list[dict]:
    text_col, cat_col, city_col, status_col = st.columns([2, 1, 1, 1])
    text = text_col.text_input("Search", placeholder="Code, name or person", key="f_text").strip().lower()
    category = cat_col.selectbox("Category", ["All"] + sorted({a["category"] for a in assets}), key="f_category")
    city = city_col.selectbox("City", ["All"] + sorted({a["city"] for a in assets}), key="f_city")
    status = status_col.selectbox("Status", ["All", "Available", "Assigned", "Retired"], key="f_status")
    searched = ("asset_code", "asset_name", "assigned_to_name", "assigned_to")
    return [a for a in assets
            if (category == "All" or a["category"] == category)
            and (city == "All" or a["city"] == city)
            and (status == "All" or a["status"] == status)
            and (not text or any(text in (a[c] or "").lower() for c in searched))]


@st.fragment(run_every=REFRESH_SECONDS)
def live_panel() -> None:
    """The right-hand side. Refreshes on its own timer without re-running the chat."""
    tables = get("/tables")
    online = tables is not None
    if online:
        record_changes(tables)
    else:
        st.warning(f"Can't reach the API at {API_URL}. Retrying every {REFRESH_SECONDS} seconds.",
                   icon=":material/cloud_off:")
        tables = st.session_state.snapshot
        if tables is None:
            return

    assets = tables["assets"]
    by_status = {s: sum(a["status"] == s for a in assets) for s in ("Assigned", "Available", "Retired")}
    numbers = {"Assets": len(assets), **by_status, "Transfers": len(tables["transfer_history"])}
    for col, (label, value) in zip(st.columns(len(numbers)), numbers.items()):
        col.metric(label, value)

    assets_tab, employees_tab, history_tab, activity_tab = st.tabs(
        [":material/devices: Assets", ":material/group: Employees",
         ":material/swap_horiz: Transfer history", ":material/bolt: Live changes"])
    with assets_tab:
        draw_table("assets", asset_filters(assets))
    with employees_tab:
        draw_table("employees", tables["employees"])
    with history_tab:
        draw_table("transfer_history", tables["transfer_history"])
    with activity_tab:
        if not st.session_state.activity:
            st.info("Changes made while this page is open appear here.")
        for at, text in st.session_state.activity:
            st.markdown(f"`{at}`  {text}")
    if online:
        st.caption(f":green[●] Live, updated {datetime.now():%H:%M:%S}. "
                   "Green row = new, amber cell = just changed.")
    else:
        st.caption(":red[●] Offline: showing the last data received.")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Asset Assistant")
    info = health()
    if info:
        st.caption(f"Model: {info['provider']} / {info['model']}")
    else:
        st.error(f"API not reachable at {API_URL}")

    show_tools = st.toggle("Show tool calls", value=True, help="See which tools the agent chose and what they returned")
    busy = st.session_state.job is not None
    st.button("New conversation", on_click=start_new_chat, type="primary", use_container_width=True, disabled=busy)

    saved_chats = list_conversations()
    if saved_chats:
        st.subheader("Saved chats")
        for conv in saved_chats:
            is_active = conv["id"] == st.session_state.conv_id
            col_open, col_del = st.columns([5, 1])
            label = f"▶ {conv['title']}" if is_active else conv["title"]
            if col_open.button(label, key=f"open_{conv['id']}", use_container_width=True,
                               disabled=busy or (bool(st.session_state.pending) and not is_active)):
                _apply_conversation(conv)
                st.rerun()
            if col_del.button("✕", key=f"del_{conv['id']}", help="Delete chat",
                              disabled=busy or (bool(st.session_state.pending) and is_active)):
                delete_conversation(conv["id"])
                st.rerun()

    st.subheader("Try asking")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True, disabled=busy or bool(st.session_state.pending)):
            send(example)
            st.rerun()


# ---------------------------------------------------------------------------
# Conversation
# ---------------------------------------------------------------------------

st.subheader("XYZ Technologies - IT assets")

chat_col, data_col = st.columns([2, 3], gap="large")

with data_col:
    live_panel()

with chat_col:
    with st.container(height=PANEL_HEIGHT):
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

        if st.session_state.error:
            st.error(st.session_state.error)

        if st.session_state.job is not None:
            wait_for_reply()
        elif st.session_state.pending:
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
        disabled=bool(st.session_state.pending or st.session_state.job),
    ):
        send(prompt)
        st.rerun()
