"""Streamlit web UI for the Asset Management Assistant. It is a client of api.py.

The conversation is the page. Assets mentioned in an answer appear under it as live cards.
The sidebar shows the whole register as a barcode; a switch opens every table beside the chat.
Data is re-read every couple of seconds and whatever just changed is highlighted.

Run (two terminals):
    uvicorn api:app --port 8000
    streamlit run ui.py --server.address localhost
or as one program, with the API inside this process (Streamlit Community Cloud): EMBED_API=1

Settings (Streamlit secrets, environment or .env): EMBED_API, API_URL, API_TOKEN, UI_PASSWORD,
DEPLOYED, CHAT_HISTORY_DB, and with EMBED_API also the API's own (GROQ_API_KEY, ...).
Without UI_PASSWORD the UI only opens for a browser on this computer.
With UI_PASSWORD set, the UI asks for it and each visitor sees only their own chats.
"""

from datetime import datetime
import hmac
import html
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import socket
import sqlite3
import threading
import time
import uuid

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

from live_tables import KEYS, describe, diff_tables

def load_settings() -> None:
    """Environment first, then Streamlit secrets, then .env. All end up as environment variables,
    which is where the API (embedded or not) reads its settings from."""
    try:
        for name, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(name, str(value))
    except st.errors.StreamlitSecretNotFoundError:
        pass  # no secrets file: normal on a local machine
    load_dotenv(Path(__file__).parent / ".env")


def is_on(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes"}


load_settings()

# 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 first, which uvicorn does not
# listen on, and every single request then takes 2 seconds instead of 0.02.
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
API_TOKEN = os.getenv("API_TOKEN", "")
UI_PASSWORD = os.getenv("UI_PASSWORD", "")
DEPLOYED = is_on("DEPLOYED")
EMBED_API = is_on("EMBED_API")
TIMEOUT = 180  # seconds; Groq's free tier may wait out its rate limit before answering
CHAT_HISTORY_DB = os.getenv("CHAT_HISTORY_DB", str(Path(__file__).parent / "chat_history.db"))

EXAMPLES = [
    "Show details of AST1002",
    "Who is using AST1002, and who is that employee's manager?",
    "Find an available laptop in Bangalore",
    "Move AST1002 from Ravi to Priya",
    "Add a Dell laptop AST1025 in Pune",
]

AVATAR = ":material/barcode_scanner:"
# Status colours read on both the light and the dark theme. Amber is used for changes only.
INK = {"Assigned": "#5B7BE0", "Available": "#2FA36B", "Retired": "#8A96A6"}
CHANGED = "#F2A900"
REFRESH_SECONDS = 2     # how often the tables are re-read
HIGHLIGHT_SECONDS = 30  # how long a changed cell stays highlighted
TABLE_HEIGHT = 420
MAX_CARDS = 6           # asset cards under an answer

st.set_page_config(page_title="Asset Assistant", page_icon=":material/barcode:",
                   layout="wide" if st.session_state.get("show_register") else "centered")

st.html(f"""<style>
  .block-container {{ padding-top: 4.75rem; padding-bottom: 1rem; }}
  [class*="st-key-said_"] {{ background: rgba(91, 123, 224, .16); border-radius: 14px 14px 2px 14px; padding: .6rem 1rem; max-width: min(34rem, 100%); }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 230px), 1fr)); gap: .6rem; }}
  .card {{ border: 1px solid rgba(138, 150, 166, .45); border-left: 7px solid var(--ink); padding: .6rem .8rem; line-height: 1.4; }}
  .card.available {{ border-left-style: double; }}
  .card.changed {{ border-color: {CHANGED}; box-shadow: 0 0 0 1px {CHANGED}; }}
  .card b {{ font-weight: 600; }}
  .card div {{ font-size: .9rem; overflow-wrap: anywhere; }}
  .register {{ display: grid; grid-template-columns: 1fr 1fr; gap: .9rem 1.25rem; }}
  .register .city {{ display: flex; flex-direction: column; gap: .3rem; }}
  .register .bars {{ display: flex; gap: 4px; align-items: flex-end; height: 40px; }}
  .register .bar {{ flex: 1 1 3px; max-width: 8px; height: 100%; background: var(--ink); }}
  .register .bar.available {{ background: none; border: 2px solid var(--ink); box-sizing: border-box; }}
  .register .bar.retired {{ height: 45%; }}
  .register .bar.changed {{ background: {CHANGED}; border-color: {CHANGED}; outline: 2px solid {CHANGED}; outline-offset: 1px; }}
  .register .name {{ font-size: .85rem; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: .25rem 1.25rem; margin-top: .75rem; font-size: .9rem; }}
  .legend span::before {{ content: ""; display: inline-block; width: 7px; height: 13px; margin-right: .5rem;
      vertical-align: -1px; background: var(--ink); box-sizing: border-box; }}
  .legend .available::before {{ background: none; border: 2px solid var(--ink); }}
  .legend .retired::before {{ height: 7px; }}
</style>""")


# ---------------------------------------------------------------------------
# Sign-in: nothing below runs, and the API is not called, until it succeeds
# ---------------------------------------------------------------------------

def visitor_is_local() -> bool:
    """A safety net for a forgotten --server.address localhost, not the protection itself: an
    address can be spoofed or hidden by a proxy. Hosted apps are covered by DEPLOYED / EMBED_API."""
    ip = st.context.ip_address  # None when the browser is on this computer
    return ip is None or ipaddress.ip_address(ip).is_loopback


def require_sign_in() -> None:
    if not UI_PASSWORD:
        if DEPLOYED or EMBED_API or not visitor_is_local():
            st.error("This app has no password set, so it only opens on the computer it runs on. "
                     "Set UI_PASSWORD in the host's secrets.")
            st.stop()
        return
    if st.session_state.get("signed_in"):
        return
    with st.container(width=420):
        st.title("Asset Assistant")
        st.write("Ask about XYZ Technologies' IT equipment, or have it assigned and transferred.")
        with st.form("sign_in"):
            given = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", type="primary")
        if submitted:
            if hmac.compare_digest(given.encode(), UI_PASSWORD.encode()):
                st.session_state.signed_in = True
                st.rerun()
            time.sleep(1)  # slows down guessing
            st.error("That password isn't right. Check it with whoever shared the link.")
    st.stop()


require_sign_in()


@st.cache_resource(show_spinner="Starting the assistant...")
def start_embedded_api() -> tuple[str, str]:
    """Run api.py inside this process, once for all visitors. Returns (url, token).
    It listens on 127.0.0.1 only, on a free port, and still requires the token."""
    import uvicorn

    if not os.getenv("API_TOKEN"):
        os.environ["API_TOKEN"] = secrets.token_urlsafe(32)
    import api

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(api.app, log_level="warning"))

    def run() -> None:
        try:
            server.run(sockets=[sock])
        except SystemExit:  # uvicorn's way of saying startup failed; it has logged the reason
            sock.close()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    deadline = time.time() + 60
    while not server.started:
        if not thread.is_alive() or time.time() > deadline:
            raise RuntimeError("The embedded API did not start. Check the app's log and secrets.")
        time.sleep(0.05)
    return f"http://127.0.0.1:{sock.getsockname()[1]}", os.environ["API_TOKEN"]


if EMBED_API:
    try:
        API_URL, API_TOKEN = start_embedded_api()
    except RuntimeError as e:
        st.error(str(e))
        st.stop()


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


def _own_chats() -> dict | None:
    """With a password the app is shared, so chats stay in the visitor's own session:
    a common file would show everyone everyone else's conversations. None = use the file."""
    return st.session_state.setdefault("own_chats", {}) if UI_PASSWORD else None


def list_conversations(limit: int = 20) -> list[dict]:
    if (own := _own_chats()) is not None:
        return sorted(own.values(), key=lambda c: c["updated_at"], reverse=True)[:limit]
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
    if (own := _own_chats()) is not None:
        return own.get(conv_id)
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
    if (own := _own_chats()) is not None:
        own[conv_id] = {"id": conv_id, "title": title, "thread_id": st.session_state.thread_id,
                        "history": st.session_state.history, "pending": st.session_state.pending,
                        "updated_at": now}
        return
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
    if (own := _own_chats()) is not None:
        own.pop(conv_id, None)
    else:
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

HEADERS = {"Authorization": f"Bearer {API_TOKEN}"} if API_TOKEN else {}


def _request(path: str, payload: dict) -> dict:
    """POST to the API. Returns {"response", "status", "error"}.
    Runs on a background thread, so it must not touch Streamlit."""
    try:
        r = requests.post(f"{API_URL}{path}", json=payload, headers=HEADERS, timeout=TIMEOUT)
    except requests.ConnectionError:
        return {"response": None, "status": None,
                "error": "The register's server isn't responding. Try again in a minute."}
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
    known = sum(len(i["tools"]) for i in st.session_state.history if i["role"] == "tools")
    job = {"path": path, "label": label, "outcome": None, "known_steps": known, "steps": []}

    def work() -> None:
        job["outcome"] = _request(path, payload)

    st.session_state.job = job
    threading.Thread(target=work, daemon=True).start()


def get(path: str, params: dict | None = None, timeout: int = 5) -> dict | None:
    """GET from the API, or None. The reason is kept in st.session_state.get_error."""
    try:
        r = requests.get(f"{API_URL}{path}", params=params, headers=HEADERS, timeout=timeout)
    except requests.RequestException:
        st.session_state.get_error = "The register's server isn't responding. Trying again every few seconds."
        return None
    if r.status_code == 200:
        return r.json()
    st.session_state.get_error = (
        "The server rejected this app's token. Set the same API_TOKEN for the UI and the API."
        if r.status_code == 401 else f"The server returned an error ({r.status_code}). Trying again every few seconds.")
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
    if st.session_state.thread_id is None:
        st.session_state.thread_id = uuid.uuid4().hex
    save_current_conversation()
    start_job("/chat", {"message": message, "thread_id": st.session_state.thread_id}, "Working on it...")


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


def step_label(step: dict) -> str:
    """What the assistant is doing, in plain words."""
    args = {k: v for k, v in step["args"].items() if v}
    if step["tool"] == "get_asset":
        return f"Looking up {args.get('asset_code', 'an asset')}"
    if step["tool"] == "get_employee":
        return f"Looking up {args.get('employee', 'a person')}"
    if step["tool"] == "search_assets":
        wanted = " ".join(str(args[k]).lower() for k in ("status", "category") if k in args) or "equipment"
        return f"Searching for {wanted}" + (f" in {args['city']}" if "city" in args else "")
    return "Checking the change" if step["result"] is None else "Change recorded"


@st.fragment(run_every=0.7)
def wait_for_reply() -> None:
    """Only drawn while a job is running: shows each step as it happens, then the answer."""
    job = st.session_state.job
    if job is None or job["outcome"] is not None:
        if job is not None:
            finish_job(job)
        st.rerun()
    with st.chat_message("assistant", avatar=AVATAR):
        for line in job["steps"]:
            st.markdown(f":small[{line}]")
        st.write(job["label"])
    if job["path"] == "/chat":  # drawn first, fetched after: a slow fetch never hides the progress
        state = get(f"/chat/{st.session_state.thread_id}")
        job["steps"] = [step_label(s) for s in (state or {}).get("tool_steps", [])[job["known_steps"]:]]


# ---------------------------------------------------------------------------
# Live tables
# ---------------------------------------------------------------------------

# Columns shown per table: {database column: heading}
COLUMNS = {
    "assets": {"asset_code": "Code", "asset_name": "Asset", "assigned_to_name": "Held by", "status": "Status",
               "assigned_to": "Employee ID", "category": "Category",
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
        st.write("Nothing matches these filters. Clear the search or choose All.")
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
    st.dataframe(styled, hide_index=True, width="stretch", height=TABLE_HEIGHT,
                 column_config=dict(columns))


def asset_filters(assets: list[dict]) -> list[dict]:
    text_col = st.container()
    cat_col, city_col, status_col = st.columns(3)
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


def draw_register(assets: list[dict]) -> None:
    """The register as a barcode: one bar per asset, grouped by city. Height and fill show the
    status (so it doesn't rely on colour), amber marks an asset that just changed."""
    cities = []
    for city in sorted({a["city"] for a in assets}):
        bars = []
        for a in (x for x in assets if x["city"] == city):
            changed = " changed" if ("assets", a["asset_code"]) in st.session_state.highlights else ""
            holder = a["assigned_to_name"] or a["status"]
            tip = html.escape(f"{a['asset_code']}, {a['asset_name']}, {holder}", quote=True)
            bars.append(f'<div class="bar {a["status"].lower()}{changed}" '
                        f'style="--ink:{INK[a["status"]]}" title="{tip}"></div>')
        cities.append(f'<div class="city" style="--n:{len(bars)}"><div class="bars">{"".join(bars)}</div>'
                      f'<div class="name">{html.escape(city)}</div></div>')
    counts = {s: sum(a["status"] == s for a in assets) for s in INK}
    legend = "".join(f'<span class="{s.lower()}" style="--ink:{INK[s]}">{n} {s.lower()}</span>'
                     for s, n in counts.items())
    summary = ", ".join(f"{n} {s.lower()}" for s, n in counts.items())
    st.html(f'<div class="register" role="img" aria-label="{len(assets)} assets: {summary}">{"".join(cities)}</div>'
            f'<div class="legend">{legend}</div>')


def mentioned_assets() -> list[str]:
    """Asset codes the latest exchange is about: named in the pending change or the reply,
    otherwise found by the assistant's lookups."""
    tools_text, reply = "", ""
    for item in reversed(st.session_state.history):
        if item["role"] == "user":
            break
        if item["role"] == "assistant":
            reply = item["content"] + " " + reply
        else:
            tools_text += " ".join(step["result"] or "" for step in item["tools"])
    said = " ".join(st.session_state.pending or []) + " " + reply
    codes = re.findall(r"\bAST\d{4}\b", said) or re.findall(r"\bAST\d{4}\b", tools_text)
    real = {a["asset_code"] for a in (st.session_state.snapshot or {}).get("assets", [])}
    return [c for c in dict.fromkeys(codes) if c in real]


@st.fragment(run_every=REFRESH_SECONDS)
def live_cards(codes: list[str]) -> None:
    """The assets an answer is about, as they are right now."""
    by_code = {a["asset_code"]: a for a in st.session_state.snapshot["assets"]}
    cards = []
    for code in codes[:MAX_CARDS]:
        a = by_code.get(code)
        if a is None:
            continue
        hit = st.session_state.highlights.get(("assets", code))
        holder = f"With {a['assigned_to_name']}" if a["assigned_to_name"] else a["status"]
        if hit and "assigned_to_name" in hit["fields"]:
            holder += f", was {hit['fields']['assigned_to_name'][0] or 'in stock'}"
        place = ", ".join(x for x in (a["location_detail"], a["city"]) if x)
        e = html.escape
        cards.append(f'<div class="card {a["status"].lower()}{" changed" if hit else ""}" style="--ink:{INK[a["status"]]}">'
                     f'<b>{e(code)}</b> {e(a["asset_name"])}<div>{e(holder)}</div><div>{e(place)}</div></div>')
    st.html(f'<div class="cards">{"".join(cards)}</div>')
    if len(codes) > MAX_CARDS:
        st.caption(f"{len(codes) - MAX_CARDS} more in the full register.")


def next_questions(codes: list[str]) -> list[str]:
    """Sensible follow-ups when an answer is about one asset."""
    if len(codes) != 1:
        return []
    a = next(x for x in st.session_state.snapshot["assets"] if x["asset_code"] == codes[0])
    asked = {i["content"] for i in st.session_state.history if i["role"] == "user"}
    ideas = [f"Find an available {a['category'].lower()} in {a['city']}"]
    latest = []  # what the assistant has just looked up
    for item in reversed(st.session_state.history):
        if item["role"] == "user":
            break
        latest += [step["tool"] for step in item["tools"]]
    if a["assigned_to_name"] and "get_employee" not in latest:
        ideas.insert(0, f"Who is {a['assigned_to_name']}'s manager?")
    return [q for q in ideas if q not in asked]


@st.fragment(run_every=REFRESH_SECONDS)
def live_register() -> None:
    """Reads the tables, notes what changed, and draws the barcode in the sidebar.
    Refreshes on its own timer without re-running the chat."""
    tables = get("/tables")
    if tables is not None:
        record_changes(tables)
    else:
        st.warning(st.session_state.get_error, icon=":material/cloud_off:")
    if st.session_state.snapshot is not None:
        draw_register(st.session_state.snapshot["assets"])


@st.fragment(run_every=REFRESH_SECONDS)
def live_tables() -> None:
    """Every table, as live_register() last read it. Drawn after it, so it runs right after it."""
    tables = st.session_state.snapshot
    if tables is None:
        return
    assets = tables["assets"]
    assets_tab, employees_tab, history_tab, activity_tab = st.tabs(
        ["Assets", "Employees", "Transfers", "Changes"])
    with assets_tab:
        draw_table("assets", asset_filters(assets))
    with employees_tab:
        draw_table("employees", tables["employees"])
    with history_tab:
        draw_table("transfer_history", tables["transfer_history"])
    with activity_tab:
        if not st.session_state.activity:
            st.write("Nothing has changed since you opened this page. Ask the assistant to transfer or add something.")
        for at, text in st.session_state.activity:
            st.text(f"{at}   {text}")
    st.caption("Updates by itself. Amber marks a change, green a new row.")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

busy = st.session_state.job is not None

with st.sidebar:
    st.button("New conversation", on_click=start_new_chat, type="primary", width="stretch", disabled=busy)

    saved_chats = list_conversations()
    if saved_chats:
        st.subheader("Conversations")
    for conv in saved_chats:
        is_active = conv["id"] == st.session_state.conv_id
        col_open, col_del = st.columns([5, 1])
        if col_open.button(conv["title"], key=f"open_{conv['id']}", width="stretch",
                           type="secondary" if is_active else "tertiary",
                           disabled=busy or (bool(st.session_state.pending) and not is_active)):
            _apply_conversation(conv)
            st.rerun()
        if col_del.button("", icon=":material/delete:", key=f"del_{conv['id']}", type="tertiary",
                          help=f"Delete {conv['title']}",
                          disabled=busy or (bool(st.session_state.pending) and is_active)):
            delete_conversation(conv["id"])
            st.rerun()

    st.divider()
    live_register()
    st.toggle("Open the full register", key="show_register", help="Every table, beside the conversation")
    show_tools = st.toggle("Show the assistant's steps", value=True,
                           help="Each lookup the assistant made, and what it found")
    info = health()
    if info:
        st.caption(f"Answers by {info['model']} on {info['provider'].title()}")
    if UI_PASSWORD and st.button("Sign out", type="tertiary"):
        st.session_state.clear()
        st.rerun()


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

def draw_greeting() -> None:
    st.title("What do you need?")
    snapshot = st.session_state.snapshot
    free = [a for a in snapshot["assets"] if a["status"] == "Available"] if snapshot else []
    st.write((f"{len(free)} of {len(snapshot['assets'])} assets are free right now. " if snapshot else "")
             + "Ask where something is or who has it. To add or transfer equipment, just say so; "
               "I'll show you the change before making it.")
    with st.container(horizontal=True):
        for example in EXAMPLES:
            if st.button(example, disabled=busy):
                send(example)
                st.rerun()


def draw_conversation() -> None:
    history = st.session_state.history
    greeting = st.empty()  # a slot of its own, so it clears at once when a question is sent
    if not history:
        with greeting.container():
            draw_greeting()

    for n, item in enumerate(history):
        if item["role"] == "user":
            with st.container(horizontal_alignment="right"):
                with st.container(key=f"said_{n}", width="content"):
                    st.write(item["content"])
        elif item["role"] == "assistant":
            with st.chat_message("assistant", avatar=AVATAR):
                st.write(item["content"])
        elif show_tools:
            steps = len(item["tools"])
            with st.expander(f"How I found this, {steps} step{'s' if steps != 1 else ''}"):
                for step in item["tools"]:
                    args = ", ".join(f"{k}={v!r}" for k, v in step["args"].items())
                    st.markdown(f"**{step['tool']}** ({args})")
                    st.code(step["result"] or "Waiting for your approval", language=None, wrap_lines=True)

    if st.session_state.error:
        st.error(st.session_state.error)
    if busy:
        wait_for_reply()
        return

    codes = mentioned_assets() if history else []
    if st.session_state.pending:
        with st.chat_message("assistant", avatar=AVATAR):
            st.markdown("**Shall I make this change?**")
            for action in st.session_state.pending:
                st.write(action)
            if codes:
                live_cards(codes)
            with st.container(horizontal=True):
                st.button("Approve", type="primary", on_click=answer_pending, args=(True,))
                st.button("Cancel", on_click=answer_pending, args=(False,))
        return
    if codes:
        live_cards(codes)
        with st.container(horizontal=True):
            for question in next_questions(codes):
                if st.button(question):
                    send(question)
                    st.rerun()


if st.session_state.show_register:
    chat_col, data_col = st.columns([1, 1], gap="large")
    with chat_col:
        draw_conversation()
    with data_col:
        live_tables()
else:
    draw_conversation()

if prompt := st.chat_input(
    "Approve or cancel the change first" if st.session_state.pending else "Ask about equipment",
    disabled=bool(st.session_state.pending) or busy, max_chars=2000,
):
    send(prompt)
    st.rerun()
