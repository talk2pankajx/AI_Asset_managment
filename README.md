# Asset Management Assistant

An AI assistant for XYZ Technologies' IT assets. Staff chat with it to look up an asset, ask who is using it and who their manager is, find an available device, add a new asset, or transfer one between employees.

An AI agent decides which tool to call for each message. Nothing is routed by hand per question type. Every change to the data needs the user's explicit approval first.

## Contents

- [Features](#features)
- [Getting started](#getting-started)
  - [Requirements](#requirements)
  - [Install](#install)
  - [Configure](#configure)
  - [Run](#run)
  - [Deploy](#deploy)
- [API](#api)
- [How it works](#how-it-works)
  - [Architecture](#architecture)
  - [Message flow](#message-flow)
  - [The confirm step](#the-confirm-step)
- [Database](#database)
- [Project structure](#project-structure)
- [Edge cases handled](#edge-cases-handled)
- [Testing and evaluation](#testing-and-evaluation)
- [Known limitations](#known-limitations)

---

## Features

| Feature | Example | What the agent does |
|---|---|---|
| Search by asset code | "Show details of AST1002" | `get_asset` |
| Natural-language question | "Where is AST1002 located?" | `get_asset` |
| Multi-step question | "Who is using AST1002, and who is that employee's manager?" | `get_asset` → `get_employee` |
| Conversation memory | "Who is using it?" (it = the last asset discussed) | remembers the thread |
| Recommendation | "Find an available laptop in Bangalore" | `search_assets` |
| Add an asset | "Add a Dell laptop AST1025 in Pune" | `add_asset`, after you approve |
| Transfer an asset | "Move AST1002 from Ravi to Priya" | `transfer_asset`, after you approve |

**Tech stack:** Python 3.11+, LangGraph, LangChain tools, Groq (`openai/gpt-oss-120b`), SQLite, FastAPI, Streamlit.

---

## Getting started

### Requirements

- Python 3.11 or newer
- A free Groq API key from <https://console.groq.com/keys>

The commands below are for Windows PowerShell.

### Install

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

There is no separate database step. The database is built in memory from `schema.sql` and `data/*.csv` the first time it's used.

### Configure

Copy the template, then put your Groq key in `.env`:

```powershell
Copy-Item .env.example .env
```

| Variable | Required | Purpose |
|---|---|---|
| `LLM_PROVIDER` | yes | `groq` or `ollama` |
| `GROQ_API_KEY` | yes (for Groq) | Your Groq key |
| `GROQ_MODEL` | yes (for Groq) | Model name; `openai/gpt-oss-120b` recommended |
| `GROQ_FALLBACK_MODELS` | no | Other Groq models to try, in order, when the main one hits its limit. Comma-separated |
| `OMNIROUTE_API_KEY` / `_BASE_URL` / `_MODEL` | no | Fallback provider; empty key disables it |
| `ASSETS_DB` | no | File path to persist asset data (default: in memory) |
| `CHAT_HISTORY_DB` | no | Where the UI stores chat history |
| `API_TOKEN` | when deployed separately | Secret the UI sends to the API; the same value for both. Empty = open API. Generated automatically with `EMBED_API` |
| `UI_PASSWORD` | when deployed | Password for the UI. With it set, chats stay private to each visitor and are not saved to disk |
| `EMBED_API` | when deployed | `1` runs the API inside the UI's process. Always needs `UI_PASSWORD` |
| `DEPLOYED` | when deployed | `1` makes the API refuse to start without `API_TOKEN`, and the UI refuse to open without `UI_PASSWORD` |
| `API_URL` | no | Where the UI finds the API (default `http://127.0.0.1:8000`) |

`.env` is listed in `.gitignore`. Never commit it: this repository is public.

**Deploying:** no `.env` file is needed; see [Deploy](#deploy).

> **Model choice:** `openai/gpt-oss-120b` on Groq's free tier handles tool calls reliably. Smaller free-tier models (e.g. `qwen/qwen3.8-27b`) may interpret prompts like "Add a Dell laptop" without calling `add_asset`. Groq counts limits separately per model, so list smaller models in `GROQ_FALLBACK_MODELS` as backups rather than as the main model.

### Run

There are two ways to use the assistant: a terminal chat, or a web UI backed by the API.

#### Option A — Terminal chat

```powershell
.venv\Scripts\Activate.ps1
python cli.py --verbose
```

- The CLI talks directly to the agent; no API server needed.
- `--verbose` prints each tool call the agent makes and what the tool returned.
- Type `new` for a fresh conversation, `exit` to quit.
- Changes ask `Proceed? [y/n]`.

#### Option B — Web UI (Streamlit)

Requires two terminals, both from the project folder. Start the API first.

**Terminal 1 — API backend:**

```powershell
.venv\Scripts\Activate.ps1
uvicorn api:app --port 8000
```

**Terminal 2 — Streamlit UI:**

```powershell
.venv\Scripts\Activate.ps1
streamlit run ui.py --server.address localhost
```

Open <http://localhost:8501>. Interactive API docs are at <http://localhost:8000/docs>.

> **Security:** `--server.address localhost` keeps the UI on this machine. Without a password, the UI also refuses visitors from other computers, but don't rely on that alone.

**UI features:**

- **The register as a barcode:** one bar per asset, grouped by city. Filled = assigned, outlined = available, short = retired, amber = just changed.
- **Live tables next to the chat:** all assets, employees and transfer history, re-read every 2 seconds. When the assistant makes a change, the row moves to the top, changed cells turn amber, new rows turn green (for 30 seconds), and a notification pops up. Changes made in another tab or through the API appear too.
- **Live changes** tab: a log of what changed while the page has been open. Assets can be searched and filtered by category, city and status.
- The tables keep refreshing while the agent is thinking, so a change shows as soon as it is saved, before the reply arrives.
- Your message appears on screen immediately when you send it, before the agent replies.
- Chat history is saved to `chat_history.db` and restored on page reload; conversations survive completed tasks and browser refreshes.
- The sidebar lists all saved chats; click to switch between them or `✕` to delete.
- The **Tools used** expander shows each tool call with its result (populated after **Approve** / **Cancel**).
- The chat input is disabled while an **Approve / Cancel** confirmation is pending.

### Deploy

On **Streamlit Community Cloud** the app runs as one program: with `EMBED_API=1`, `ui.py` starts the API inside its own process, on a private address that still needs a token.

1. Push the repository to GitHub.
2. At <https://share.streamlit.io>, create an app from the repository with `ui.py` as the main file. In **Advanced settings** choose Python 3.12.
3. In the same place, paste [.streamlit/secrets.example.toml](.streamlit/secrets.example.toml) into **Secrets** and fill in `GROQ_API_KEY` and a long `UI_PASSWORD` there. Never commit real values.
4. Deploy, open the link and sign in.

Leave `OMNIROUTE_API_KEY` out unless its URL is reachable from the server. Data and conversations live in memory, so they reset when the app sleeps, restarts or is redeployed.

Any other host that keeps a Python process running works the same way: set those values as environment variables and run `streamlit run ui.py --server.address 0.0.0.0 --server.port $PORT --server.headless true`.

---

## API

### Endpoints

| Method | Path | Body / Params | Purpose |
|---|---|---|---|
| POST | `/chat` | `{"message": str, "thread_id": str \| null}` | Send a message. Leave `thread_id` empty to start a conversation; send the returned one back to continue it. |
| POST | `/chat/resume` | `{"thread_id": str, "approve": bool}` | Approve or cancel a pending change. |
| GET | `/chat/{thread_id}` | | Read the full saved conversation: messages, tool steps, pending confirmation. |
| GET | `/assets` | `category`, `city`, `status`, `limit` | List assets with optional filters; also returns all cities. |
| GET | `/tables` | | Every row of every table in one consistent snapshot (the UI polls this). |
| GET | `/health` | | Model, fallback and row counts. |
| GET | `/docs` | | Interactive documentation (OpenAPI). |

### Response format

Both POST endpoints return:

```json
{
  "thread_id": "3f9c...",
  "reply": "AST1002 is a Lenovo ThinkPad T14 on the 3rd Floor in Bangalore, assigned to Ravi Kumar (EMP005).",
  "pending_actions": null,
  "tool_steps": [
    {"tool": "get_asset", "args": {"asset_code": "AST1002"}, "result": "AST1002: Lenovo ThinkPad T14 (Laptop)\n..."}
  ]
}
```

### Making a change (two calls)

**1. Ask for the change:**

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/chat -ContentType 'application/json' -Body '{"message": "Move AST1002 from Ravi to Priya"}'
```

This returns `"reply": null` and `"pending_actions": ["Transfer AST1002 (Lenovo ThinkPad T14) from Ravi Kumar (EMP005) to Priya Sharma (EMP006)"]`. Nothing has changed yet.

**2. Approve it:**

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/chat/resume -ContentType 'application/json' -Body '{"thread_id": "<thread_id from the first response>", "approve": true}'
```

### Status codes

| Status | When |
|---|---|
| 200 | OK |
| 409 | `/chat/resume` called with no change waiting on that thread |
| 422 | Invalid body, e.g. an empty message |
| 502 | The model provider failed (rate limit, bad key, network); `detail` says which |

---

## How it works

### Architecture

```mermaid
flowchart TD
    UI["Streamlit web UI<br/>ui.py · :8501"] -- HTTP --> API["FastAPI<br/>api.py · /chat · /chat/resume · /chat/{id} · /assets · /tables · /health · /docs"]
    CLI["Terminal chat<br/>cli.py --verbose"] -- direct call --> G
    API --> G

    subgraph G["LangGraph graph · agent.py"]
        AGENT["agent<br/>LLM decides: answer or call a tool"]
        TOOLS["tools<br/>runs the chosen tool"]
        CONFIRM["confirm<br/>pre-check, then ask the user"]
        AGENT -- "read tool" --> TOOLS
        TOOLS -- result --> AGENT
        AGENT -- "write tool" --> CONFIRM
        CONFIRM -- approved --> TOOLS
        CONFIRM -- "declined / refused" --> AGENT
    end

    LLM["Groq LLM<br/>fallback: OmniRoute"] <--> AGENT
    MEM["Memory (checkpointer)<br/>messages per thread_id"] <--> G
    TOOLS --> T["5 tools · tools.py<br/>input cleanup · plain-text results"]
    T --> DB[("SQLite in memory · db.py<br/>built from schema.sql + data/*.csv")]
```

All diagrams, including the compiled agent graph and the approval sequence, are in [diagrams/](diagrams/).

### Message flow

1. The `agent` node sends the system prompt, the last 20 messages and the 5 tool descriptions to the LLM.
2. `route_after_agent`, the only routing code in the project, reads the LLM's reply:
   - no tool call → the reply goes to the user
   - a read tool → `tools` runs it, then the result goes back to the `agent`
   - `add_asset` or `transfer_asset` → `confirm` first
3. The loop repeats until the agent can answer. A two-step question loops twice; the agent picks the second tool after reading the first result.

### The confirm step

This is code, not a prompt instruction, so the model can't skip it.

1. **Pre-check.** It dry-runs the change against the business rules (unknown asset, retired asset, wrong current holder, duplicate code, ambiguous name).
2. **Refuse early.** If the change would be refused, the user is never asked; the agent explains why.
3. **Ask.** Otherwise LangGraph's `interrupt()` pauses the graph and shows exactly what will happen, with real names. **Yes** runs it; **no** cancels it.
4. **Re-check on write.** The write re-checks the same rules inside a database transaction, in case the data changed while the user was deciding.

---

## Database

```mermaid
erDiagram
    EMPLOYEES ||--o{ EMPLOYEES : "manager_id"
    EMPLOYEES ||--o{ ASSETS : "assigned_to"
    ASSETS ||--o{ TRANSFER_HISTORY : "asset_code"
    EMPLOYEES ||--o{ TRANSFER_HISTORY : "from / to"
    EMPLOYEES {
        text employee_id PK
        text name
        text email
        text department
        text designation
        text city
        text manager_id FK "NULL = top of org"
    }
    ASSETS {
        text asset_code PK "AST + 4 digits"
        text asset_name
        text category "Laptop, Desktop, Monitor, Phone, Printer, Accessory"
        text city
        text location_detail "e.g. 3rd Floor"
        text status "Available, Assigned, Retired"
        text assigned_to FK
        text purchase_date "YYYY-MM-DD"
    }
    TRANSFER_HISTORY {
        int id PK
        text asset_code FK
        text from_employee_id FK "NULL = from stock"
        text to_employee_id FK
        text transferred_at
        text note
    }
```

### Design choices

- **Manager lookup:** `manager_id` points back into `employees`, so "who is their manager" is a second simple lookup.
- **IDs, not names:** assets store the employee's ID, so two people with the same name never get mixed up. Tool results still show the name.
- **The database enforces its own rules:**
  - `CHECK` constraints reject malformed codes and unknown categories or statuses.
  - `CHECK ((status = 'Assigned') = (assigned_to IS NOT NULL))` keeps status and owner consistent.
  - Foreign keys reject unknown employees.
- **Matching:** `COLLATE NOCASE` makes lookups case-insensitive. Synonyms such as "notebook" → Laptop and "Bengaluru" → Bangalore are mapped in `tools.py`.
- **Transfers:** the `UPDATE` and the history `INSERT` run in one transaction, so a transfer either happens completely or not at all.
- **No SQL from the LLM:** it never writes SQL. Every query is a fixed, parameterised function in `db.py`.

### Sample data

12 employees and 24 assets in Bangalore, Hyderabad, Pune and Chennai. It includes deliberate edge cases:

- two employees called Rahul
- a CEO with no manager
- one retired laptop (AST1014)
- no available laptops in Chennai

---

## Project structure

```
schema.sql              tables, CHECK constraints, foreign keys, indexes
data/                   seed data: employees.csv, assets.csv, transfer_history.csv
db.py                   in-memory SQLite: setup, fixed parameterised queries, transactions
tools.py                the 5 @tool functions: input cleanup, rule pre-checks, text results
agent.py                LLM setup + fallback, system prompt, LangGraph graph, chat()/resume()
cli.py                  terminal chat (--verbose prints every tool call and result)
api.py                  FastAPI server: /chat, /chat/resume, /chat/{id}, /assets, /tables, /health, /docs
ui.py                   Streamlit UI: chat with saved history, beside live tables of the database
.streamlit/             UI theme, and a template for the deployed app's secrets
live_tables.py          finds what changed between two /tables snapshots (used by ui.py)
eval.py                 runs 16 scenarios on the real model and scores tool choice
tests/                  81 pytest tests with a scripted fake LLM (graph, API, fallback, live tables, access control)
diagrams/               Mermaid sources and PNGs for the architecture, graph, confirm flow and ER diagram
requirements.txt        pinned versions
.env.example            settings template without secrets (copy to .env)
chat_history.db         local SQLite storing UI conversation history (auto-created, gitignored)
```

---

## Edge cases handled

| Situation | Behaviour |
|---|---|
| Unknown asset code | "No asset found with code AST9999"; nothing invented |
| Messy input (`ast 1002`, `notebook`, `Bengaluru`) | Cleaned up in the tool |
| Unassigned asset + "who is the manager?" | Stops after step 1 and explains |
| "it" with no earlier context | Asks which asset |
| No search match | Says so and suggests other cities or categories, taken from real data |
| Duplicate name ("Rahul") | Lists both people and asks which one |
| Missing details ("Add a new monitor") | Asks for name and city; never guesses |
| Duplicate code, retired asset, wrong current holder | Refused by the pre-check, so no confirmation is shown |
| Data changed while the user was deciding | The write re-checks and refuses |
| User declines | "Nothing was changed" |
| Off-topic question | Polite redirect |
| Agent loops | Stopped after 10 graph steps, and the conversation stays usable |
| Groq rate limit | Falls back to OmniRoute if configured, otherwise waits and retries |

---

## Testing and evaluation

### Unit tests (81)

These use a scripted fake LLM, so they need no API key, cost nothing and give the same result every run.

```powershell
pytest tests -q
```

They cover:

- every path through the graph: read, multi-step, approve, cancel, pre-check refusals, a change made while the user is deciding, the loop limit, memory per thread, message trimming
- the API endpoints and their error codes (including `GET /chat/{id}`, `GET /assets` and `GET /tables`)
- the rate-limit fallback
- change detection for the live tables
- access control: token on every data endpoint, sign-in before any data loads, private chats, refusing to run unprotected

### Evaluation on the real model (16 scenarios)

```powershell
python eval.py --pause 10
```

LLM wording differs between runs, so `eval.py` doesn't compare text. It checks:

- which tools were called, and in what order
- whether a confirmation appeared
- what changed in the database
- a few key facts in the reply

Options: `--only F3 E2` runs selected cases, and `--model <name>` compares another model.

**Result with `openai/gpt-oss-120b` on Groq: 16/16 passed.**

The eval earned its place. In an early run with a smaller model, the agent answered "Add AST1025" by claiming, with no tool call, that the code was already taken by Priya Sharma. None of that was true. A system-prompt rule fixed it ("only a tool result can tell you what is in the data; calling the tool is always safe"), and the eval confirmed the fix.

---

## Known limitations

**Persistence**

- **Asset data resets on restart.** The SQLite asset DB lives in memory by default; set `ASSETS_DB=<file>` to persist it. Chat history (UI only) is always saved to `chat_history.db`.
- **Agent memory resets on restart.** LangGraph's `InMemorySaver` checkpointer is lost when the API process stops. For production use a database-backed checkpointer.
- **Single API process.** A paused confirmation lives in that server's memory, so `/chat` and `/chat/resume` must reach the same process.

**Security**

- **One shared password, no user accounts or roles.** Anyone who signs in can approve changes, and the history does not record who did. A real deployment needs per-user login and permissions on `/chat/resume`.

**Model and provider**

- **Groq free-tier rate limit.** The free tier has a daily token cap. If you hit it, the models in `GROQ_FALLBACK_MODELS` take over (then OmniRoute, if configured); for more, switch to a Groq paid plan. `openai/gpt-oss-20b` is a smaller alternative if the 120b model exhausts your quota faster.
- **The OmniRoute fallback** is unit-tested with a simulated rate limit. A live check confirmed that `free-chat` makes correct tool calls (it was served by `openai/gpt-oss-120b`). The combo can route to different models, though, so answers may vary in style after a switch.

**Behaviour**

- **Partial name matching.** It finds every employee whose name contains the text, so a short fragment can match several people; the agent then asks which one.
