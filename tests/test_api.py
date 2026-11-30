"""API tests: real FastAPI app + real tools + in-memory DB, with a scripted fake LLM."""

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import agent
import api
import db


def call(name, args, id="call_1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id}])


@pytest.fixture
def client_with():
    """client_with(*replies) -> a TestClient whose 'LLM' returns those replies in order."""
    def make(*replies):
        api.app.state.graph = agent.build_graph(GenericFakeChatModel(messages=iter(replies)))
        return TestClient(api.app)
    yield make
    api.app.state.graph = None


def test_chat_read_returns_reply_thread_and_tool_steps(client_with):
    c = client_with(call("get_asset", {"asset_code": "AST1002"}), AIMessage("3rd Floor, Bangalore."))
    r = c.post("/chat", json={"message": "Where is AST1002?"})

    assert r.status_code == 200
    body = r.json()
    assert body["reply"] == "3rd Floor, Bangalore."
    assert body["pending_actions"] is None
    assert body["thread_id"]                                    # a new ID was generated
    assert body["tool_steps"][0]["tool"] == "get_asset"
    assert "Ravi Kumar" in body["tool_steps"][0]["result"]


def test_thread_id_keeps_context(client_with):
    c = client_with(AIMessage("first"), AIMessage("second"))
    tid = c.post("/chat", json={"message": "hi"}).json()["thread_id"]
    c.post("/chat", json={"message": "again", "thread_id": tid})

    assert [m.content for m in agent.messages_of(api.app.state.graph, tid)] == ["hi", "first", "again", "second"]


TRANSFER = call("transfer_asset", {"asset_code": "AST1002", "from_employee": "Ravi", "to_employee": "Priya"})


def test_change_needs_resume_and_approve(client_with):
    c = client_with(TRANSFER, AIMessage("Done."))
    first = c.post("/chat", json={"message": "Move AST1002 from Ravi to Priya"}).json()

    assert first["reply"] is None
    assert first["pending_actions"] == ["Transfer AST1002 (Lenovo ThinkPad T14) from Ravi Kumar (EMP005) to Priya Sharma (EMP006)"]
    assert first["tool_steps"][0]["result"] is None             # not run yet
    assert db.get_asset("AST1002")["assigned_to"] == "EMP005"

    done = c.post("/chat/resume", json={"thread_id": first["thread_id"], "approve": True}).json()
    assert done["reply"] == "Done."
    assert done["tool_steps"] == []                             # the call was listed in the first response
    assert db.get_asset("AST1002")["assigned_to"] == "EMP006"


def test_resume_reject_changes_nothing(client_with):
    c = client_with(TRANSFER, AIMessage("Cancelled."))
    tid = c.post("/chat", json={"message": "Move AST1002 from Ravi to Priya"}).json()["thread_id"]
    r = c.post("/chat/resume", json={"thread_id": tid, "approve": False})

    assert r.json()["reply"] == "Cancelled."
    assert db.get_asset("AST1002")["assigned_to"] == "EMP005"


def test_resume_without_pending_is_409(client_with):
    c = client_with(AIMessage("hi"))
    tid = c.post("/chat", json={"message": "hi"}).json()["thread_id"]
    r = c.post("/chat/resume", json={"thread_id": tid, "approve": True})
    assert r.status_code == 409


def test_empty_message_is_422(client_with):
    c = client_with()
    assert c.post("/chat", json={"message": ""}).status_code == 422


def test_model_failure_is_502(client_with):
    c = client_with()                                           # no replies left -> the fake LLM raises
    r = c.post("/chat", json={"message": "hello"})
    assert r.status_code == 502 and "Something went wrong" in r.json()["detail"]


def test_health(client_with):
    body = client_with().get("/health").json()
    assert body["status"] == "ok" and body["data"]["assets"] == 24


def test_get_chat_returns_saved_messages_and_tool_results(client_with):
    c = client_with(TRANSFER, AIMessage("Done."))
    first = c.post("/chat", json={"message": "Move AST1002 from Ravi to Priya"}).json()
    tid = first["thread_id"]
    c.post("/chat/resume", json={"thread_id": tid, "approve": True})

    saved = c.get(f"/chat/{tid}")
    assert saved.status_code == 200
    body = saved.json()
    assert [m["role"] for m in body["messages"]] == ["user", "assistant"]
    assert body["pending_actions"] is None
    assert body["tool_steps"][0]["result"].startswith("Transferred AST1002")


def test_get_chat_unknown_thread_is_404(client_with):
    assert client_with().get("/chat/does-not-exist").status_code == 404


def test_list_assets_with_filters(client_with):
    body = client_with().get("/assets", params={"category": "laptop", "city": "Bangalore", "status": "available"}).json()
    assert len(body["assets"]) == 2
    assert {a["asset_code"] for a in body["assets"]} == {"AST1003", "AST1004"}
    assert "Bangalore" in body["cities"]


def test_tables_shows_a_change_only_after_approval(client_with):
    c = client_with(TRANSFER, AIMessage("Done."))
    asset = lambda t: next(a for a in t["assets"] if a["asset_code"] == "AST1002")

    before = c.get("/tables").json()
    assert {k: len(v) for k, v in before.items()} == {"assets": 24, "employees": 12, "transfer_history": 3}

    tid = c.post("/chat", json={"message": "Move AST1002 from Ravi to Priya"}).json()["thread_id"]
    assert c.get("/tables").json() == before                    # waiting for approval: nothing moved

    c.post("/chat/resume", json={"thread_id": tid, "approve": True})
    after = c.get("/tables").json()
    assert asset(after)["assigned_to_name"] == "Priya Sharma"
    newest = after["transfer_history"][0]                       # newest first
    assert (newest["asset_code"], newest["from_name"], newest["to_name"]) == ("AST1002", "Ravi Kumar", "Priya Sharma")


def test_tables_history_from_stock_has_no_from_name(client_with):
    history = client_with().get("/tables").json()["transfer_history"]
    first = next(h for h in history if h["asset_code"] == "AST1002")
    assert first["from_employee_id"] is None and first["from_name"] is None and first["to_name"] == "Ravi Kumar"
