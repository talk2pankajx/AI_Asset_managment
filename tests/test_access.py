"""Access control: the API token, the UI password, and refusing to run unprotected when deployed."""

import os
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import agent
import api
import db

UI_FILE = str(Path(__file__).parent.parent / "ui.py")


@pytest.fixture
def client():
    api.app.state.graph = agent.build_graph(GenericFakeChatModel(messages=iter([AIMessage("hello")])))
    yield TestClient(api.app)
    api.app.state.graph = None


ENDPOINTS = [("POST", "/chat", {"message": "hi"}), ("POST", "/chat/resume", {"thread_id": "t", "approve": True}),
             ("GET", "/chat/t", None), ("GET", "/assets", None), ("GET", "/tables", None)]


# --- API ------------------------------------------------------------------------------

@pytest.mark.parametrize("method,path,body", ENDPOINTS)
@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic secret"}])
def test_token_is_required_on_every_data_endpoint(client, monkeypatch, method, path, body, headers):
    monkeypatch.setenv("API_TOKEN", "secret")
    assert client.request(method, path, json=body, headers=headers).status_code == 401


def test_only_health_and_docs_are_open(client):
    """A new endpoint must be added to ENDPOINTS (and so to the token check) or listed here."""
    open_paths = {"/health"}
    assert set(client.get("/openapi.json").json()["paths"]) - open_paths == {
        "/chat", "/chat/resume", "/chat/{thread_id}", "/assets", "/tables"}


def test_right_token_works(client, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret")
    r = client.post("/chat", json={"message": "hi"}, headers={"Authorization": "Bearer secret"})
    assert r.status_code == 200 and r.json()["reply"] == "hello"


def test_health_stays_open_for_the_hosts_check(client, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret")
    assert client.get("/health").status_code == 200


def test_deployed_api_refuses_to_start_without_a_token(client, monkeypatch):
    monkeypatch.setenv("DEPLOYED", "1")
    with pytest.raises(RuntimeError, match="API_TOKEN"):
        with client:
            pass


def test_very_long_message_is_rejected(client):
    assert client.post("/chat", json={"message": "x" * 2001}).status_code == 422


# --- UI -------------------------------------------------------------------------------

class FakeResponse:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


@pytest.fixture
def local_visitor(monkeypatch):
    """AppTest fakes the visitor's address with a mock; make it what a local browser reports."""
    from streamlit.runtime.context import ContextProxy
    monkeypatch.setattr(ContextProxy, "ip_address", property(lambda self: None))


@pytest.fixture
def calls(monkeypatch, tmp_path, local_visitor):
    """Replace the API with canned answers and record what the UI asks for."""
    seen = []

    def fake_get(url, headers=None, **kwargs):
        seen.append((url, headers))
        return FakeResponse(db.all_tables() if url.endswith("/tables") else {"provider": "groq", "model": "test"})

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setenv("CHAT_HISTORY_DB", str(tmp_path / "chats.sqlite"))
    return seen


def open_ui():
    return AppTest.from_file(UI_FILE, default_timeout=30).run()


def test_local_ui_opens_without_a_password(calls):
    at = open_ui()
    assert not at.exception and any(url.endswith("/tables") for url, _ in calls)


def test_password_blocks_the_page_and_every_api_call(calls, monkeypatch):
    monkeypatch.setenv("UI_PASSWORD", "open-sesame")
    at = open_ui()
    assert calls == [] and len(at.dataframe) == 0

    at.text_input[0].input("wrong")
    at.button[0].click().run()
    assert calls == [] and "isn't right" in at.error[0].value

    at.text_input[0].input("open-sesame")
    at.button[0].click().run()
    assert not at.exception and at.title[0].value == "What do you need?"


def test_ui_sends_the_token(calls, monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret")
    open_ui()
    assert calls and all(headers == {"Authorization": "Bearer secret"} for _, headers in calls)


def test_deployed_ui_refuses_to_open_without_a_password(calls, monkeypatch):
    monkeypatch.setenv("DEPLOYED", "1")
    at = open_ui()
    assert calls == [] and "UI_PASSWORD" in at.error[0].value


def test_visitors_do_not_see_each_others_chats(calls, monkeypatch, tmp_path):
    monkeypatch.setenv("UI_PASSWORD", "pw")
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(
        {"thread_id": "t1", "reply": "ok", "pending_actions": None, "tool_steps": []}))

    def visitor():
        at = open_ui()
        at.text_input[0].input("pw")
        return at.button[0].click().run()

    first = visitor()
    first.chat_input[0].set_value("a private question").run()
    second = visitor()

    assert [c["title"] for c in first.session_state["own_chats"].values()] == ["a private question"]
    assert second.session_state["history"] == [] and second.session_state["own_chats"] == {}
    assert not (tmp_path / "chats.sqlite").exists()            # nothing written to a shared file


def test_visitor_from_another_computer_needs_a_password(calls, monkeypatch):
    from streamlit.runtime.context import ContextProxy
    monkeypatch.setattr(ContextProxy, "ip_address", property(lambda self: "203.0.113.9"))
    at = open_ui()
    assert calls == [] and "UI_PASSWORD" in at.error[0].value


# --- one process (Streamlit Community Cloud) --------------------------------------------

@pytest.fixture
def embedded(monkeypatch, tmp_path, local_visitor):
    """The real UI starting the real API in this process; only the LLM is fake."""
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.setenv("EMBED_API", "1")
    monkeypatch.setenv("DEPLOYED", "1")
    monkeypatch.setenv("UI_PASSWORD", "pw")
    monkeypatch.setenv("CHAT_HISTORY_DB", str(tmp_path / "chats.sqlite"))
    yield
    api.app.state.graph = None
    st.cache_resource.clear()


def test_embedded_api_serves_the_ui_and_stays_protected(embedded, monkeypatch):
    api.app.state.graph = agent.build_graph(GenericFakeChatModel(messages=iter([AIMessage("hello")])))
    real_get, urls = requests.get, []
    monkeypatch.setattr(requests, "get", lambda url, **kw: (urls.append(url), real_get(url, **kw))[1])

    at = open_ui()
    assert urls == []                                          # nothing starts or loads before sign-in
    at.text_input[0].input("pw")
    at.button[0].click().run()

    assert not at.exception and not at.error
    at.toggle(key="show_register").set_value(True).run()
    assert len(at.dataframe[0].value) == 24                    # real data through the real API
    tables = next(u for u in urls if u.endswith("/tables"))
    token = os.environ["API_TOKEN"]
    assert tables.startswith("http://127.0.0.1:") and len(token) >= 32
    assert real_get(tables, timeout=5).status_code == 401      # private even on this machine
    assert real_get(tables, headers={"Authorization": f"Bearer {token}"}, timeout=5).status_code == 200


def test_one_process_mode_never_opens_without_a_password(embedded, monkeypatch):
    """Even if DEPLOYED was forgotten and the visitor looks local (a host's proxy can do that)."""
    monkeypatch.setenv("UI_PASSWORD", "")
    monkeypatch.setenv("DEPLOYED", "")
    at = open_ui()
    assert "UI_PASSWORD" in at.error[0].value and len(at.dataframe) == 0 and os.environ["API_TOKEN"] == ""


def test_embedded_api_explains_a_missing_key(embedded, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    api.app.state.graph = None
    at = open_ui()
    at.text_input[0].input("pw")
    at.button[0].click().run()
    assert "did not start" in at.error[0].value and len(at.dataframe) == 0
