"""The page itself: a conversation first, with the data it is about. The API and LLM are real/fake
as in test_access: real API in the UI's process, scripted model."""

import time
from pathlib import Path

import pytest
import streamlit as st
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import agent
import api
import db

UI_FILE = str(Path(__file__).parent.parent / "ui.py")


def call(name, args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "c1"}])


@pytest.fixture
def open_assistant(monkeypatch, tmp_path):
    from streamlit.runtime.context import ContextProxy
    monkeypatch.setattr(ContextProxy, "ip_address", property(lambda self: None))
    for name, value in {"EMBED_API": "1", "UI_PASSWORD": "pw", "CHAT_HISTORY_DB": str(tmp_path / "c.sqlite")}.items():
        monkeypatch.setenv(name, value)
    st.cache_resource.clear()

    def start(*replies):
        api.app.state.graph = agent.build_graph(GenericFakeChatModel(messages=iter(replies)))
        at = AppTest.from_file(UI_FILE, default_timeout=30).run()
        at.text_input[0].input("pw")
        return at.button[0].click().run()

    yield start
    api.app.state.graph = None
    st.cache_resource.clear()


def settle(at):
    """Run the page until the background request has been answered."""
    for _ in range(40):
        if at.session_state["job"] is None:
            return at
        time.sleep(0.1)
        at.run()
    raise AssertionError("no answer")


def ask(at, text):
    return settle(at.chat_input[0].set_value(text).run())


def button(at, label):
    return next(b for b in at.button if b.label == label)


def labels(at):
    return [b.label for b in at.button]


def cards(at):
    return next((h for h in page_html(at) if 'class="cards"' in h), "")


def page_html(at):
    return [e.proto.body for e in at.get("html")]


def test_opens_as_a_conversation_without_tables(open_assistant):
    at = open_assistant()
    assert at.title[0].value == "What do you need?" and len(at.dataframe) == 0
    assert "Show details of AST1002" in labels(at)
    assert any("7 of 24 assets are free" in m.value for m in at.markdown)


def test_answer_shows_the_asset_it_is_about_and_a_next_step(open_assistant):
    at = open_assistant(call("get_asset", {"asset_code": "AST1002"}), AIMessage("Ravi Kumar has AST1002."))
    ask(at, "Who has AST1002?")
    assert not at.exception
    assert "AST1002" in cards(at) and "With Ravi Kumar" in cards(at) and "AST1003" not in cards(at)
    assert "Who is Ravi Kumar's manager?" in labels(at)


def test_does_not_suggest_what_was_just_answered(open_assistant):
    at = open_assistant(call("get_employee", {"employee": "EMP005"}), AIMessage("Ravi Kumar (AST1002) reports to Sneha Iyer."))
    ask(at, "Who manages whoever has AST1002?")
    assert "Who is Ravi Kumar's manager?" not in labels(at)
    assert "Find an available laptop in Bangalore" in labels(at)


def test_steps_are_shown_while_the_assistant_works(open_assistant, monkeypatch):
    import threading
    gate = threading.Event()
    real = agent.make_agent_node

    def slow(llm):
        node, calls = real(llm), []

        def agent_node(state):
            calls.append(1)
            if len(calls) == 2:          # after the lookup, before the answer
                gate.wait(10)
            return node(state)
        return agent_node

    monkeypatch.setattr(agent, "make_agent_node", slow)
    at = open_assistant(call("get_asset", {"asset_code": "AST1002"}), AIMessage("Done."))
    at.chat_input[0].set_value("Where is AST1002?").run()
    for _ in range(30):
        time.sleep(0.1)
        at.run()
        seen = [m.value for m in at.markdown]
        if any("Looking up AST1002" in m for m in seen):
            break
    gate.set()
    assert any("Looking up AST1002" in m for m in seen) and any("Working on it" in m for m in seen)
    assert "Show details of AST1002" not in labels(at)      # the examples are gone while it works
    settle(at)


def test_codes_that_do_not_exist_get_no_card(open_assistant):
    at = open_assistant(AIMessage("There is no AST9999."))
    ask(at, "AST9999?")
    assert not at.exception and cards(at) == ""


def test_change_is_asked_then_shown_on_the_card(open_assistant):
    at = open_assistant(call("transfer_asset", {"asset_code": "AST1002", "to_employee": "Priya"}),
                        AIMessage("AST1002 is with Priya Sharma now."))
    ask(at, "Move AST1002 to Priya")
    assert at.chat_input[0].disabled and "With Ravi Kumar" in cards(at)
    assert db.get_asset("AST1002")["assigned_to"] == "EMP005"

    settle(button(at, "Approve").click().run())
    at.run()
    assert "With Priya Sharma, was Ravi Kumar" in cards(at) and "changed" in cards(at)
    assert not at.chat_input[0].disabled


def test_cancel_leaves_the_asset_alone(open_assistant):
    at = open_assistant(call("transfer_asset", {"asset_code": "AST1002", "to_employee": "Priya"}),
                        AIMessage("Left AST1002 as it was."))
    ask(at, "Move AST1002 to Priya")
    settle(button(at, "Cancel").click().run())
    assert "With Ravi Kumar" in cards(at) and db.get_asset("AST1002")["assigned_to"] == "EMP005"


def test_asset_names_cannot_inject_markup(open_assistant):
    db.add_asset("<img src=x onerror=alert(1)>", "Laptop", "Pune", "2025-01-01")
    at = open_assistant(AIMessage("AST1025 is new."))
    ask(at, "What is new?")
    assert "&lt;img" in cards(at) and not any("<img" in h for h in page_html(at))


def test_full_register_opens_beside_the_chat(open_assistant):
    at = open_assistant()
    at.toggle(key="show_register").set_value(True).run()
    assert not at.exception and len(at.dataframe[0].value) == 24
