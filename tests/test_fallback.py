"""Fallback: when the main model is rate-limited, the backup model answers instead."""

import groq
import httpx
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableWithFallbacks

import agent
import db


class FailingModel(GenericFakeChatModel):
    """Stands in for Groq: always raises the given error."""
    error: Exception

    def _generate(self, *args, **kwargs):
        raise self.error


def groq_error(cls, status):
    response = httpx.Response(status, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))
    return cls("limit reached", response=response, body=None)


def graph_with_fallback(main_error, backup_replies):
    main = FailingModel(messages=iter([]), error=main_error)
    backup = GenericFakeChatModel(messages=iter(backup_replies))
    llm = main.with_fallbacks([backup], exceptions_to_handle=agent._fallback_errors())
    return agent.build_graph(llm)


def test_rate_limit_switches_to_backup():
    g = graph_with_fallback(groq_error(groq.RateLimitError, 429), [AIMessage("answer from the backup")])
    assert agent.chat(g, "t1", "hi")["reply"] == "answer from the backup"


def test_backup_also_handles_tool_calls():
    tool_call = AIMessage(content="", tool_calls=[{"name": "get_asset", "args": {"asset_code": "AST1002"}, "id": "c1"}])
    g = graph_with_fallback(groq_error(groq.RateLimitError, 429), [tool_call, AIMessage("3rd Floor")])
    out = agent.chat(g, "t1", "Where is AST1002?")
    assert out["reply"] == "3rd Floor"
    assert agent.tool_steps(agent.messages_of(g, "t1"))[0]["tool"] == "get_asset"


def test_server_error_switches_to_backup():
    g = graph_with_fallback(groq_error(groq.InternalServerError, 503), [AIMessage("backup")])
    assert agent.chat(g, "t1", "hi")["reply"] == "backup"


def test_bad_request_does_not_fall_back():
    """A 400 means our request is wrong; another model wouldn't fix that, so it is raised."""
    g = graph_with_fallback(groq_error(groq.BadRequestError, 400), [AIMessage("should not be used")])
    with pytest.raises(groq.BadRequestError):
        agent.chat(g, "t1", "hi")


def test_fallback_only_when_key_is_set(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    monkeypatch.setenv("OMNIROUTE_API_KEY", "")
    assert not isinstance(agent.make_llm_with_tools([]), RunnableWithFallbacks)
    assert agent.make_llm().max_retries == 2                 # no backup: wait out the limit

    monkeypatch.setenv("OMNIROUTE_API_KEY", "test-key")
    assert isinstance(agent.make_llm_with_tools([]), RunnableWithFallbacks)
    assert agent.make_llm().max_retries == 0                 # backup: switch at once


# --- several Groq models ------------------------------------------------------------

@pytest.fixture
def groq_settings(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "main")
    return monkeypatch


def chain(monkeypatch, value, omniroute=""):
    monkeypatch.setenv("GROQ_FALLBACK_MODELS", value)
    monkeypatch.setenv("OMNIROUTE_API_KEY", omniroute)
    llms = [agent.make_llm(), *agent.make_fallback_llms()]
    return [(llm.model_name, llm.max_retries) for llm in llms]


def test_groq_models_are_tried_in_order_and_only_the_last_waits(groq_settings):
    assert chain(groq_settings, "") == [("main", 2)]
    assert chain(groq_settings, "b, c") == [("main", 0), ("b", 0), ("c", 2)]
    assert chain(groq_settings, "b", omniroute="k") == [("main", 0), ("b", 0), ("free-chat", 1)]


@pytest.mark.parametrize("value", ["main", " , ", "main, main,"])
def test_settings_that_add_no_other_model_change_nothing(groq_settings, value):
    assert chain(groq_settings, value) == [("main", 2)]


def test_blanks_and_repeats_are_ignored(groq_settings):
    groq_settings.setenv("GROQ_FALLBACK_MODELS", " b ,, main, b, c")
    assert agent.groq_fallback_models() == ["b", "c"]


def test_groq_models_are_not_used_with_another_provider(groq_settings):
    groq_settings.setenv("GROQ_FALLBACK_MODELS", "b")
    groq_settings.setenv("LLM_PROVIDER", "ollama")
    assert agent.fallback_names() == []


def limited(error=None):
    return FailingModel(messages=iter([]), error=error or groq_error(groq.RateLimitError, 429))


def graph_of(first, *rest):
    return agent.build_graph(first.with_fallbacks(list(rest), exceptions_to_handle=agent._fallback_errors()))


def test_third_model_answers_when_two_are_used_up():
    third = GenericFakeChatModel(messages=iter([AIMessage("from the third")]))
    assert agent.chat(graph_of(limited(), limited(), third), "t", "hi")["reply"] == "from the third"


def test_retired_model_is_skipped():
    second = GenericFakeChatModel(messages=iter([AIMessage("ok")]))
    gone = limited(groq_error(groq.NotFoundError, 404))
    assert agent.chat(graph_of(gone, second), "t", "hi")["reply"] == "ok"


def test_all_models_used_up_is_explained():
    with pytest.raises(groq.RateLimitError) as e:
        agent.chat(graph_of(limited(), limited()), "t", "hi")
    assert "rate limit" in agent.explain_error(e.value)


def test_a_wrong_key_does_not_try_every_model():
    bad_key = limited(groq_error(groq.AuthenticationError, 401))
    with pytest.raises(groq.AuthenticationError):
        agent.chat(graph_of(bad_key, GenericFakeChatModel(messages=iter([AIMessage("no")]))), "t", "hi")


def test_a_backup_model_still_needs_approval():
    call = AIMessage(content="", tool_calls=[{"name": "transfer_asset", "id": "c1", "args": {
        "asset_code": "AST1002", "from_employee": "Ravi", "to_employee": "Priya"}}])
    g = graph_of(limited(), GenericFakeChatModel(messages=iter([call])))
    assert agent.chat(g, "t", "move it")["pending_actions"]
    assert db.get_asset("AST1002")["assigned_to"] == "EMP005"
