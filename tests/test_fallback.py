"""Fallback: when the main model is rate-limited, the backup model answers instead."""

import groq
import httpx
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableWithFallbacks

import agent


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
