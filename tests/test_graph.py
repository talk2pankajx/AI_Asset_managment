"""Graph tests with a scripted fake LLM: every path, no API calls, fully repeatable.

The fake LLM simply returns the next AIMessage from a list, so each test decides
exactly which tool calls "the model" makes, and checks what the graph does with them.
"""

import itertools

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import agent
import db


def call(name, args, id="call_1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id}])


def graph_with(*replies):
    return agent.build_graph(GenericFakeChatModel(messages=iter(replies)))


def history(graph, thread="t1"):
    return graph.get_state(agent._config(thread)).values["messages"]


# --- router (pure function) -------------------------------------------------

def test_router_picks_end_tools_or_confirm():
    state = lambda msg: {"messages": [msg]}
    assert agent.route_after_agent(state(AIMessage("hi"))) == agent.END
    assert agent.route_after_agent(state(call("get_asset", {"asset_code": "AST1002"}))) == "tools"
    assert agent.route_after_agent(state(call("transfer_asset", {}))) == "confirm"
    assert agent.route_after_agent(state(call("add_asset", {}))) == "confirm"


# --- read path ----------------------------------------------------------------

def test_read_question_runs_tool_without_confirmation():
    g = graph_with(call("get_asset", {"asset_code": "ast 1002"}), AIMessage("It is on the 3rd Floor."))
    out = agent.chat(g, "t1", "Where is AST1002?")

    assert out == {"reply": "It is on the 3rd Floor.", "pending_actions": None}
    kinds = [type(m) for m in history(g)]
    assert kinds == [HumanMessage, AIMessage, ToolMessage, AIMessage]
    assert "3rd Floor, Bangalore" in history(g)[2].content   # the real tool ran on the real DB


def test_multi_step_chains_two_tools():
    g = graph_with(call("get_asset", {"asset_code": "AST1002"}, "c1"),
                   call("get_employee", {"employee": "EMP005"}, "c2"),
                   AIMessage("Ravi Kumar; manager Sneha Iyer."))
    out = agent.chat(g, "t1", "Who uses AST1002 and who is their manager?")
    tool_results = [m.content for m in history(g) if isinstance(m, ToolMessage)]

    assert out["reply"] == "Ravi Kumar; manager Sneha Iyer."
    assert "Ravi Kumar" in tool_results[0] and "Sneha Iyer" in tool_results[1]


# --- write path: confirm ------------------------------------------------------

TRANSFER = call("transfer_asset", {"asset_code": "AST1002", "from_employee": "Ravi", "to_employee": "Priya"})


def test_write_pauses_and_changes_nothing_until_confirmed():
    g = graph_with(TRANSFER, AIMessage("Done."))
    out = agent.chat(g, "t1", "Move AST1002 from Ravi to Priya")

    assert out["reply"] is None
    assert out["pending_actions"] == ["Transfer AST1002 (Lenovo ThinkPad T14) from Ravi Kumar (EMP005) to Priya Sharma (EMP006)"]
    assert db.get_asset("AST1002")["assigned_to"] == "EMP005"     # still Ravi's


def test_confirm_yes_runs_the_write():
    g = graph_with(TRANSFER, AIMessage("Done, it is with Priya now."))
    agent.chat(g, "t1", "Move AST1002 from Ravi to Priya")
    out = agent.resume(g, "t1", approve=True)

    assert out == {"reply": "Done, it is with Priya now.", "pending_actions": None}
    assert db.get_asset("AST1002")["assigned_to"] == "EMP006"     # Priya
    assert history(g)[2].content.startswith("Transferred AST1002 from Ravi Kumar")


def test_confirm_no_cancels_and_answers_every_tool_call():
    g = graph_with(TRANSFER, AIMessage("OK, nothing changed."))
    agent.chat(g, "t1", "Move AST1002 from Ravi to Priya")
    out = agent.resume(g, "t1", approve=False)

    assert out["reply"] == "OK, nothing changed."
    assert db.get_asset("AST1002")["assigned_to"] == "EMP005"
    tool_msg = history(g)[2]
    assert isinstance(tool_msg, ToolMessage) and tool_msg.tool_call_id == "call_1"
    assert tool_msg.content.startswith("CANCELLED")


def test_new_message_while_waiting_counts_as_no():
    g = graph_with(TRANSFER, AIMessage("Sure, what next?"))
    agent.chat(g, "t1", "Move AST1002 from Ravi to Priya")
    out = agent.chat(g, "t1", "Actually, never mind")

    assert out["reply"] == "Sure, what next?"
    assert db.get_asset("AST1002")["assigned_to"] == "EMP005"
    assert any(isinstance(m, ToolMessage) and m.content.startswith("CANCELLED") for m in history(g))


def test_resume_without_pending_action():
    g = graph_with(AIMessage("Hello"))
    agent.chat(g, "t1", "hi")
    assert agent.resume(g, "t1", approve=True)["reply"] == "There is no pending action to confirm."


# --- loops and memory ---------------------------------------------------------

def test_endless_tool_calls_hit_the_limit_and_thread_stays_usable():
    looping = (call("get_asset", {"asset_code": "AST1002"}, f"c{i}") for i in itertools.count())
    g = agent.build_graph(GenericFakeChatModel(messages=looping))
    out = agent.chat(g, "t1", "Where is AST1002?")

    assert out["reply"] == agent.LOOP_MESSAGE
    msgs = history(g)
    asked = {tc["id"] for m in msgs if isinstance(m, AIMessage) for tc in m.tool_calls}
    answered = {m.tool_call_id for m in msgs if isinstance(m, ToolMessage)}
    assert asked == answered                     # no dangling tool calls left behind


def test_threads_keep_separate_memory():
    g = graph_with(AIMessage("a1"), AIMessage("b1"), AIMessage("a2"))
    agent.chat(g, "alice", "first")
    agent.chat(g, "bob", "other")
    agent.chat(g, "alice", "second")

    alice = [m.content for m in history(g, "alice")]
    assert alice == ["first", "a1", "second", "a2"]
    assert [m.content for m in history(g, "bob")] == ["other", "b1"]


def test_only_recent_messages_are_sent_to_the_llm():
    sent = []

    class RecordingFake(GenericFakeChatModel):
        def invoke(self, messages, *a, **k):
            sent.append(messages)
            return super().invoke(messages, *a, **k)

    g = agent.build_graph(RecordingFake(messages=iter([AIMessage(f"r{i}") for i in range(15)])))
    for i in range(15):
        agent.chat(g, "t1", f"q{i}")

    assert len(history(g)) == 30                          # the checkpoint keeps everything
    assert len(sent[-1]) == 1 + agent.MAX_HISTORY - 1     # system + last 19 (starts on a human)
    assert sent[-1][1].content == "q5"


# --- pre-check: never ask the user to approve something that will be refused ---

def _assert_refused_without_asking(g, expected_prefix):
    out = agent.chat(g, "t1", "do it")
    assert out["pending_actions"] is None                 # no confirmation was shown
    assert out["reply"] == "Explained."
    tool_msg = history(g)[2]
    assert isinstance(tool_msg, ToolMessage) and tool_msg.content.startswith(expected_prefix)
    assert db.table_counts()["transfer_history"] == 3     # nothing changed


def test_precheck_wrong_holder_skips_confirmation():
    db.transfer_asset("AST1002", "EMP006")                # someone else already moved it to Priya
    g = graph_with(TRANSFER, AIMessage("Explained."))
    out = agent.chat(g, "t1", "Move AST1002 from Ravi to Priya")
    assert out["pending_actions"] is None
    assert "held by Priya Sharma (EMP006), not EMP005" in history(g)[2].content


def test_precheck_retired_asset_skips_confirmation():
    g = graph_with(call("transfer_asset", {"asset_code": "AST1014", "to_employee": "Divya"}), AIMessage("Explained."))
    _assert_refused_without_asking(g, "ERROR: AST1014 is Retired")


def test_precheck_ambiguous_name_skips_confirmation():
    g = graph_with(call("transfer_asset", {"asset_code": "AST1003", "to_employee": "Rahul"}), AIMessage("Explained."))
    _assert_refused_without_asking(g, "MULTIPLE_MATCHES")


def test_precheck_duplicate_code_skips_confirmation():
    g = graph_with(call("add_asset", {"asset_name": "X", "category": "Laptop", "city": "Pune", "asset_code": "AST1002"}),
                   AIMessage("Explained."))
    _assert_refused_without_asking(g, "ERROR: Asset code AST1002 already exists")


def test_precheck_bad_arguments_from_model():
    g = graph_with(call("transfer_asset", {"asset_code": "AST1002"}), AIMessage("Explained."))  # no to_employee
    _assert_refused_without_asking(g, "INVALID_INPUT: bad arguments")


def test_add_confirmation_shows_the_generated_code():
    g = graph_with(call("add_asset", {"asset_name": "Dell Latitude", "category": "notebook", "city": "pune"}),
                   AIMessage("Added."))
    out = agent.chat(g, "t1", "Add a Dell laptop in Pune")
    assert out["pending_actions"][0].startswith("Add Laptop 'Dell Latitude' as AST1025 (next free code) in Pune, available")


def test_change_after_confirmation_is_still_caught():
    g = graph_with(TRANSFER, AIMessage("Explained."))
    agent.chat(g, "t1", "Move AST1002 from Ravi to Priya")    # pre-check passes, waiting for yes
    db.transfer_asset("AST1002", "EMP007")                    # meanwhile someone moves it to Rahul Verma
    out = agent.resume(g, "t1", approve=True)

    assert out["reply"] == "Explained."
    assert db.get_asset("AST1002")["assigned_to"] == "EMP007"  # the approved transfer did NOT override it
