import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chatwithpdf" / "src"))

from rag_graph import ChatState


def test_compiled_graph_passes_the_question_into_the_answer(monkeypatch):
    pytest.importorskip("langgraph")
    import rag_graph

    seen = {}

    monkeypatch.setattr(rag_graph, "step_refuse", lambda bot, query: None)
    monkeypatch.setattr(rag_graph, "step_route", lambda bot, query: ("specific_qa", None))

    def answer(bot, query, history, chosen_tool):
        seen["query"] = query
        seen["history"] = history
        seen["tool"] = chosen_tool
        return {"answer": "The authors are listed on the title page.", "citations": []}

    monkeypatch.setattr(rag_graph, "step_answer", answer)
    compiled = rag_graph._compile(object())
    assert compiled is not None
    result = compiled.invoke(
        {
            "query": "who is the author of this pdf?",
            "history": [{"human": "what is the abstract?"}],
            "stopped": False,
            "chosen_tool": "",
            "payload": {},
        }
    )
    assert seen["query"] == "who is the author of this pdf?"
    assert seen["history"][0]["human"] == "what is the abstract?"
    assert seen["tool"] == "specific_qa"
    assert result["payload"]["answer"].startswith("The authors")


def test_later_nodes_still_see_the_typed_question():
    langgraph = pytest.importorskip("langgraph")
    from langgraph.graph import END, StateGraph

    try:
        from langgraph.graph import START
    except ImportError:
        START = None

    seen = {}

    def refuse(state):
        return {"stopped": False}

    def route(state):
        seen["query_at_route"] = state.get("query")
        return {"stopped": False, "chosen_tool": "specific_qa"}

    def answer(state):
        seen["query_at_answer"] = state.get("query")
        seen["history_at_answer"] = state.get("history")
        return {"payload": {"answer": "ok"}}

    builder = StateGraph(ChatState)
    builder.add_node("refuse", refuse)
    builder.add_node("route", route)
    builder.add_node("answer", answer)
    if START is None:
        builder.set_entry_point("refuse")
    else:
        builder.add_edge(START, "refuse")
    builder.add_edge("refuse", "route")
    builder.add_edge("route", "answer")
    builder.add_edge("answer", END)
    result = builder.compile().invoke(
        {
            "query": "who is the author of this pdf?",
            "history": [{"human": "what is the abstract?"}],
            "stopped": False,
            "chosen_tool": "",
            "payload": {},
        }
    )
    assert seen["query_at_route"] == "who is the author of this pdf?"
    assert seen["query_at_answer"] == "who is the author of this pdf?"
    assert seen["history_at_answer"][0]["human"] == "what is the abstract?"
    assert result["payload"]["answer"] == "ok"
    assert langgraph is not None
