"""One chat question as a LangGraph, with a sequential fallback.

The graph is refuse, then route, then answer. Those nodes call the same
helpers the chat path already used. The JSON trace remains what SSH prints.
When LANGSMITH_API_KEY or LANGCHAIN_API_KEY is set, LangGraph also sends the
run to LangSmith. The key never goes into the trace file.
"""
import os
import time
from typing import TypedDict


class ChatState(TypedDict, total=False):
    """One key per channel so a node can update `stopped` and keep the question.

    StateGraph(dict) stores the whole dict in a single channel. Each node
    return then replaces the state, and the typed question never reaches search.
    """

    query: str
    history: list
    stopped: bool
    chosen_tool: str
    payload: dict


def configure_langsmith() -> tuple[bool, str]:
    """Turn on LangSmith export. No key means the graph still runs locally."""
    key = (os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY") or "").strip()
    project = (os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or "medical-rag").strip()
    if not key:
        return False, ""
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = key
    os.environ["LANGCHAIN_PROJECT"] = project
    endpoint = (os.getenv("LANGSMITH_ENDPOINT") or os.getenv("LANGCHAIN_ENDPOINT") or "").strip()
    if endpoint:
        os.environ["LANGCHAIN_ENDPOINT"] = endpoint
    return True, project


def graph_runtime() -> str:
    try:
        import langgraph  # noqa: F401
    except ImportError:
        return "sequential"
    return "langgraph"


def run_chat_graph(bot, query: str, history, trace) -> dict:
    """Answer one question. LangGraph when it is installed, otherwise the same three steps."""
    enabled, project = configure_langsmith()
    trace.langsmith = "on" if enabled else "off"
    trace.langsmith_project = project
    compiled = _compile(bot)
    if compiled is None:
        trace.graph_runtime = "sequential"
        return _run_steps(bot, query, history)
    trace.graph_runtime = "langgraph"
    result = compiled.invoke(
        {"query": query, "history": list(history or []), "stopped": False, "chosen_tool": "", "payload": {}},
        config={
            "run_name": "medical-rag-chat",
            "tags": ["medical-rag"],
            "metadata": {
                "trace_id": trace.id,
                "session_id": trace.session_id,
                "doc_id": trace.doc_id,
            },
        },
    )
    payload = result.get("payload") if isinstance(result, dict) else None
    if not isinstance(payload, dict) or "answer" not in payload:
        raise RuntimeError("The chat graph finished without an answer.")
    return payload


def _run_steps(bot, query: str, history) -> dict:
    payload = step_refuse(bot, query)
    if payload is not None:
        return payload
    chosen_tool, payload = step_route(bot, query)
    if payload is not None:
        return payload
    return step_answer(bot, query, history, chosen_tool)


def _compile(bot):
    try:
        from langgraph.graph import END, StateGraph
    except ImportError:
        return None
    try:
        from langgraph.graph import START
    except ImportError:
        START = None

    def refuse_node(state):
        payload = step_refuse(bot, state.get("query") or "")
        if payload is not None:
            return {"stopped": True, "payload": payload}
        return {"stopped": False}

    def route_node(state):
        chosen_tool, payload = step_route(bot, state.get("query") or "")
        if payload is not None:
            return {"stopped": True, "chosen_tool": chosen_tool, "payload": payload}
        return {"stopped": False, "chosen_tool": chosen_tool}

    def answer_node(state):
        payload = step_answer(
            bot,
            state.get("query") or "",
            state.get("history") or [],
            state.get("chosen_tool") or "",
        )
        return {"stopped": True, "payload": payload}

    builder = StateGraph(ChatState)
    builder.add_node("refuse", refuse_node)
    builder.add_node("route", route_node)
    builder.add_node("answer", answer_node)
    if START is None:
        builder.set_entry_point("refuse")
    else:
        builder.add_edge(START, "refuse")
    builder.add_conditional_edges(
        "refuse",
        lambda state: "end" if state.get("stopped") else "route",
        {"route": "route", "end": END},
    )
    builder.add_conditional_edges(
        "route",
        lambda state: "end" if state.get("stopped") else "answer",
        {"answer": "answer", "end": END},
    )
    builder.add_edge("answer", END)
    return builder.compile()


def _timed(name: str, detail: str, started: float) -> None:
    from observability import record_graph_node
    record_graph_node(name, detail, (time.perf_counter() - started) * 1000)


def step_refuse(bot, query: str):
    """Stop before retrieval when the input guardrail matches. None means continue."""
    from guardrails import refused_user_input
    from observability import record_answer, set_route

    started = time.perf_counter()
    refusal = refused_user_input(query)
    if not refusal:
        _timed("refuse", "passed", started)
        return None
    print("Guardrail: input refused before retrieval.")
    trace = _trace()
    trace.input_refused = True
    set_route("input_refused")
    record_answer(refusal)
    _timed("refuse", "input_refused", started)
    return {"answer": refusal, "citations": [], "quote_checks": [], "input_refused": True}


def step_route(bot, query: str):
    """Pick the tool. A refusal payload means the question never reaches retrieval."""
    from guardrails import INPUT_REFUSAL
    from observability import record_answer, set_route, stage

    started = time.perf_counter()
    with stage("route"):
        chosen_tool = bot._direct_route(query)
    print(f"INTENT: Direct Router chose tool: {chosen_tool}")
    set_route(chosen_tool)
    if chosen_tool == "out_of_scope":
        print("Guardrail: question is outside the loaded paper. Retrieval skipped.")
        trace = _trace()
        trace.input_refused = True
        record_answer(INPUT_REFUSAL)
        _timed("route", "out_of_scope", started)
        return chosen_tool, {"answer": INPUT_REFUSAL, "citations": [], "quote_checks": [], "input_refused": True}
    _timed("route", chosen_tool, started)
    return chosen_tool, None


def step_answer(bot, query: str, history, chosen_tool: str) -> dict:
    """Load the paper if needed, run the chosen tool, then the number check."""
    from pdf_chatbot_api_format import (
        apply_citations,
        apply_claim_guardrails,
        cited_chunk_indexes,
        print_result,
    )
    from observability import record_answer, record_context, record_guardrail, stage

    started = time.perf_counter()
    trace = _trace()
    if not bot.all_documents:
        print("[SYSTEM] User returned! Reloading text chunks from Database...")
        bot._load_data_from_weaviate()
        if not bot.all_documents:
            message = "Error reloading data from database."
            trace.error = message
            record_answer(message)
            _timed("answer", "reload_failed", started)
            return {"answer": message, "citations": []}

    if not bot.all_documents:
        print("Error: No paper content loaded. Cannot answer questions.")
        message = "No documents available to process."
        trace.error = message
        record_answer(message)
        _timed("answer", "no_documents", started)
        return {"answer": message, "citations": []}

    history_parts = []
    if history:
        for turn in history:
            if turn.get("human"):
                history_parts.append(f"user: {turn['human']}")
            if turn.get("ai"):
                history_parts.append(f"assistant: {turn['ai']}")
    formatted_history = "\n".join(history_parts)

    runner = getattr(bot, bot._TASKS.get(chosen_tool, "_answer_specific_qa"))
    answer, context_docs = runner(query, formatted_history)
    quote_checks = []
    if (
        context_docs
        and isinstance(answer, str)
        and chosen_tool not in {"reference_extractor", "title_generation", "description_generation"}
    ):
        from guardrails import ground_answer, llm_quote_check_needed
        with stage("guardrail"):
            quote_checks = ground_answer(answer, context_docs)
            if llm_quote_check_needed(quote_checks):
                print("Guardrail: a number is missing from the retrieved chunks, so the quote check model will run.")
                llm_checks = bot._check_answer_quotes(answer, context_docs)
                if llm_checks:
                    quote_checks = llm_checks
            else:
                print("Guardrail: number and citation check finished in code. No extra model call.")
            answer = apply_claim_guardrails(answer, quote_checks)
    record_context(context_docs)
    record_guardrail(quote_checks)
    final_answer, final_citation_list = apply_citations(answer, context_docs)
    if context_docs:
        cited = {f"CHUNK_{index}" for index in cited_chunk_indexes(answer, len(context_docs))}
        if cited:
            final_citation_list = [item for item in final_citation_list if item.get("chunk") in cited]
    print_result(final_answer, final_citation_list)
    record_answer(final_answer)
    payload = {
        "answer": final_answer,
        "citations": final_citation_list,
        "quote_checks": quote_checks,
    }
    if isinstance(bot.evidence_card, dict):
        payload["evidence_card"] = bot.evidence_card
    _timed("answer", chosen_tool or "answer", started)
    return payload


def _trace():
    from observability import current
    trace = current()
    if trace is None:
        raise RuntimeError("A chat graph step ran without an open trace.")
    return trace
