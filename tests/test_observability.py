import base64
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chatwithpdf" / "src"))

import observability
from observability import (
    TraceSession,
    add_index_span,
    begin_trace,
    delete_user_paper,
    estimate_cost,
    estimate_embed_cost,
    finish_index,
    list_user_papers,
    live_judge_reason,
    load_index,
    metric_names,
    note_embed_usage,
    note_gemini_usage,
    note_index,
    record_answer,
    record_index,
    remember_user_paper,
    save_feedback,
    save_trace,
    schedule_judge,
    snapshot_chunks,
    stage,
    bind_request_user,
    start_index,
    summarize_session,
    summarize_user,
    update_trace,
)


class Doc:
    def __init__(self, text, metadata=None):
        self.page_content = text
        self.metadata = metadata or {}


def test_vertex_payload_keeps_the_question_in_the_user_turn():
    from vertex_payload import apply_repair, expansion_keeps_question, repair_chat_payload, thinking_extra
    import httpx

    payload = repair_chat_payload({
        "messages": [
            {"role": "system", "content": "Answer from the chunks."},
            {"role": "user", "content": [{"type": "text", "text": "enrolment rate in the EAC arm"}]},
        ]
    })
    assert len(payload["messages"]) == 1
    assert payload["messages"][0]["role"] == "user"
    assert "Answer from the chunks." in payload["messages"][0]["content"]
    assert "enrolment rate in the EAC arm" in payload["messages"][0]["content"]
    assert thinking_extra("google/gemini-3.5-flash")["google"]["thinking_config"] == {"thinking_level": "minimal"}
    assert thinking_extra("gemini-2.5-flash")["google"]["thinking_config"] == {"thinking_budget": 0}
    assert expansion_keeps_question(
        "Please provide the medical search query you would like me to expand.",
        "what is the abstract summary of this paper?",
    ) is False
    assert expansion_keeps_question(
        "abstract summary of the trial enrolment",
        "what is the abstract summary of this paper?",
    ) is True
    request = httpx.Request(
        "POST",
        "https://example.com/chat/completions",
        json={
            "messages": [
                {"role": "system", "content": "Cite CHUNK ids."},
                {"role": "user", "content": "who enrolled"},
            ]
        },
    )
    apply_repair(request)
    sent = b"".join(request.stream)
    body = json.loads(sent.decode("utf-8"))
    assert body["messages"][0]["role"] == "user"
    assert "who enrolled" in body["messages"][0]["content"]
    assert sent == request.content
    assert request.headers["Content-Length"] == str(len(sent))


def test_metric_split_matches_the_live_and_offline_plan():
    assert metric_names(False, False) == ["faithfulness", "answer_relevancy"]
    assert metric_names(True, False) == ["faithfulness", "answer_relevancy", "context_relevance"]
    assert metric_names(True, True) == [
        "faithfulness",
        "answer_relevancy",
        "context_relevance",
        "context_precision",
        "context_recall",
    ]
    assert "context_recall" not in metric_names(True, False)
    assert metric_names(True, False, "retrieval") == ["context_relevance"]
    assert metric_names(False, False, "retrieval") == []


def test_missing_number_is_the_only_live_judge_trigger(monkeypatch):
    monkeypatch.setenv("EVAL_LIVE_JUDGE", "true")
    assert live_judge_reason([{"unsupported_numbers": ["24"]}], False) == "missing_number"
    assert live_judge_reason([{"unsupported_numbers": []}], False) == ""
    assert live_judge_reason([{"unsupported_numbers": ["24"]}], True) == ""
    monkeypatch.setenv("EVAL_LIVE_JUDGE", "false")
    assert live_judge_reason([{"unsupported_numbers": ["24"]}], False) == ""
    assert schedule_judge("a" * 32, "missing_number") is False


def test_trace_round_trip_records_chunks_and_a_vote(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))
    docs = [
        Doc("Primary endpoint was overall survival.", {"chunk_index": 3, "page_number": 4, "section_category": "Results", "rerank_score": 2.5}),
        Doc("x" * 5000, {"chunk_index": 9, "page_number": 8}),
    ]
    rows, omitted = snapshot_chunks(docs)
    assert rows[0]["rerank_score"] == 2.5
    assert rows[0]["page"] == 4
    assert len(rows[1]["text"]) == 4000
    assert omitted == 0

    with begin_trace("What was the primary endpoint?") as trace:
        trace.route = "specific_qa"
        trace.used_retrieval = True
        trace.retrieved = rows
        with stage("hybrid_search"):
            pass
        record_answer("Overall survival [CHUNK_0].")
        save_trace(trace)
        trace_id = trace.id

    saved = json.loads((tmp_path / f"{trace_id}.json").read_text(encoding="utf-8"))
    assert saved["route"] == "specific_qa"
    assert saved["answer"].startswith("Overall survival")
    assert saved["stages_ms"]["hybrid_search"] >= 0
    assert saved["feedback"] is None

    voted = save_feedback(trace_id, "down")
    assert voted["feedback"]["vote"] == "down"
    updated = update_trace(trace_id, doc_id="doc-1")
    assert updated["feedback"]["vote"] == "down"
    assert updated["doc_id"] == "doc-1"

    with pytest.raises(ValueError):
        save_feedback("../secrets", "up")


def test_save_keeps_an_existing_vote(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))
    session = TraceSession("question")
    save_trace(session)
    save_feedback(session.id, "up")
    session.answer = "rewritten on a second save"
    save_trace(session)
    kept = json.loads((tmp_path / f"{session.id}.json").read_text(encoding="utf-8"))
    assert kept["feedback"]["vote"] == "up"
    assert kept["answer"] == "rewritten on a second save"


def test_session_rolls_up_latency_cost_and_chunk_previews(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("VERTEX_INPUT_USD_PER_MILLION", "0.15")
    monkeypatch.setenv("VERTEX_OUTPUT_USD_PER_MILLION", "0.60")
    session_id = "ab" * 16
    record_index("/papers/one.pdf", 1500, 40)
    with begin_trace("Who are the authors?") as trace:
        trace.session_id = session_id
        trace.pdf_url = "/papers/one.pdf"
        trace.prompt_tokens = 1000
        trace.completion_tokens = 50
        trace.retrieved = [{
            "rank": 0,
            "page": 1,
            "section": "Front matter",
            "doc_role": "main",
            "rerank_score": 12.0,
            "text": "A Gopalan and K G Volpp wrote the paper.",
        }]
        trace.top_rerank_score = 12.0
        record_answer("A Gopalan.")
        save_trace(trace)
        save_feedback(trace.id, "up")
    report = summarize_session(session_id)
    assert report["turns"] == 1
    assert report["prompt_tokens"] == 1000
    assert report["votes"]["up"] == 1
    assert report["cost_usd"] == estimate_cost(1000, 50)
    assert report["questions"][0]["retrieval_quality"]["previews"][0]["page"] == 1
    assert report["index"]["chunk_count"] == 40
    assert estimate_cost(1_000_000, 0) == 0.15


def test_user_id_groups_sessions_across_days(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))
    first = "aa" * 16
    second = "bb" * 16
    with begin_trace("What was the endpoint?") as trace:
        trace.session_id = first
        trace.user_id = "alice.kim"
        trace.session_day = "2026-12-05"
        trace.pdf_url = "/papers/one.pdf"
        trace.doc_id = "abc123"
        trace.prompt_tokens = 100
        trace.completion_tokens = 10
        record_answer("Overall survival.")
        save_trace(trace)
    with begin_trace("What about the next paper?") as trace:
        trace.session_id = second
        trace.user_id = "alice.kim"
        trace.session_day = "2026-12-06"
        trace.pdf_url = "/papers/two.pdf"
        trace.doc_id = "def456"
        trace.prompt_tokens = 200
        trace.completion_tokens = 20
        record_answer("The hazard ratio.")
        save_trace(trace)
    report = summarize_user("alice.kim")
    assert report["sessions"] == 2
    assert report["turns"] == 2
    assert report["prompt_tokens"] == 300
    assert {item["session_day"] for item in report["by_session"]} == {"2026-12-05", "2026-12-06"}
    assert {item["doc_id"] for item in report["by_session"]} == {"abc123", "def456"}
    one = summarize_session(first)
    assert one["user_id"] == "alice.kim"
    assert one["doc_id"] == "abc123"


def test_deleting_a_paper_removes_only_that_users_sessions(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))
    monkeypatch.delenv("TRACE_DATABASE_URL", raising=False)

    kept_session = "aa" * 16
    gone_session = "bb" * 16
    with begin_trace("question on one") as trace:
        trace.session_id = gone_session
        trace.user_id = "alice.kim"
        trace.pdf_url = "/papers/one.pdf"
        trace.doc_id = "abc123"
        record_answer("one")
        save_trace(trace)
        gone_trace = trace.id
    with begin_trace("question on two") as trace:
        trace.session_id = kept_session
        trace.user_id = "alice.kim"
        trace.pdf_url = "/papers/two.pdf"
        trace.doc_id = "def456"
        record_answer("two")
        save_trace(trace)
        kept_trace = trace.id
    remember_user_paper("alice.kim", "/papers/one.pdf", name="one.pdf", doc_id="abc123")
    remember_user_paper("alice.kim", "/papers/two.pdf", name="two.pdf", doc_id="def456")
    assert {item["name"] for item in list_user_papers("alice.kim")["papers"]} == {"one.pdf", "two.pdf"}

    deleted = delete_user_paper("alice.kim", "/papers/one.pdf")
    assert deleted["sessions_deleted"] == 1
    assert deleted["traces_deleted"] == 1
    assert not (tmp_path / f"{gone_trace}.json").is_file()
    assert not (tmp_path / "sessions" / f"{gone_session}.json").is_file()
    assert (tmp_path / f"{kept_trace}.json").is_file()
    report = summarize_user("alice.kim")
    assert report["sessions"] == 1
    assert report["by_session"][0]["doc_id"] == "def456"
    assert [item["doc_id"] for item in list_user_papers("alice.kim")["papers"]] == ["def456"]

    with pytest.raises(FileNotFoundError):
        delete_user_paper("alice.kim", "/papers/missing.pdf")


def test_ingest_records_hash_latency_and_vertex_cost(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("VERTEX_INPUT_USD_PER_MILLION", "1.50")
    monkeypatch.setenv("VERTEX_OUTPUT_USD_PER_MILLION", "9.00")
    monkeypatch.setenv("VERTEX_EMBED_USD_PER_MILLION_CHARS", "0.025")
    bind_request_user("alice.kim")
    start_index("/uploads/paper.pdf")
    note_index(
        content_hash="abc123",
        cache_hit=False,
        parser="docling",
        chunk_count=22,
        element_count=80,
        figures_sent=2,
        figures_kept=1,
    )
    add_index_span("parse", 1200)
    note_gemini_usage(1000, 100)
    note_embed_usage(1_000_000, 200, "RETRIEVAL_DOCUMENT")
    note_embed_usage(500, 10, "RETRIEVAL_QUERY")
    payload = finish_index()
    assert payload["content_hash"] == "abc123"
    assert payload["user_id"] == "alice.kim"
    assert payload["cache_hit"] is False
    assert payload["embed_chars"] == 1_000_000
    assert payload["embed_tokens"] == 200
    assert payload["spans"][0]["name"] == "parse"
    expected = round(estimate_cost(1000, 100) + estimate_embed_cost(1_000_000), 6)
    assert payload["cost_usd"] == expected
    assert estimate_embed_cost(1_000_000) == 0.025
    saved = json.loads((tmp_path / "indexes" / "events" / f"{payload['ingest_id']}.json").read_text(encoding="utf-8"))
    assert saved["chunk_count"] == 22
    assert load_index("/uploads/paper.pdf")["content_hash"] == "abc123"
    by_hash = json.loads((tmp_path / "indexes" / "by_hash" / "abc123.json").read_text(encoding="utf-8"))
    assert by_hash["parser"] == "docling"
    assert finish_index() is None


def test_gemini_35_flash_uses_the_vertex_list_price(monkeypatch):
    monkeypatch.delenv("VERTEX_INPUT_USD_PER_MILLION", raising=False)
    monkeypatch.delenv("VERTEX_OUTPUT_USD_PER_MILLION", raising=False)
    monkeypatch.setenv("VERTEX_CHAT_MODEL", "gemini-3.5-flash")
    monkeypatch.setenv("VERTEX_CHAT_LOCATION", "global")
    assert estimate_cost(1_000_000, 2_000_000) == 19.5


def test_missing_ragas_marks_the_trace_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))
    session = TraceSession("question")
    session.answer = "an answer"
    session.context = [{"text": "a chunk"}]
    save_trace(session)

    import eval_judge

    def _missing(*_args, **_kwargs):
        raise ImportError("ragas is not installed")

    monkeypatch.setattr(eval_judge, "_score_record", _missing)
    result = eval_judge.score_trace(session.id, "thumbs_down")
    assert result["status"] == "skipped"
    assert "requirements-eval.txt" in result["error"]


def test_golden_loader_skips_blank_pdf(tmp_path):
    path = tmp_path / "golden.jsonl"
    path.write_text(
        "\n".join([
            json.dumps({"id": "skip", "pdf_url": "", "question": "What was the endpoint?"}),
            json.dumps({"id": "keep", "pdf_url": "papers/one.pdf", "question": "What was the hazard ratio?", "reference_answer": "0.70"}),
        ]),
        encoding="utf-8",
    )
    module_path = Path(__file__).resolve().parents[1] / "eval" / "run_offline.py"
    spec = importlib.util.spec_from_file_location("run_offline", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = module.load_golden(path)
    assert [row["id"] for row in rows] == ["keep"]
    assert rows[0]["reference_answer"] == "0.70"


def test_precision_and_recall_use_labeled_pages():
    rows = [
        {"rank": 0, "page": 1, "text": "a"},
        {"rank": 1, "page": 2, "text": "b"},
        {"rank": 2, "page": 1, "text": "c"},
        {"rank": 3, "page": 9, "text": "d"},
    ]
    scored = observability.page_retrieval_at_k(rows, [1, 4], k=4)
    assert scored["precision_at_k"] == 0.5
    assert scored["recall_at_k"] == 0.5
    assert scored["relevant_chunks"] == 2
    assert scored["hit_pages"] == 1
    empty = observability.page_retrieval_at_k(rows, [], k=8)
    assert empty["precision_at_k"] is None
    assert empty["recall_at_k"] is None


def test_reference_pages_are_stored_on_the_trace(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))
    session = TraceSession("who enrolled")
    session.used_retrieval = True
    session.retrieved = [
        {"rank": 0, "page": 1, "text": "Enhanced active choice"},
        {"rank": 1, "page": 3, "text": "methods"},
    ]
    save_trace(session)
    from observability import update_trace
    saved = update_trace(session.id, reference_pages=[1, 4])
    assert saved["retrieval_at_k"]["k"] == 8
    assert saved["retrieval_at_k"]["precision_at_k"] == 0.125
    assert saved["retrieval_at_k"]["recall_at_k"] == 0.5
    assert saved["retrieval_at_k"]["hit_pages"] == 1


def test_chat_graph_records_a_refusal_without_langgraph(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    import rag_graph

    monkeypatch.setattr(rag_graph, "_compile", lambda _bot: None)

    class Bot:
        pass

    with begin_trace("what is the weather") as trace:
        payload = rag_graph.run_chat_graph(Bot(), "what is the weather", [], trace)
        assert payload["input_refused"] is True
        assert [node["node"] for node in trace.graph] == ["refuse"]
        assert trace.graph_runtime == "sequential"
        assert trace.langfuse == "off"
        assert os.environ.get("LANGCHAIN_TRACING_V2") == "false"


def test_langfuse_batch_carries_the_rerank_span_and_page_scores(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    import langfuse_export
    sent = []
    monkeypatch.setattr(langfuse_export, "_send_later", lambda spans, scores: sent.append((spans, scores)))

    session = TraceSession("who enrolled")
    session.user_id = "bikimj03"
    session.session_id = "session-1"
    session.pdf_url = "/app/src/uploads/e012009.full.pdf"
    session.reference_pages = [1, 4]
    session.retrieved = [
        {"rank": 0, "page": 1, "section": "Abstract", "doc_role": "main", "rerank_score": 8.5, "text": "12.6%"},
        {"rank": 1, "page": 2, "section": "Introduction", "doc_role": "main", "rerank_score": None, "text": "opening"},
    ]
    session.span_log.append({
        "name": "rerank",
        "latency_ms": 35228.4,
        "started_at": "2026-12-15T06:00:00+00:00",
        "output": observability._span_chunks(session.retrieved),
    })
    save_trace(session)

    assert session.langfuse == "on"
    assert sent
    spans, scores = sent[0]
    otel_spans = spans["resourceSpans"][0]["scopeSpans"][0]["spans"]
    root = next(span for span in otel_spans if span["name"] == "medical-rag-chat")
    assert root["traceId"] == session.id
    values = {item["key"]: item["value"].get("stringValue") for item in root["attributes"]}
    assert values["langfuse.user.id"] == "bikimj03"
    assert values["langfuse.session.id"] == "session-1"
    assert values["langfuse.trace.metadata.pdf"].endswith("e012009.full.pdf")
    rerank = next(span for span in otel_spans if span["name"] == "rerank")
    rerank_values = {item["key"]: item["value"].get("stringValue") for item in rerank["attributes"]}
    chunks = json.loads(rerank_values["langfuse.observation.output"])
    assert chunks[0]["page"] == 1
    assert chunks[0]["section"] == "Abstract"
    assert chunks[0]["doc_role"] == "main"
    assert {item["name"] for item in scores} == {"precision_at_k", "recall_at_k"}
    tags = next(item for item in root["attributes"] if item["key"] == "langfuse.trace.tags")
    tag_values = [item["stringValue"] for item in tags["value"]["arrayValue"]["values"]]
    assert "medical-rag" in tag_values


def test_langfuse_signs_in_with_the_public_and_secret_pair(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
    import langfuse_export

    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b""

    def fake_urlopen(request, timeout=20):
        seen["url"] = request.full_url
        seen["headers"] = {key.lower(): value for key, value in request.header_items()}
        seen["body"] = request.data
        return Response()

    monkeypatch.setattr(langfuse_export.urllib.request, "urlopen", fake_urlopen)
    error = langfuse_export.export_saved({
        "trace_id": "ab" * 16,
        "user_id": "bikimj03",
        "session_id": "cd" * 16,
        "session_day": "2026-12-14",
        "query": "who is the author of this pdf?",
        "answer": "A. Gopalan",
        "wall_ms": 10,
    }, wait=True)

    assert error == ""
    assert seen["url"] == "https://cloud.langfuse.com/api/public/otel/v1/traces"
    assert seen["headers"]["authorization"] == "Basic " + base64.b64encode(b"pk-test:sk-test").decode("ascii")
    assert seen["headers"]["x-langfuse-public-key"] == "pk-test"
    assert seen["headers"]["x-langfuse-ingestion-version"] == "4"
    assert "langfuse-project-id" not in seen["headers"]
    body = json.loads(seen["body"].decode("utf-8"))
    root = body["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    values = {item["key"]: item["value"].get("stringValue") for item in root["attributes"]}
    assert values["langfuse.user.id"] == "bikimj03"
    assert values["langfuse.session.id"] == "cd" * 16
    tags = next(item for item in root["attributes"] if item["key"] == "langfuse.trace.tags")
    tag_values = [item["stringValue"] for item in tags["value"]["arrayValue"]["values"]]
    assert "day:2026-12-14" in tag_values


def test_langgraph_compiles_the_three_nodes():
    import rag_graph
    if rag_graph.graph_runtime() != "langgraph":
        return

    class Bot:
        all_documents = [object()]
        evidence_card = None
        _TASKS = {}

        def _direct_route(self, query):
            return "out_of_scope"

    compiled = rag_graph._compile(Bot())
    assert compiled is not None
    with begin_trace("summarize the methods") as trace:
        result = compiled.invoke(
            {"query": "summarize the methods", "history": [], "stopped": False, "chosen_tool": "", "payload": {}},
        )
    assert result["stopped"] is True
    assert result["payload"]["input_refused"] is True
    assert [node["node"] for node in trace.graph] == ["refuse", "route"]
