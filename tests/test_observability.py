import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chatwithpdf" / "src"))

import observability
from observability import (
    TraceSession,
    begin_trace,
    live_judge_reason,
    metric_names,
    record_answer,
    save_feedback,
    save_trace,
    schedule_judge,
    snapshot_chunks,
    stage,
    update_trace,
)


class Doc:
    def __init__(self, text, metadata=None):
        self.page_content = text
        self.metadata = metadata or {}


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
