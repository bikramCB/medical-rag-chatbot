"""One local trace for every chat question.

The file records the route, retrieved chunks, stage timings, token counts,
guardrail flags, and a later thumbs vote. It does not call a judge. Scoring
lives in eval_judge.py and runs only after a bad vote, a missing number, or
an offline golden-set run.
"""
import contextvars
import json
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

_current = contextvars.ContextVar("chat_trace", default=None)
_index_current = contextvars.ContextVar("index_trace", default=None)
_request_user = contextvars.ContextVar("request_user", default="")
_locks_guard = threading.Lock()
_locks = {}

_MAX_CHUNKS = 40
_MAX_CHARS = 4000
_ID_RE = re.compile(r"[0-9a-f]{32}")
_USER_RE = re.compile(r"^[a-z0-9][a-z0-9_.@-]{0,63}$")
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def normalize_user_id(raw: str) -> str:
    """A typed id, not a password. Empty when the text is missing or not a safe token."""
    text = (raw or "").strip().lower()
    if not _USER_RE.fullmatch(text):
        return ""
    return text


def bind_request_user(raw: str) -> str:
    """Remember who opened this PDF so the ingest row can name them."""
    user_id = normalize_user_id(raw)
    _request_user.set(user_id)
    return user_id


def normalize_session_day(raw: str) -> str:
    text = (raw or "").strip()
    if not _DAY_RE.fullmatch(text):
        return ""
    return text


def trace_dir() -> Path:
    raw = (os.getenv("TRACE_DIR") or "").strip()
    if raw:
        return Path(raw)
    return Path(__file__).resolve().parents[2] / "data" / "traces"


def live_judge_enabled() -> bool:
    return (os.getenv("EVAL_LIVE_JUDGE", "true") or "").strip().lower() not in {"0", "false", "no", "off"}


def live_judge_reason(quote_checks, input_refused: bool) -> str:
    """Reference-free scoring runs when the number check fails.

    A thumbs-down uses the same scorer later, from the feedback endpoint.
    Ordinary answers are not scored on the live path.
    """
    if input_refused or not live_judge_enabled():
        return ""
    for check in quote_checks or []:
        if check.get("unsupported_numbers"):
            return "missing_number"
    return ""


def metric_names(used_retrieval: bool, has_reference: bool, reason: str = "") -> list[str]:
    """Which Ragas scores apply to this trace.

    A normal search answer gets context relevance in the background. That score
    asks whether the retrieved chunks contain what the question needs. The
    rerank score on each chunk is separate and is not this judge.

    Faithfulness and answer relevancy run for a thumbs-down or a missing number.
    Context precision and recall need a written reference, so they stay offline.
    """
    if reason == "retrieval":
        return ["context_relevance"] if used_retrieval else []
    names = ["faithfulness", "answer_relevancy"]
    if used_retrieval:
        names.append("context_relevance")
    if used_retrieval and has_reference:
        names.extend(["context_precision", "context_recall"])
    return names


class TraceSession:
    def __init__(self, query: str):
        self.id = uuid.uuid4().hex
        self.started = time.perf_counter()
        self.query = query or ""
        self.session_id = ""
        self.user_id = ""
        self.session_day = ""
        self.pdf_url = ""
        self.doc_id = ""
        self.study_id = ""
        self.route = ""
        self.rewritten = ""
        self.expanded = ""
        self.hops = 0
        self.used_retrieval = False
        self.rerank_candidates = 0
        self.rerank_kept = 0
        self.top_rerank_score = None
        self.reranker_fallback = False
        self.retrieved = []
        self.context = []
        self.context_omitted = 0
        self.stages = {}
        self.events = []
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.input_refused = False
        self.quote_checks = []
        self.answer = ""
        self.error = ""
        self.reference_pages = []
        self.graph = []
        self.graph_runtime = ""
        self.langfuse = "off"
        self.span_log = []

    def add_stage(self, name: str, elapsed_ms: float, started_at=None):
        self.stages[name] = round(self.stages.get(name, 0.0) + elapsed_ms, 1)
        self.span_log.append({
            "name": name,
            "latency_ms": round(elapsed_ms, 1),
            "started_at": started_at.isoformat() if isinstance(started_at, datetime) else None,
        })

    def to_dict(self) -> dict:
        return {
            "trace_id": self.id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "session_day": self.session_day,
            "pdf_url": self.pdf_url,
            "doc_id": self.doc_id,
            "study_id": self.study_id,
            "query": self.query,
            "route": self.route,
            "rewritten": self.rewritten,
            "expanded": self.expanded,
            "used_retrieval": self.used_retrieval,
            "hops": self.hops,
            "rerank_candidates": self.rerank_candidates,
            "rerank_kept": self.rerank_kept,
            "top_rerank_score": self.top_rerank_score,
            "reranker_fallback": self.reranker_fallback,
            "retrieved": self.retrieved,
            "context": self.context,
            "context_omitted": self.context_omitted,
            "stages_ms": self.stages,
            "spans": [{"name": name, "latency_ms": ms} for name, ms in self.stages.items()],
            "retrieval_quality": retrieval_quality(self.retrieved, self.top_rerank_score),
            **price_fields(self.prompt_tokens, self.completion_tokens),
            "wall_ms": round((time.perf_counter() - self.started) * 1000, 1),
            "events": self.events[:20],
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "input_refused": self.input_refused,
            "quote_checks": self.quote_checks,
            "answer": self.answer,
            "error": self.error,
            "reference_pages": list(self.reference_pages or []),
            "retrieval_at_k": page_retrieval_at_k(self.retrieved, self.reference_pages),
            "graph": list(self.graph),
            "graph_runtime": self.graph_runtime,
            "langfuse": self.langfuse,
            "feedback": None,
            "judge": None,
        }


def current():
    return _current.get()


@contextmanager
def begin_trace(query: str):
    session = TraceSession(query)
    token = _current.set(session)
    try:
        yield session
    finally:
        _current.reset(token)


@contextmanager
def stage(name: str):
    started_at = datetime.now(timezone.utc)
    start = time.perf_counter()
    try:
        yield
    finally:
        session = _current.get()
        if session is not None and name:
            session.add_stage(name, (time.perf_counter() - start) * 1000, started_at)


def record_graph_node(name: str, detail: str = "", elapsed_ms: float | None = None):
    session = _current.get()
    if session is None or not name:
        return
    session.graph.append({
        "node": name,
        "detail": (detail or "")[:300],
        "latency_ms": round(elapsed_ms, 1) if isinstance(elapsed_ms, (int, float)) else None,
    })


def note(kind: str, detail: str = ""):
    session = _current.get()
    if session is None:
        return
    if kind == "reranker_fallback":
        session.reranker_fallback = True
    session.events.append({"kind": kind, "detail": (detail or "")[:500]})


def add_usage(response):
    session = _current.get()
    if session is None or response is None:
        return
    prompt, completion = _usage_counts(response)
    session.prompt_tokens += prompt
    session.completion_tokens += completion


def set_route(name: str):
    session = _current.get()
    if session is not None:
        session.route = name or ""


def set_rewritten(text: str):
    session = _current.get()
    if session is not None:
        session.rewritten = text or ""


def set_expanded(text: str):
    session = _current.get()
    if session is not None:
        session.expanded = text or ""


def set_hops(count: int):
    session = _current.get()
    if session is not None:
        session.hops = int(count or 0)


def set_retrieval(candidates: int, kept):
    session = _current.get()
    if session is None:
        return
    rows, _omitted = snapshot_chunks(kept)
    session.used_retrieval = True
    session.rerank_candidates = int(candidates or 0)
    session.rerank_kept = len(list(kept or []))
    session.retrieved = rows
    scores = [row["rerank_score"] for row in rows if isinstance(row.get("rerank_score"), (int, float))]
    session.top_rerank_score = max(scores) if scores else None
    _attach_span_output(session, "rerank", _span_chunks(rows))


def record_context(documents):
    session = _current.get()
    if session is None:
        return
    rows, omitted = snapshot_chunks(documents)
    session.context = rows
    session.context_omitted = omitted


def record_guardrail(checks):
    session = _current.get()
    if session is None:
        return
    compact = []
    for check in list(checks or [])[:12]:
        compact.append({
            "unsupported_numbers": list(check.get("unsupported_numbers") or []),
            "uncited_numbers": list(check.get("uncited_numbers") or []),
            "quote_found": bool(check.get("quote_found")),
        })
    session.quote_checks = compact


def record_answer(answer: str):
    session = _current.get()
    if session is not None:
        session.answer = answer or ""


def snapshot_chunks(documents) -> tuple[list[dict], int]:
    docs = list(documents or [])
    rows = []
    for rank, doc in enumerate(docs[:_MAX_CHUNKS]):
        meta = getattr(doc, "metadata", None) or {}
        text = getattr(doc, "page_content", "") or ""
        score = meta.get("rerank_score")
        hybrid = meta.get("hybrid_rrf_score")
        rows.append({
            "rank": rank,
            "chunk_index": meta.get("chunk_index"),
            "page": meta.get("page_number"),
            "section": meta.get("section_category") or "",
            "doc_role": meta.get("doc_role") or "main",
            "rerank_score": float(score) if isinstance(score, (int, float)) else None,
            "hybrid_rrf_score": float(hybrid) if isinstance(hybrid, (int, float)) else None,
            "text": text[:_MAX_CHARS],
        })
    return rows, max(0, len(docs) - _MAX_CHUNKS)


def _span_chunks(rows) -> list[dict]:
    """Page, section, role, and rerank score for the Langfuse rerank span."""
    compact = []
    for row in list(rows or []):
        compact.append({
            "rank": row.get("rank"),
            "page": row.get("page"),
            "section": row.get("section") or "",
            "doc_role": row.get("doc_role") or "main",
            "rerank_score": row.get("rerank_score"),
            "text": (row.get("text") or "")[:240],
        })
    return compact


def _attach_span_output(session, name: str, output) -> None:
    for item in reversed(session.span_log):
        if item.get("name") == name and "output" not in item:
            item["output"] = output
            return
    session.span_log.append({
        "name": "retrieved",
        "latency_ms": 0,
        "started_at": None,
        "output": output,
    })


def retrieval_k() -> int:
    """Cutoff for Precision@K and Recall@K. Retrieval keeps this many chunks after rerank."""
    raw = (os.getenv("RETRIEVAL_AT_K") or "8").strip()
    try:
        k = int(raw)
    except ValueError:
        return 8
    return k if k > 0 else 8


def _page_numbers(pages) -> list[int]:
    numbers = []
    for page in pages or []:
        try:
            numbers.append(int(page))
        except (TypeError, ValueError):
            continue
    return numbers


def page_retrieval_at_k(rows, reference_pages, k: int | None = None) -> dict:
    """Page-level Precision@K and Recall@K.

    A kept chunk is relevant when its page is in reference_pages. The golden
    file labels pages, not chunk ids, so this is the labeled retrieval score.
    Precision@K divides by K. Slots with no chunk count as not relevant.
    Recall@K is the fraction of labeled pages that appear in the top K.
    Both stay empty until a golden row supplies reference_pages.
    """
    cutoff = retrieval_k() if k is None else int(k)
    labeled = []
    seen = set()
    for page in _page_numbers(reference_pages):
        if page not in seen:
            seen.add(page)
            labeled.append(page)
    ordered = sorted(
        list(rows or []),
        key=lambda row: row.get("rank") if isinstance(row.get("rank"), int) else 10**9,
    )
    top = ordered[:cutoff]
    if not labeled:
        return {
            "k": cutoff,
            "precision_at_k": None,
            "recall_at_k": None,
            "labeled_pages": 0,
            "hit_pages": 0,
            "relevant_chunks": 0,
        }
    label_set = set(labeled)
    relevant_chunks = 0
    hit_pages = set()
    for row in top:
        page = row.get("page")
        try:
            page = int(page)
        except (TypeError, ValueError):
            continue
        if page in label_set:
            relevant_chunks += 1
            hit_pages.add(page)
    return {
        "k": cutoff,
        "precision_at_k": round(relevant_chunks / cutoff, 4),
        "recall_at_k": round(len(hit_pages) / len(labeled), 4),
        "labeled_pages": len(labeled),
        "hit_pages": len(hit_pages),
        "relevant_chunks": relevant_chunks,
    }


def retrieval_quality(rows, top_score) -> dict:
    """Chunk quality that does not call a model: rank, page, score, and a short preview."""
    scores = [row.get("rerank_score") for row in rows or [] if isinstance(row.get("rerank_score"), (int, float))]
    previews = []
    for row in list(rows or [])[:5]:
        previews.append({
            "rank": row.get("rank"),
            "page": row.get("page"),
            "section": row.get("section") or "",
            "doc_role": row.get("doc_role") or "main",
            "rerank_score": row.get("rerank_score"),
            "preview": (row.get("text") or "")[:240],
        })
    return {
        "chunks_kept": len(list(rows or [])),
        "top_rerank_score": top_score,
        "lowest_rerank_score": min(scores) if scores else None,
        "previews": previews,
    }


def gemini_token_rates() -> tuple[float, float, str]:
    """Vertex list price for the chat model, in USD per 1,000,000 tokens.

    Gemini 3.5 Flash on the global endpoint is $1.50 input and $9.00 output.
    A non-global region is $1.65 and $9.90. Env values replace the list price.
    """
    model = (os.getenv("VERTEX_CHAT_MODEL") or os.getenv("VERTEX_VISION_MODEL") or "gemini-3.5-flash").strip()
    location = (os.getenv("VERTEX_CHAT_LOCATION") or os.getenv("VERTEX_VISION_LOCATION") or "global").strip()
    try:
        if os.getenv("VERTEX_INPUT_USD_PER_MILLION") and os.getenv("VERTEX_OUTPUT_USD_PER_MILLION"):
            return (
                float(os.getenv("VERTEX_INPUT_USD_PER_MILLION")),
                float(os.getenv("VERTEX_OUTPUT_USD_PER_MILLION")),
                model,
            )
    except ValueError:
        pass
    non_global = location.lower() != "global"
    if "flash-lite" in model.lower():
        return (0.33, 2.75, model) if non_global else (0.30, 2.50, model)
    return (1.65, 9.90, model) if non_global else (1.50, 9.00, model)


def estimate_cost(prompt_tokens, completion_tokens):
    """Dollar cost of the Gemini tokens already counted on the trace."""
    input_rate, output_rate, _model = gemini_token_rates()
    prompt = int(prompt_tokens or 0)
    completion = int(completion_tokens or 0)
    return round((prompt / 1_000_000) * input_rate + (completion / 1_000_000) * output_rate, 6)


def price_fields(prompt_tokens, completion_tokens) -> dict:
    input_rate, output_rate, model = gemini_token_rates()
    return {
        "cost_model": model,
        "input_usd_per_million": input_rate,
        "output_usd_per_million": output_rate,
        "cost_usd": estimate_cost(prompt_tokens, completion_tokens),
    }


def embed_usd_per_million_chars() -> float:
    """Vertex text-embedding-004 list price is $0.025 per million input characters.

    Set VERTEX_EMBED_USD_PER_MILLION_CHARS when the bill uses a different rate.
    """
    raw = (os.getenv("VERTEX_EMBED_USD_PER_MILLION_CHARS") or "").strip()
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    return 0.025


def estimate_embed_cost(char_count) -> float:
    chars = int(char_count or 0)
    return round((chars / 1_000_000) * embed_usd_per_million_chars(), 6)


class IndexSession:
    """One open or parse of a PDF. Chat questions stay on TraceSession."""

    def __init__(self, pdf_url: str):
        self.id = uuid.uuid4().hex
        self.started = time.perf_counter()
        self.pdf_url = pdf_url or ""
        self.user_id = _request_user.get() or ""
        self.content_hash = ""
        self.cache_hit = False
        self.parser = ""
        self.chunk_count = 0
        self.element_count = 0
        self.figures_sent = 0
        self.figures_kept = 0
        self.stages = {}
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.embed_chars = 0
        self.embed_tokens = 0
        self.error = ""

    def add_stage(self, name: str, elapsed_ms: float):
        self.stages[name] = round(self.stages.get(name, 0.0) + float(elapsed_ms), 1)

    def to_dict(self) -> dict:
        wall_ms = round((time.perf_counter() - self.started) * 1000, 1)
        chat_cost = estimate_cost(self.prompt_tokens, self.completion_tokens)
        embed_cost = estimate_embed_cost(self.embed_chars)
        return {
            "ingest_id": self.id,
            "pdf_url": self.pdf_url,
            "user_id": self.user_id,
            "content_hash": self.content_hash,
            "cache_hit": self.cache_hit,
            "parser": self.parser,
            "chunk_count": int(self.chunk_count or 0),
            "element_count": int(self.element_count or 0),
            "figures_sent": int(self.figures_sent or 0),
            "figures_kept": int(self.figures_kept or 0),
            "wall_ms": wall_ms,
            "latency_ms": wall_ms,
            "spans": [{"name": name, "latency_ms": ms} for name, ms in self.stages.items()],
            "stages_ms": dict(self.stages),
            "prompt_tokens": int(self.prompt_tokens or 0),
            "completion_tokens": int(self.completion_tokens or 0),
            "embed_chars": int(self.embed_chars or 0),
            "embed_tokens": int(self.embed_tokens or 0),
            **price_fields(self.prompt_tokens, self.completion_tokens),
            "chat_cost_usd": chat_cost,
            "embed_cost_usd": embed_cost,
            "cost_usd": round(chat_cost + embed_cost, 6),
            "embed_usd_per_million_chars": embed_usd_per_million_chars(),
            "error": self.error,
            "at": time.time(),
        }


def start_index(pdf_url: str) -> IndexSession:
    """Open an ingest record. finish_index writes it when PaperChatBot.__init__ returns."""
    session = IndexSession(pdf_url)
    _index_current.set(session)
    return session


def note_index(**fields) -> None:
    session = _index_current.get()
    if session is None:
        return
    for name, value in fields.items():
        if hasattr(session, name):
            setattr(session, name, value)


def add_index_span(name: str, elapsed_ms: float) -> None:
    session = _index_current.get()
    if session is not None and name:
        session.add_stage(name, elapsed_ms)


@contextmanager
def index_stage(name: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        add_index_span(name, (time.perf_counter() - start) * 1000)


def note_gemini_usage(prompt_tokens, completion_tokens) -> None:
    """Count a raw Gemini HTTP call, such as a figure description, on the open ingest."""
    session = _index_current.get()
    if session is None:
        return
    try:
        session.prompt_tokens += int(prompt_tokens or 0)
        session.completion_tokens += int(completion_tokens or 0)
    except (TypeError, ValueError):
        return


def note_embed_usage(char_count: int, token_count: int, task_type: str) -> None:
    """Count document embeddings on the open ingest. Query embeddings stay on the chat."""
    session = _index_current.get()
    if session is None or task_type != "RETRIEVAL_DOCUMENT":
        return
    session.embed_chars += int(char_count or 0)
    session.embed_tokens += int(token_count or 0)


def index_token_callback():
    """LangChain callback. Bills Gemini calls made while a PDF is opening."""
    from langchain_core.callbacks import BaseCallbackHandler

    class _BillIndex(BaseCallbackHandler):
        def on_llm_end(self, response, **kwargs):
            session = _index_current.get()
            if session is None or _current.get() is not None:
                return
            prompt, completion = _callback_usage(response)
            session.prompt_tokens += prompt
            session.completion_tokens += completion

    return _BillIndex()


def _callback_usage(response) -> tuple[int, int]:
    usage = {}
    llm_output = getattr(response, "llm_output", None) or {}
    if isinstance(llm_output, dict):
        usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    try:
        prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    except (TypeError, ValueError):
        prompt, completion = 0, 0
    if prompt or completion:
        return prompt, completion
    try:
        message = response.generations[0][0].message
        meta = getattr(message, "usage_metadata", None) or {}
        return int(meta.get("input_tokens") or 0), int(meta.get("output_tokens") or 0)
    except (AttributeError, IndexError, TypeError, ValueError):
        return 0, 0


def finish_index() -> dict | None:
    """Write the open ingest record. A missing session is a no-op."""
    session = _index_current.get()
    _index_current.set(None)
    if session is None:
        return None
    payload = session.to_dict()
    # price_fields also writes cost_usd for the Gemini portion. Keep the combined total.
    chat_cost = payload["chat_cost_usd"]
    payload["cost_usd"] = round(chat_cost + payload["embed_cost_usd"], 6)
    try:
        event = trace_dir() / "indexes" / "events" / f"{session.id}.json"
        _write(event, payload)
        if payload.get("pdf_url"):
            _write(trace_dir() / "indexes" / f"{_pdf_key(payload['pdf_url'])}.json", payload)
        if payload.get("content_hash") and payload["content_hash"] != "default_index":
            _write(trace_dir() / "indexes" / "by_hash" / f"{payload['content_hash']}.json", payload)
        _mirror_ingest(payload)
    except Exception as exc:
        print(f"WARNING: ingest {session.id} was not saved ({exc}).")
    return payload


def _mirror_ingest(payload: dict) -> None:
    try:
        from trace_db import upsert_ingest
        upsert_ingest(payload)
    except Exception as exc:
        print(f"WARNING: ingest {payload.get('ingest_id')} was not copied to Postgres ({exc}).")


def record_index(pdf_url: str, elapsed_ms: float, chunk_count: int):
    """One record for opening or indexing a PDF. Later session reports attach it."""
    pdf_url = (pdf_url or "").strip()
    if not pdf_url:
        return
    payload = {
        "pdf_url": pdf_url,
        "latency_ms": round(float(elapsed_ms), 1),
        "wall_ms": round(float(elapsed_ms), 1),
        "chunk_count": int(chunk_count or 0),
        "at": time.time(),
    }
    path = trace_dir() / "indexes" / f"{_pdf_key(pdf_url)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(path, payload)


def load_index(pdf_url: str):
    path = trace_dir() / "indexes" / f"{_pdf_key(pdf_url)}.json"
    if not path.is_file():
        return None
    return _read(path)


def summarize_session(session_id: str) -> dict:
    """Roll one PDF conversation up from its question traces."""
    session_id = _check_id(session_id)
    index = _read(trace_dir() / "sessions" / f"{session_id}.json")
    if not index:
        raise FileNotFoundError(session_id)
    turns = []
    for trace_id in index.get("trace_ids") or []:
        try:
            turns.append(load_trace(trace_id))
        except (FileNotFoundError, ValueError):
            continue
    prompt = sum(int(item.get("prompt_tokens") or 0) for item in turns)
    completion = sum(int(item.get("completion_tokens") or 0) for item in turns)
    votes = {"up": 0, "down": 0}
    score_lists = {}
    details = []
    for item in turns:
        vote = ((item.get("feedback") or {}) or {}).get("vote")
        if vote in votes:
            votes[vote] += 1
        scores = ((item.get("judge") or {}) or {}).get("scores") or {}
        for name, value in scores.items():
            if isinstance(value, (int, float)):
                score_lists.setdefault(name, []).append(float(value))
        details.append({
            "trace_id": item.get("trace_id"),
            "query": item.get("query"),
            "route": item.get("route"),
            "wall_ms": item.get("wall_ms"),
            "spans": item.get("spans") or [],
            "prompt_tokens": item.get("prompt_tokens"),
            "completion_tokens": item.get("completion_tokens"),
            "cost_usd": item.get("cost_usd"),
            "vote": vote,
            "scores": scores,
            "retrieval_quality": item.get("retrieval_quality"),
            "top_rerank_score": item.get("top_rerank_score"),
        })
    pdf_url = index.get("pdf_url") or (turns[0].get("pdf_url") if turns else "")
    return {
        "session_id": session_id,
        "user_id": index.get("user_id") or (turns[0].get("user_id") if turns else "") or "",
        "session_day": index.get("session_day") or (turns[0].get("session_day") if turns else "") or "",
        "doc_id": index.get("doc_id") or (turns[0].get("doc_id") if turns else "") or "",
        "pdf_url": pdf_url,
        "turns": len(details),
        "wall_ms": round(sum(float(item.get("wall_ms") or 0) for item in turns), 1),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cost_usd": estimate_cost(prompt, completion),
        "votes": votes,
        "mean_scores": {name: round(sum(values) / len(values), 4) for name, values in score_lists.items()},
        "index": load_index(pdf_url) if pdf_url else None,
        "questions": details,
    }


def save_trace(session: TraceSession) -> dict:
    from langfuse_export import export_chat, mark
    mark(session)
    payload = session.to_dict()
    try:
        with _lock(session.id):
            path = _path_for(session.id)
            existing = _read(path)
            if existing:
                payload["feedback"] = existing.get("feedback")
                payload["judge"] = existing.get("judge")
                if existing.get("doc_id"):
                    payload["doc_id"] = existing["doc_id"]
                if existing.get("study_id"):
                    payload["study_id"] = existing["study_id"]
                if existing.get("reference_answer"):
                    payload["reference_answer"] = existing["reference_answer"]
                if existing.get("reference_pages") and not payload.get("reference_pages"):
                    payload["reference_pages"] = existing["reference_pages"]
                if existing.get("retrieval_at_k") and payload.get("retrieval_at_k", {}).get("precision_at_k") is None:
                    payload["retrieval_at_k"] = existing["retrieval_at_k"]
                if existing.get("session_id") and not payload.get("session_id"):
                    payload["session_id"] = existing["session_id"]
                if existing.get("user_id") and not payload.get("user_id"):
                    payload["user_id"] = existing["user_id"]
                if existing.get("session_day") and not payload.get("session_day"):
                    payload["session_day"] = existing["session_day"]
            _write(path, payload)
            _link_session(payload)
            _mirror_turn(payload)
            export_chat(session, payload)
    except Exception as exc:
        print(f"WARNING: trace {session.id} was not saved ({exc}).")
    return payload


def update_trace(trace_id: str, **fields) -> dict:
    trace_id = _check_id(trace_id)
    with _lock(trace_id):
        path = _path_for(trace_id)
        payload = _read(path)
        if payload is None:
            raise FileNotFoundError(trace_id)
        payload.update(fields)
        if "prompt_tokens" in fields or "completion_tokens" in fields:
            payload.update(price_fields(payload.get("prompt_tokens"), payload.get("completion_tokens")))
        payload["retrieval_at_k"] = page_retrieval_at_k(
            payload.get("retrieved") or [],
            payload.get("reference_pages") or [],
        )
        _write(path, payload)
        _link_session(payload)
        _mirror_turn(payload)
        return payload


def save_feedback(trace_id: str, vote: str, comment: str = "") -> dict:
    vote = (vote or "").strip().lower()
    if vote not in {"up", "down"}:
        raise ValueError("vote must be up or down")
    payload = update_trace(trace_id, feedback={
        "vote": vote,
        "comment": (comment or "")[:500],
        "at": time.time(),
    })
    try:
        from langfuse_export import export_score
        export_score(trace_id, "user_vote", 1 if vote == "up" else 0, comment)
    except Exception as exc:
        print(f"WARNING: Langfuse vote was not sent ({exc}).")
    return payload


def load_trace(trace_id: str) -> dict:
    trace_id = _check_id(trace_id)
    payload = _read(_path_for(trace_id))
    if payload is None:
        raise FileNotFoundError(trace_id)
    return payload


def schedule_judge(trace_id: str, reason: str) -> bool:
    if not live_judge_enabled() or not reason:
        return False
    threading.Thread(
        target=_run_judge,
        args=(trace_id, reason),
        daemon=True,
        name=f"judge-{trace_id[:8]}",
    ).start()
    return True


def _run_judge(trace_id: str, reason: str):
    try:
        from eval_judge import score_trace
        score_trace(trace_id, reason)
    except Exception as exc:
        print(f"WARNING: live judge failed for {trace_id} ({exc}).")
        try:
            update_trace(trace_id, judge={
                "status": "error",
                "reason": reason,
                "error": str(exc)[:500],
                "scores": {},
            })
        except Exception:
            pass


def _usage_counts(response) -> tuple[int, int]:
    meta = getattr(response, "usage_metadata", None) or {}
    if not isinstance(meta, dict):
        meta = {}
    prompt = meta.get("input_tokens") or meta.get("prompt_tokens") or 0
    completion = meta.get("output_tokens") or meta.get("completion_tokens") or 0
    if not prompt and not completion:
        raw = getattr(response, "response_metadata", None) or {}
        usage = {}
        if isinstance(raw, dict):
            usage = raw.get("token_usage") or raw.get("usage") or {}
        if not isinstance(usage, dict):
            usage = {}
        prompt = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
        completion = usage.get("completion_tokens") or usage.get("output_tokens") or 0
    try:
        return int(prompt or 0), int(completion or 0)
    except (TypeError, ValueError):
        return 0, 0


def _check_id(trace_id: str) -> str:
    trace_id = (trace_id or "").strip().lower()
    if not _ID_RE.fullmatch(trace_id):
        raise ValueError("trace_id must be 32 hex characters")
    return trace_id


def _path_for(trace_id: str) -> Path:
    return trace_dir() / f"{trace_id}.json"


def _mirror_turn(payload: dict):
    try:
        from trace_db import upsert_turn
        upsert_turn(payload)
    except Exception as exc:
        print(f"WARNING: trace {payload.get('trace_id')} was not copied to Postgres ({exc}).")


def _pdf_key(pdf_url: str) -> str:
    import hashlib
    return hashlib.sha256(pdf_url.encode("utf-8")).hexdigest()[:16]


def summarize_user(user_id: str) -> dict:
    """Every session this person started, across days and PDFs."""
    user_id = normalize_user_id(user_id)
    if not user_id:
        raise ValueError("user_id must start with a letter or digit and use only letters, digits, . _ @ -")
    index = _read(_user_path(user_id)) or {"user_id": user_id, "sessions": []}
    sessions = []
    for item in index.get("sessions") or []:
        session_id = (item.get("session_id") or "").strip().lower()
        if not _ID_RE.fullmatch(session_id):
            continue
        try:
            report = summarize_session(session_id)
        except FileNotFoundError:
            continue
        sessions.append({
            "session_id": session_id,
            "session_day": item.get("day") or report.get("session_day") or "",
            "pdf_url": report.get("pdf_url") or item.get("pdf_url") or "",
            "doc_id": report.get("doc_id") or item.get("doc_id") or "",
            "turns": report.get("turns") or 0,
            "wall_ms": report.get("wall_ms") or 0,
            "prompt_tokens": report.get("prompt_tokens") or 0,
            "completion_tokens": report.get("completion_tokens") or 0,
            "cost_usd": report.get("cost_usd") or 0,
            "votes": report.get("votes") or {},
        })
    return {
        "user_id": user_id,
        "sessions": len(sessions),
        "turns": sum(item["turns"] for item in sessions),
        "wall_ms": round(sum(float(item["wall_ms"] or 0) for item in sessions), 1),
        "prompt_tokens": sum(int(item["prompt_tokens"] or 0) for item in sessions),
        "completion_tokens": sum(int(item["completion_tokens"] or 0) for item in sessions),
        "cost_usd": round(sum(float(item["cost_usd"] or 0) for item in sessions), 6),
        "by_session": sessions,
    }


def paper_key(pdf_url: str) -> str:
    """Stable identity for one uploaded file path."""
    text = (pdf_url or "").strip()
    if not text:
        return ""
    if text.lower().startswith(("http://", "https://")):
        return text.split("?")[0]
    return os.path.normcase(os.path.abspath(text))


def remember_user_paper(user_id: str, pdf_url: str, name: str = "", doc_id: str = "") -> dict:
    """Keep this PDF on the user's paper list. A later open updates the document id."""
    user_id = normalize_user_id(user_id)
    if not user_id:
        raise ValueError("user_id must start with a letter or digit and use only letters, digits, . _ @ -")
    target = paper_key(pdf_url)
    if not target:
        raise ValueError("pdf_url is required")
    label = (name or "").strip() or Path(pdf_url).name
    path = _user_path(user_id)
    with _lock(f"user{user_id}"):
        current = _read(path) or {"user_id": user_id, "sessions": [], "papers": []}
        papers = list(current.get("papers") or [])
        found = False
        for item in papers:
            if paper_key(item.get("pdf_url") or "") != target:
                continue
            item["pdf_url"] = pdf_url
            item["name"] = label or item.get("name") or Path(pdf_url).name
            if doc_id:
                item["doc_id"] = doc_id
            found = True
            break
        if not found:
            papers.append({
                "pdf_url": pdf_url,
                "name": label,
                "doc_id": doc_id or "",
            })
        current["papers"] = papers
        _write(path, current)
    return {"user_id": user_id, "pdf_url": pdf_url, "name": label, "doc_id": doc_id or ""}


def list_user_papers(user_id: str) -> dict:
    """Papers this person uploaded, plus any paper that already has a saved session."""
    user_id = normalize_user_id(user_id)
    if not user_id:
        raise ValueError("user_id must start with a letter or digit and use only letters, digits, . _ @ -")
    current = _read(_user_path(user_id)) or {"user_id": user_id, "sessions": [], "papers": []}
    papers = []
    seen = set()

    def _add(pdf_url: str, name: str, doc_id: str):
        key = paper_key(pdf_url)
        if not key or key in seen:
            return
        seen.add(key)
        papers.append({
            "pdf_url": pdf_url,
            "name": (name or "").strip() or Path(pdf_url).name,
            "doc_id": doc_id or "",
        })

    for item in current.get("papers") or []:
        _add(item.get("pdf_url") or "", item.get("name") or "", item.get("doc_id") or "")
    for item in current.get("sessions") or []:
        _add(item.get("pdf_url") or "", "", item.get("doc_id") or "")
    return {"user_id": user_id, "papers": papers}


def delete_user_paper(user_id: str, pdf_url: str) -> dict:
    """Remove one paper and every chat session this user has for it.

    Trace files, the session index, the Redis or disk chat history, and the
    Postgres chat_turns rows for those sessions are deleted. Another user's
    copy of the same file is left in place.
    """
    user_id = normalize_user_id(user_id)
    if not user_id:
        raise ValueError("user_id must start with a letter or digit and use only letters, digits, . _ @ -")
    target = paper_key(pdf_url)
    if not target:
        raise ValueError("pdf_url is required")
    path = _user_path(user_id)
    with _lock(f"user{user_id}"):
        current = _read(path) or {"user_id": user_id, "sessions": [], "papers": []}
        papers = list(current.get("papers") or [])
        match = next((item for item in papers if paper_key(item.get("pdf_url") or "") == target), None)
        doc_id = ((match or {}).get("doc_id") or "").strip()
        removed = []
        kept = []
        for item in current.get("sessions") or []:
            same_path = paper_key(item.get("pdf_url") or "") == target
            same_doc = bool(doc_id) and (item.get("doc_id") or "") == doc_id
            if same_path or same_doc:
                removed.append(item)
            else:
                kept.append(item)
        if match is None and not removed:
            raise FileNotFoundError(pdf_url)
        current["papers"] = [item for item in papers if paper_key(item.get("pdf_url") or "") != target]
        current["sessions"] = kept
        _write(path, current)

    session_ids = []
    trace_ids = []
    for item in removed:
        session_id = (item.get("session_id") or "").strip().lower()
        if not _ID_RE.fullmatch(session_id):
            continue
        session_ids.append(session_id)
        index_path = trace_dir() / "sessions" / f"{session_id}.json"
        index = _read(index_path) or {}
        for trace_id in index.get("trace_ids") or []:
            if not isinstance(trace_id, str) or not _ID_RE.fullmatch(trace_id):
                continue
            trace_path = _path_for(trace_id)
            try:
                if trace_path.is_file():
                    trace_path.unlink()
            except OSError as exc:
                print(f"WARNING: trace {trace_id} was not deleted ({exc}).")
            trace_ids.append(trace_id)
        try:
            if index_path.is_file():
                index_path.unlink()
        except OSError as exc:
            print(f"WARNING: session {session_id} was not deleted ({exc}).")
        try:
            from stateless_synthesis import state_delete
            state_delete("sessions", session_id)
        except Exception as exc:
            print(f"WARNING: session history {session_id} was not deleted ({exc}).")

    db_rows = 0
    try:
        from trace_db import delete_user_turns
        db_rows = delete_user_turns(user_id, pdf_url, doc_id, session_ids)
    except Exception as exc:
        print(f"WARNING: Postgres rows for {pdf_url} were not deleted ({exc}).")
    return {
        "user_id": user_id,
        "pdf_url": pdf_url,
        "doc_id": doc_id,
        "sessions_deleted": len(session_ids),
        "traces_deleted": len(trace_ids),
        "db_rows_deleted": db_rows,
    }


def _user_path(user_id: str) -> Path:
    return trace_dir() / "users" / f"{user_id}.json"


def _link_user(session_index: dict):
    user_id = normalize_user_id(session_index.get("user_id") or "")
    session_id = (session_index.get("session_id") or "").strip().lower()
    if not user_id or not _ID_RE.fullmatch(session_id):
        return
    path = _user_path(user_id)
    with _lock(f"user{user_id}"):
        current = _read(path) or {"user_id": user_id, "sessions": []}
        sessions = list(current.get("sessions") or [])
        found = False
        for item in sessions:
            if item.get("session_id") == session_id:
                if session_index.get("pdf_url"):
                    item["pdf_url"] = session_index["pdf_url"]
                if session_index.get("doc_id"):
                    item["doc_id"] = session_index["doc_id"]
                if session_index.get("session_day"):
                    item["day"] = session_index["session_day"]
                found = True
                break
        if not found:
            sessions.append({
                "session_id": session_id,
                "pdf_url": session_index.get("pdf_url") or "",
                "doc_id": session_index.get("doc_id") or "",
                "day": session_index.get("session_day") or "",
            })
        current["sessions"] = sessions
        _write(path, current)


def _link_session(payload: dict):
    session_id = (payload.get("session_id") or "").strip().lower()
    trace_id = (payload.get("trace_id") or "").strip().lower()
    if not _ID_RE.fullmatch(session_id) or not _ID_RE.fullmatch(trace_id):
        return
    path = trace_dir() / "sessions" / f"{session_id}.json"
    with _lock(f"session{session_id}"):
        current_index = _read(path) or {"session_id": session_id, "pdf_url": "", "trace_ids": []}
        if payload.get("pdf_url"):
            current_index["pdf_url"] = payload["pdf_url"]
        user_id = normalize_user_id(payload.get("user_id") or "")
        if user_id:
            current_index["user_id"] = user_id
        day = normalize_session_day(payload.get("session_day") or "")
        if day:
            current_index["session_day"] = day
        if payload.get("doc_id"):
            current_index["doc_id"] = payload["doc_id"]
        ids = list(current_index.get("trace_ids") or [])
        if trace_id not in ids:
            ids.append(trace_id)
        current_index["trace_ids"] = ids
        _write(path, current_index)
    _link_user(current_index)


def _lock(trace_id: str):
    with _locks_guard:
        lock = _locks.get(trace_id)
        if lock is None:
            lock = threading.Lock()
            _locks[trace_id] = lock
        return lock


def _read(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
