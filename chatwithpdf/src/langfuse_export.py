"""Copy one finished chat trace to Langfuse.

The JSON file and Postgres row stay the record show_traces.py prints.
Langfuse receives the same id, user, session, day, step timings, retrieved
chunks, vote, and judge scores. Langfuse Cloud accepts this on the
OpenTelemetry endpoint. No keys means nothing is sent.
"""
import base64
import json
import os
import threading
import uuid
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

_STEP_TYPES = {
    "embed": "embedding",
    "hybrid_search": "retriever",
    "rerank": "retriever",
    "guardrail": "guardrail",
    "generate": "generation",
    "route": "span",
    "rewrite": "span",
}


def enabled() -> bool:
    return bool(_secret_key() and _project_id())


def mark(session) -> None:
    """Record whether this process will copy the trace. Never raises."""
    try:
        session.langfuse = "on" if enabled() else "off"
    except Exception:
        return


def export_chat(session, payload: dict) -> None:
    """Send the finished question. A Langfuse outage does not change the answer."""
    if not enabled() or session is None or not isinstance(payload, dict):
        return
    try:
        spans, scores = _from_session(session, payload)
    except Exception as exc:
        print(f"WARNING: Langfuse trace was not built ({exc}).")
        return
    _send_later(spans, scores)


def export_saved(payload: dict, wait: bool = True) -> str:
    """Send one trace that is already on disk. Used to copy a day into Langfuse."""
    if not enabled():
        return "Langfuse keys are not set"
    if not isinstance(payload, dict) or not payload.get("trace_id"):
        return "trace has no id"
    try:
        spans, scores = _from_saved(payload)
    except Exception as exc:
        return f"trace was not built ({exc})"
    if wait:
        return _deliver(spans, scores)
    _send_later(spans, scores)
    return ""


def export_score(trace_id: str, name: str, value, comment: str = "") -> None:
    if not enabled() or not trace_id or not name or value is None:
        return
    try:
        number = float(value)
    except (TypeError, ValueError):
        return
    score = {"traceId": trace_id, "name": name, "value": number, "dataType": "NUMERIC"}
    if comment:
        score["comment"] = comment[:500]
    _send_later([], [score])


def export_scores(trace_id: str, scores: dict) -> None:
    if not isinstance(scores, dict):
        return
    for name, value in scores.items():
        export_score(trace_id, name, value)


def _from_session(session, payload: dict):
    trace_id = payload.get("trace_id") or getattr(session, "id", "")
    started = datetime.now(timezone.utc) - timedelta(milliseconds=float(payload.get("wall_ms") or 0))
    steps = []
    cursor = started
    for item in list(getattr(session, "span_log", None) or []):
        name = item.get("name") or ""
        if not name:
            continue
        latency = float(item.get("latency_ms") or 0)
        span_start = _parse_time(item.get("started_at")) or cursor
        span_end = span_start + timedelta(milliseconds=latency)
        steps.append({
            "name": name,
            "start": span_start,
            "end": span_end,
            "latency_ms": round(latency, 1),
            "output": item.get("output"),
        })
        cursor = span_end
    return _package(trace_id, payload, started, cursor, steps)


def _from_saved(payload: dict):
    trace_id = payload["trace_id"]
    wall = float(payload.get("wall_ms") or 0)
    ended = _ended_at(payload)
    started = ended - timedelta(milliseconds=wall)
    stages = payload.get("stages_ms") if isinstance(payload.get("stages_ms"), dict) else {}
    order = ["route", "rewrite", "embed", "hybrid_search", "rerank", "generate", "guardrail"]
    names = [name for name in order if name in stages]
    names.extend(name for name in stages if name not in names)
    chunks = _chunk_output(payload.get("retrieved") or payload.get("context") or [])
    cursor = started
    steps = []
    for name in names:
        latency = float(stages.get(name) or 0)
        span_end = cursor + timedelta(milliseconds=latency)
        steps.append({
            "name": name,
            "start": cursor,
            "end": span_end,
            "latency_ms": round(latency, 1),
            "output": chunks if name == "rerank" and chunks else None,
        })
        cursor = span_end
    if chunks and "rerank" not in stages:
        steps.append({
            "name": "retrieved",
            "start": cursor,
            "end": cursor,
            "latency_ms": 0,
            "output": chunks,
        })
    return _package(trace_id, payload, started, cursor if steps else ended, steps)


def _package(trace_id, payload, started, ended, steps):
    root_id = uuid.uuid4().hex[:16]
    spans = [_span(
        trace_id,
        root_id,
        "",
        "medical-rag-chat",
        started,
        ended,
        payload,
        observation_type="chain",
        observation_input=payload.get("query") or "",
        observation_output=payload.get("answer") or "",
    )]
    for step in steps:
        spans.append(_span(
            trace_id,
            uuid.uuid4().hex[:16],
            root_id,
            step["name"],
            step["start"],
            step["end"],
            payload,
            observation_type=_STEP_TYPES.get(step["name"], "span"),
            observation_output=step.get("output"),
            latency_ms=step.get("latency_ms"),
        ))
    return _otlp(spans), _scores(trace_id, payload)


def _span(trace_id, span_id, parent_id, name, start, end, payload, observation_type, observation_input=None, observation_output=None, latency_ms=None):
    if end < start:
        end = start
    attributes = [
        _string("langfuse.trace.name", "medical-rag-chat"),
        _string("langfuse.observation.type", observation_type),
        _tags(_trace_tags(payload)),
    ]
    user_id = payload.get("user_id") or ""
    session_id = payload.get("session_id") or ""
    if user_id:
        attributes.append(_string("langfuse.user.id", user_id))
    if session_id:
        attributes.append(_string("langfuse.session.id", session_id))
    for key, value in _metadata(payload).items():
        if value is None or value == "":
            continue
        attributes.append(_string(f"langfuse.trace.metadata.{key}", value))
    if latency_ms is not None:
        attributes.append(_string("langfuse.observation.metadata.latency_ms", latency_ms))
    if observation_input is not None:
        attributes.append(_string("langfuse.observation.input", observation_input))
    if observation_output is not None:
        rendered = observation_output
        if not isinstance(rendered, str):
            rendered = json.dumps(rendered, default=str)
        attributes.append(_string("langfuse.observation.output", rendered))
    if name == "generate":
        usage = {
            "input": int(payload.get("prompt_tokens") or 0),
            "output": int(payload.get("completion_tokens") or 0),
        }
        usage["total"] = usage["input"] + usage["output"]
        attributes.append(_string("langfuse.observation.usage_details", json.dumps(usage)))
        if payload.get("cost_usd") is not None:
            attributes.append(_string("langfuse.observation.cost_details", json.dumps({"total": payload.get("cost_usd")})))
    body = {
        "traceId": trace_id,
        "spanId": span_id,
        "name": name,
        "kind": 1,
        "startTimeUnixNano": _nano(start),
        "endTimeUnixNano": _nano(end),
        "attributes": [item for item in attributes if item],
    }
    if parent_id:
        body["parentSpanId"] = parent_id
    return body


def _otlp(spans: list) -> dict:
    return {
        "resourceSpans": [{
            "resource": {"attributes": [_string("service.name", "medical-rag")]},
            "scopeSpans": [{"scope": {"name": "medical-rag"}, "spans": spans}],
        }]
    }


def _metadata(payload: dict) -> dict:
    metadata = {
        "pdf": payload.get("pdf_url") or "",
        "doc_id": payload.get("doc_id") or "",
        "route": payload.get("route") or "",
        "rewritten": payload.get("rewritten") or "",
        "session_day": payload.get("session_day") or "",
        "cost_usd": payload.get("cost_usd"),
        "prompt_tokens": payload.get("prompt_tokens") or 0,
        "completion_tokens": payload.get("completion_tokens") or 0,
        "top_rerank_score": payload.get("top_rerank_score"),
        "graph_runtime": payload.get("graph_runtime") or "",
    }
    ranked = payload.get("retrieval_at_k") if isinstance(payload.get("retrieval_at_k"), dict) else {}
    if ranked.get("precision_at_k") is not None:
        metadata["precision_at_k"] = ranked.get("precision_at_k")
        metadata["recall_at_k"] = ranked.get("recall_at_k")
    return metadata


def _scores(trace_id: str, payload: dict) -> list:
    ranked = payload.get("retrieval_at_k") if isinstance(payload.get("retrieval_at_k"), dict) else {}
    judge = payload.get("judge") if isinstance(payload.get("judge"), dict) else {}
    scores = dict(judge.get("scores") or {})
    for name in ("precision_at_k", "recall_at_k"):
        if ranked.get(name) is not None and scores.get(name) is None:
            scores[name] = ranked[name]
    feedback = payload.get("feedback") if isinstance(payload.get("feedback"), dict) else {}
    vote = (feedback.get("vote") or "").strip().lower()
    if vote in {"up", "down"}:
        scores["user_vote"] = 1 if vote == "up" else 0
    events = []
    for name, value in scores.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        item = {"traceId": trace_id, "name": name, "value": number, "dataType": "NUMERIC"}
        if name == "user_vote" and feedback.get("comment"):
            item["comment"] = str(feedback.get("comment"))[:500]
        events.append(item)
    return events


def _chunk_output(rows) -> list:
    compact = []
    for row in list(rows or []):
        if not isinstance(row, dict):
            continue
        compact.append({
            "rank": row.get("rank"),
            "page": row.get("page"),
            "section": row.get("section") or "",
            "doc_role": row.get("doc_role") or "main",
            "rerank_score": row.get("rerank_score"),
            "text": (row.get("text") or "")[:240],
        })
    return compact


def _string(key: str, value) -> dict:
    return {"key": key, "value": {"stringValue": str(value)}}


def _trace_tags(payload: dict) -> list:
    """Day tag is how a user filters one calendar day in the Langfuse trace list."""
    tags = ["medical-rag"]
    day = payload.get("session_day") or ""
    if day:
        tags.append(f"day:{day}")
    return tags


def _tags(values: list) -> dict:
    return {
        "key": "langfuse.trace.tags",
        "value": {"arrayValue": {"values": [{"stringValue": item} for item in values]}},
    }


def _send_later(spans: list, scores: list) -> None:
    threading.Thread(target=_deliver, args=(spans, scores), daemon=True, name="langfuse").start()


def _deliver(spans: list, scores: list) -> str:
    error = _post_otel(spans) if spans else ""
    if error:
        return error
    problems = []
    for score in scores:
        failed = _post_score(score)
        if failed:
            problems.append(failed)
    return "; ".join(problems)


def _post_otel(body: dict) -> str:
    if not body:
        return ""
    return _post_json("/api/public/otel/v1/traces", body, otel=True)


def _post_score(score: dict) -> str:
    return _post_json("/api/public/scores", score, otel=True)


def _post_json(path: str, body: dict, otel: bool) -> str:
    host = (_host() or "https://cloud.langfuse.com").rstrip("/")
    # Project keys from the Langfuse dialog are a public/secret pair. The API
    # accepts that pair as Basic auth. The public key is not the project id.
    headers = {
        "Authorization": _basic_auth(),
        "x-langfuse-public-key": _public_key(),
        "Content-Type": "application/json",
    }
    if otel:
        headers["x-langfuse-ingestion-version"] = "4"
    request = urllib.request.Request(
        f"{host}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            response.read()
        return ""
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:240]
        message = f"HTTP {exc.code} {detail}".strip()
        print(f"WARNING: Langfuse did not accept the trace ({message}).")
        return message
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        message = str(exc)
        print(f"WARNING: Langfuse did not accept the trace ({message}).")
        return message


def _secret_key() -> str:
    return (os.getenv("LANGFUSE_SECRET_KEY") or "").strip()


def _public_key() -> str:
    return (os.getenv("LANGFUSE_PUBLIC_KEY") or "").strip()


def _project_id() -> str:
    return _public_key()


def _basic_auth() -> str:
    token = base64.b64encode(f"{_public_key()}:{_secret_key()}".encode("utf-8")).decode("ascii")
    return f"Basic {token}"


def _host() -> str:
    return (os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or "").strip()


def _nano(moment: datetime) -> str:
    return str(int(moment.timestamp() * 1_000_000_000))


def _ended_at(payload: dict) -> datetime:
    mtime = payload.get("_mtime")
    if isinstance(mtime, (int, float)) and mtime > 0:
        return datetime.fromtimestamp(mtime, tz=timezone.utc)
    day = payload.get("session_day") or ""
    try:
        return datetime.fromisoformat(day).replace(tzinfo=timezone.utc) + timedelta(hours=12)
    except ValueError:
        return datetime.now(timezone.utc)


def _parse_time(value):
    if not value or not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
