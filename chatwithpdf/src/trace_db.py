"""One Postgres row per question.

The JSON file stays the record written on the request path. This copy exists
so a developer can query the same row while a session is still open. A database
outage must not change the chat answer.
"""
import os

_READY = False

_DDL = """
CREATE TABLE IF NOT EXISTS chat_turns (
    trace_id text PRIMARY KEY,
    session_id text,
    pdf_url text,
    query text,
    route text,
    wall_ms double precision,
    spans jsonb,
    prompt_tokens integer,
    completion_tokens integer,
    cost_usd double precision,
    cost_model text,
    input_usd_per_million double precision,
    output_usd_per_million double precision,
    vote text,
    faithfulness double precision,
    answer_relevancy double precision,
    context_relevance double precision,
    top_rerank_score double precision,
    chunk_preview jsonb,
    updated_at timestamptz DEFAULT now()
)
"""

_UPSERT = """
INSERT INTO chat_turns (
    trace_id, session_id, pdf_url, query, route, wall_ms, spans,
    prompt_tokens, completion_tokens, cost_usd, cost_model,
    input_usd_per_million, output_usd_per_million, vote,
    faithfulness, answer_relevancy, context_relevance,
    top_rerank_score, chunk_preview, updated_at
) VALUES (
    %(trace_id)s, %(session_id)s, %(pdf_url)s, %(query)s, %(route)s, %(wall_ms)s, %(spans)s,
    %(prompt_tokens)s, %(completion_tokens)s, %(cost_usd)s, %(cost_model)s,
    %(input_usd_per_million)s, %(output_usd_per_million)s, %(vote)s,
    %(faithfulness)s, %(answer_relevancy)s, %(context_relevance)s,
    %(top_rerank_score)s, %(chunk_preview)s, now()
)
ON CONFLICT (trace_id) DO UPDATE SET
    session_id = COALESCE(EXCLUDED.session_id, chat_turns.session_id),
    pdf_url = COALESCE(EXCLUDED.pdf_url, chat_turns.pdf_url),
    query = COALESCE(EXCLUDED.query, chat_turns.query),
    route = COALESCE(EXCLUDED.route, chat_turns.route),
    wall_ms = COALESCE(EXCLUDED.wall_ms, chat_turns.wall_ms),
    spans = COALESCE(EXCLUDED.spans, chat_turns.spans),
    prompt_tokens = COALESCE(EXCLUDED.prompt_tokens, chat_turns.prompt_tokens),
    completion_tokens = COALESCE(EXCLUDED.completion_tokens, chat_turns.completion_tokens),
    cost_usd = COALESCE(EXCLUDED.cost_usd, chat_turns.cost_usd),
    cost_model = COALESCE(EXCLUDED.cost_model, chat_turns.cost_model),
    input_usd_per_million = COALESCE(EXCLUDED.input_usd_per_million, chat_turns.input_usd_per_million),
    output_usd_per_million = COALESCE(EXCLUDED.output_usd_per_million, chat_turns.output_usd_per_million),
    vote = COALESCE(EXCLUDED.vote, chat_turns.vote),
    faithfulness = COALESCE(EXCLUDED.faithfulness, chat_turns.faithfulness),
    answer_relevancy = COALESCE(EXCLUDED.answer_relevancy, chat_turns.answer_relevancy),
    context_relevance = COALESCE(EXCLUDED.context_relevance, chat_turns.context_relevance),
    top_rerank_score = COALESCE(EXCLUDED.top_rerank_score, chat_turns.top_rerank_score),
    chunk_preview = COALESCE(EXCLUDED.chunk_preview, chat_turns.chunk_preview),
    updated_at = now()
"""


def upsert_turn(payload: dict) -> None:
    url = (os.getenv("TRACE_DATABASE_URL") or "").strip()
    if not url or not payload.get("trace_id"):
        return
    try:
        import psycopg
        from psycopg.types.json import Json
    except ImportError:
        print("WARNING: psycopg is not installed, so this trace stayed in the JSON file.")
        return
    scores = (payload.get("judge") or {}).get("scores") or {}
    feedback = payload.get("feedback") or {}
    quality = payload.get("retrieval_quality") or {}
    row = {
        "trace_id": payload.get("trace_id"),
        "session_id": payload.get("session_id") or None,
        "pdf_url": payload.get("pdf_url") or None,
        "query": payload.get("query") or None,
        "route": payload.get("route") or None,
        "wall_ms": payload.get("wall_ms"),
        "spans": Json(payload.get("spans") or []),
        "prompt_tokens": payload.get("prompt_tokens"),
        "completion_tokens": payload.get("completion_tokens"),
        "cost_usd": payload.get("cost_usd"),
        "cost_model": payload.get("cost_model"),
        "input_usd_per_million": payload.get("input_usd_per_million"),
        "output_usd_per_million": payload.get("output_usd_per_million"),
        "vote": feedback.get("vote") or None,
        "faithfulness": scores.get("faithfulness"),
        "answer_relevancy": scores.get("answer_relevancy"),
        "context_relevance": scores.get("context_relevance"),
        "top_rerank_score": payload.get("top_rerank_score"),
        "chunk_preview": Json(quality.get("previews") or []),
    }
    global _READY
    with psycopg.connect(url, connect_timeout=3) as conn:
        if not _READY:
            conn.execute(_DDL)
            _READY = True
        conn.execute(_UPSERT, row)
