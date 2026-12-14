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
    user_id text,
    session_day text,
    doc_id text,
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
    precision_at_k double precision,
    recall_at_k double precision,
    top_rerank_score double precision,
    chunk_preview jsonb,
    updated_at timestamptz DEFAULT now()
)
"""

_UPSERT = """
INSERT INTO chat_turns (
    trace_id, session_id, user_id, session_day, doc_id, pdf_url, query, route, wall_ms, spans,
    prompt_tokens, completion_tokens, cost_usd, cost_model,
    input_usd_per_million, output_usd_per_million, vote,
    faithfulness, answer_relevancy, context_relevance, precision_at_k, recall_at_k,
    top_rerank_score, chunk_preview, updated_at
) VALUES (
    %(trace_id)s, %(session_id)s, %(user_id)s, %(session_day)s, %(doc_id)s, %(pdf_url)s, %(query)s, %(route)s, %(wall_ms)s, %(spans)s,
    %(prompt_tokens)s, %(completion_tokens)s, %(cost_usd)s, %(cost_model)s,
    %(input_usd_per_million)s, %(output_usd_per_million)s, %(vote)s,
    %(faithfulness)s, %(answer_relevancy)s, %(context_relevance)s, %(precision_at_k)s, %(recall_at_k)s,
    %(top_rerank_score)s, %(chunk_preview)s, now()
)
ON CONFLICT (trace_id) DO UPDATE SET
    session_id = COALESCE(EXCLUDED.session_id, chat_turns.session_id),
    user_id = COALESCE(EXCLUDED.user_id, chat_turns.user_id),
    session_day = COALESCE(EXCLUDED.session_day, chat_turns.session_day),
    doc_id = COALESCE(EXCLUDED.doc_id, chat_turns.doc_id),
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
    precision_at_k = COALESCE(EXCLUDED.precision_at_k, chat_turns.precision_at_k),
    recall_at_k = COALESCE(EXCLUDED.recall_at_k, chat_turns.recall_at_k),
    top_rerank_score = COALESCE(EXCLUDED.top_rerank_score, chat_turns.top_rerank_score),
    chunk_preview = COALESCE(EXCLUDED.chunk_preview, chat_turns.chunk_preview),
    updated_at = now()
"""


_INGEST_READY = False

_INGEST_DDL = """
CREATE TABLE IF NOT EXISTS pdf_ingests (
    ingest_id text PRIMARY KEY,
    content_hash text,
    pdf_url text,
    user_id text,
    cache_hit boolean,
    parser text,
    chunk_count integer,
    element_count integer,
    figures_sent integer,
    figures_kept integer,
    wall_ms double precision,
    spans jsonb,
    prompt_tokens integer,
    completion_tokens integer,
    embed_chars integer,
    embed_tokens integer,
    chat_cost_usd double precision,
    embed_cost_usd double precision,
    cost_usd double precision,
    error text,
    updated_at timestamptz DEFAULT now()
)
"""

_INGEST_UPSERT = """
INSERT INTO pdf_ingests (
    ingest_id, content_hash, pdf_url, user_id, cache_hit, parser, chunk_count, element_count,
    figures_sent, figures_kept, wall_ms, spans, prompt_tokens, completion_tokens,
    embed_chars, embed_tokens, chat_cost_usd, embed_cost_usd, cost_usd, error, updated_at
) VALUES (
    %(ingest_id)s, %(content_hash)s, %(pdf_url)s, %(user_id)s, %(cache_hit)s, %(parser)s, %(chunk_count)s, %(element_count)s,
    %(figures_sent)s, %(figures_kept)s, %(wall_ms)s, %(spans)s, %(prompt_tokens)s, %(completion_tokens)s,
    %(embed_chars)s, %(embed_tokens)s, %(chat_cost_usd)s, %(embed_cost_usd)s, %(cost_usd)s, %(error)s, now()
)
ON CONFLICT (ingest_id) DO UPDATE SET
    content_hash = COALESCE(EXCLUDED.content_hash, pdf_ingests.content_hash),
    pdf_url = COALESCE(EXCLUDED.pdf_url, pdf_ingests.pdf_url),
    user_id = COALESCE(EXCLUDED.user_id, pdf_ingests.user_id),
    cache_hit = EXCLUDED.cache_hit,
    parser = COALESCE(EXCLUDED.parser, pdf_ingests.parser),
    chunk_count = COALESCE(EXCLUDED.chunk_count, pdf_ingests.chunk_count),
    element_count = COALESCE(EXCLUDED.element_count, pdf_ingests.element_count),
    figures_sent = COALESCE(EXCLUDED.figures_sent, pdf_ingests.figures_sent),
    figures_kept = COALESCE(EXCLUDED.figures_kept, pdf_ingests.figures_kept),
    wall_ms = COALESCE(EXCLUDED.wall_ms, pdf_ingests.wall_ms),
    spans = COALESCE(EXCLUDED.spans, pdf_ingests.spans),
    prompt_tokens = COALESCE(EXCLUDED.prompt_tokens, pdf_ingests.prompt_tokens),
    completion_tokens = COALESCE(EXCLUDED.completion_tokens, pdf_ingests.completion_tokens),
    embed_chars = COALESCE(EXCLUDED.embed_chars, pdf_ingests.embed_chars),
    embed_tokens = COALESCE(EXCLUDED.embed_tokens, pdf_ingests.embed_tokens),
    chat_cost_usd = COALESCE(EXCLUDED.chat_cost_usd, pdf_ingests.chat_cost_usd),
    embed_cost_usd = COALESCE(EXCLUDED.embed_cost_usd, pdf_ingests.embed_cost_usd),
    cost_usd = COALESCE(EXCLUDED.cost_usd, pdf_ingests.cost_usd),
    error = COALESCE(EXCLUDED.error, pdf_ingests.error),
    updated_at = now()
"""


def upsert_ingest(payload: dict) -> None:
    """One row per PDF open. Same database as chat_turns. A failure does not stop parsing."""
    url = (os.getenv("TRACE_DATABASE_URL") or "").strip()
    if not url or not payload.get("ingest_id"):
        return
    try:
        import psycopg
        from psycopg.types.json import Json
    except ImportError:
        print("WARNING: psycopg is not installed, so this ingest stayed in the JSON file.")
        return
    row = {
        "ingest_id": payload.get("ingest_id"),
        "content_hash": payload.get("content_hash") or None,
        "pdf_url": payload.get("pdf_url") or None,
        "user_id": payload.get("user_id") or None,
        "cache_hit": bool(payload.get("cache_hit")),
        "parser": payload.get("parser") or None,
        "chunk_count": payload.get("chunk_count"),
        "element_count": payload.get("element_count"),
        "figures_sent": payload.get("figures_sent"),
        "figures_kept": payload.get("figures_kept"),
        "wall_ms": payload.get("wall_ms"),
        "spans": Json(payload.get("spans") or []),
        "prompt_tokens": payload.get("prompt_tokens"),
        "completion_tokens": payload.get("completion_tokens"),
        "embed_chars": payload.get("embed_chars"),
        "embed_tokens": payload.get("embed_tokens"),
        "chat_cost_usd": payload.get("chat_cost_usd"),
        "embed_cost_usd": payload.get("embed_cost_usd"),
        "cost_usd": payload.get("cost_usd"),
        "error": payload.get("error") or None,
    }
    global _INGEST_READY
    with psycopg.connect(url, connect_timeout=3) as conn:
        if not _INGEST_READY:
            conn.execute(_INGEST_DDL)
            conn.execute("ALTER TABLE pdf_ingests ADD COLUMN IF NOT EXISTS user_id text")
            conn.execute("CREATE INDEX IF NOT EXISTS pdf_ingests_content_hash ON pdf_ingests (content_hash)")
            _INGEST_READY = True
        conn.execute(_INGEST_UPSERT, row)


def delete_user_turns(user_id: str, pdf_url: str, doc_id: str = "", session_ids: list | None = None) -> int:
    """Delete this user's chat rows for one paper. A missing database returns 0."""
    url = (os.getenv("TRACE_DATABASE_URL") or "").strip()
    user_id = (user_id or "").strip()
    if not url or not user_id:
        return 0
    try:
        import psycopg
    except ImportError:
        print("WARNING: psycopg is not installed, so chat rows were not deleted from Postgres.")
        return 0
    ids = [item for item in (session_ids or []) if item]
    try:
        with psycopg.connect(url, connect_timeout=3) as conn:
            cursor = conn.execute(
                """
                DELETE FROM chat_turns
                WHERE user_id = %s
                  AND (
                    pdf_url = %s
                    OR (%s <> '' AND doc_id = %s)
                    OR session_id = ANY(%s)
                  )
                """,
                (user_id, pdf_url or "", doc_id or "", doc_id or "", ids),
            )
            return int(cursor.rowcount or 0)
    except Exception as exc:
        print(f"WARNING: chat rows for {user_id} were not deleted ({exc}).")
        return 0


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
    ranked = payload.get("retrieval_at_k") or {}
    feedback = payload.get("feedback") or {}
    quality = payload.get("retrieval_quality") or {}
    precision = ranked.get("precision_at_k")
    recall = ranked.get("recall_at_k")
    if precision is None:
        precision = scores.get("precision_at_k")
    if recall is None:
        recall = scores.get("recall_at_k")
    row = {
        "trace_id": payload.get("trace_id"),
        "session_id": payload.get("session_id") or None,
        "user_id": payload.get("user_id") or None,
        "session_day": payload.get("session_day") or None,
        "doc_id": payload.get("doc_id") or None,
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
        "precision_at_k": precision,
        "recall_at_k": recall,
        "top_rerank_score": payload.get("top_rerank_score"),
        "chunk_preview": Json(quality.get("previews") or []),
    }
    global _READY
    with psycopg.connect(url, connect_timeout=3) as conn:
        if not _READY:
            conn.execute(_DDL)
            conn.execute("ALTER TABLE chat_turns ADD COLUMN IF NOT EXISTS user_id text")
            conn.execute("ALTER TABLE chat_turns ADD COLUMN IF NOT EXISTS session_day text")
            conn.execute("ALTER TABLE chat_turns ADD COLUMN IF NOT EXISTS doc_id text")
            conn.execute("ALTER TABLE chat_turns ADD COLUMN IF NOT EXISTS precision_at_k double precision")
            conn.execute("ALTER TABLE chat_turns ADD COLUMN IF NOT EXISTS recall_at_k double precision")
            conn.execute("CREATE INDEX IF NOT EXISTS chat_turns_user_id ON chat_turns (user_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS chat_turns_doc_id ON chat_turns (doc_id)")
            _READY = True
        conn.execute(_UPSERT, row)
