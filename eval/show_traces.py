"""Print saved chat traces in the same layout used when reading a session over SSH.

From the repository, with traces under data/traces or TRACE_DIR:

    python eval/show_traces.py
    python eval/show_traces.py --session SESSION_ID
    python eval/show_traces.py --pdf e012009 --limit 50

On the rag-app VM, before this file is in the image:

    docker cp eval/show_traces.py rag-app:/tmp/show_traces.py
    docker exec rag-app python /tmp/show_traces.py --limit 20

After the image includes it:

    docker exec rag-app python /app/eval/show_traces.py --session SESSION_ID
"""
import argparse
import json
import os
from pathlib import Path


def trace_root() -> Path:
    raw = (os.getenv("TRACE_DIR") or "").strip()
    if raw:
        return Path(raw)
    return Path(__file__).resolve().parents[1] / "data" / "traces"


def load_records(root: Path) -> list[dict]:
    records = []
    if not root.is_dir():
        return records
    for path in root.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and payload.get("trace_id"):
            payload["_mtime"] = path.stat().st_mtime
            records.append(payload)
    return records


def session_order(root: Path, session_id: str) -> list[str]:
    path = root / "sessions" / f"{session_id.lower()}.json"
    if not path.is_file():
        return []
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [item for item in (index.get("trace_ids") or []) if isinstance(item, str)]


def select(records: list[dict], root: Path, session_id: str, pdf: str, user_id: str, limit: int) -> list[dict]:
    chosen = records
    if session_id:
        wanted = session_order(root, session_id)
        by_id = {item.get("trace_id"): item for item in records}
        ordered = [by_id[trace_id] for trace_id in wanted if trace_id in by_id]
        if ordered:
            chosen = ordered
        else:
            chosen = [item for item in records if (item.get("session_id") or "").lower() == session_id.lower()]
            chosen.sort(key=lambda item: item.get("_mtime") or 0)
    if user_id:
        needle = user_id.strip().lower()
        chosen = [item for item in chosen if (item.get("user_id") or "").lower() == needle]
    if pdf:
        needle = pdf.lower()
        chosen = [item for item in chosen if needle in (item.get("pdf_url") or "").lower() or needle in (item.get("doc_id") or "").lower()]
    if not session_id:
        chosen.sort(key=lambda item: item.get("_mtime") or 0)
    if limit > 0:
        chosen = chosen[-limit:]
    return chosen


def _steps(record: dict) -> str:
    spans = record.get("spans") or []
    if not spans and isinstance(record.get("stages_ms"), dict):
        spans = [{"name": name, "latency_ms": ms} for name, ms in record["stages_ms"].items()]
    parts = []
    for span in spans:
        name = span.get("name") or ""
        ms = span.get("latency_ms")
        if name:
            parts.append(f"{name} {ms}ms")
    return ", ".join(parts)


def _retrieval_line(record: dict, scores: dict) -> str:
    """Precision@K, Recall@K, and context_relevance on one line."""
    block = record.get("retrieval_at_k") if isinstance(record.get("retrieval_at_k"), dict) else {}
    k = block.get("k") or 8
    precision = block.get("precision_at_k")
    recall = block.get("recall_at_k")
    if precision is None:
        precision = scores.get("precision_at_k")
    if recall is None:
        recall = scores.get("recall_at_k")
    relevance = scores.get("context_relevance")
    return (
        f"retrieval: precision@{k}={precision if precision is not None else 'None'} "
        f"recall@{k}={recall if recall is not None else 'None'} "
        f"context_relevance={relevance if relevance is not None else 'None'}"
    )


def _chunks(record: dict) -> list[str]:
    rows = record.get("retrieved") or record.get("context") or []
    lines = []
    for row in rows:
        page = row.get("page")
        section = row.get("section") or ""
        role = row.get("doc_role") or "main"
        score = row.get("rerank_score")
        where = f"p.{page}" if page is not None else "p.?"
        if role not in {"", "main"}:
            where = f"{role} {where}"
        if section:
            where = f"{where} {section}"
        lines.append(f"  {where} rerank={score}")
    return lines


def render(records: list[dict]) -> str:
    blocks = []
    for index, record in enumerate(records, start=1):
        feedback = record.get("feedback") or {}
        vote = feedback.get("vote") if isinstance(feedback, dict) else None
        judge = record.get("judge") or {}
        if not isinstance(judge, dict):
            judge = {}
        status = (judge.get("status") or "").strip()
        reason = (judge.get("reason") or "").strip()
        judge_line = " ".join(part for part in (status, reason) if part) or "None"
        scores = judge.get("scores") or {}
        header = [
            f"--- {index}. {record.get('query') or ''}",
            "",
            (
                f"user: {record.get('user_id') or '-'}  "
                f"day: {record.get('session_day') or '-'}  "
                f"session: {record.get('session_id') or '-'}  "
                f"trace: {record.get('trace_id') or '-'}"
            ),
            f"pdf: {record.get('pdf_url') or '-'}",
            (
                f"route: {record.get('route') or '-'}  vote: {vote if vote else 'None'}  "
                f"wall_ms: {record.get('wall_ms')}"
            ),
            (
                f"tokens: {record.get('prompt_tokens') or 0} in / "
                f"{record.get('completion_tokens') or 0} out  "
                f"cost_usd: {record.get('cost_usd')}"
            ),
            f"steps: {_steps(record)}",
            f"asked: {(record.get('rewritten') or record.get('query') or '').strip()}",
            f"top_rerank_score: {record.get('top_rerank_score')}",
            _retrieval_line(record, scores),
            f"judge: {judge_line}",
            f"scores: {scores}",
            "answer:",
            record.get("answer") or "",
            "chunks:",
        ]
        header.extend(_chunks(record) or ["  (none)"])
        blocks.append("\n".join(header))
    return "\n\n".join(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print saved chat traces.")
    parser.add_argument("--session", default="", help="32-hex session id from the chat caption")
    parser.add_argument("--user", default="", help="User id typed in the sidebar")
    parser.add_argument("--pdf", default="", help="Match a PDF path or content hash")
    parser.add_argument("--limit", type=int, default=20, help="Newest traces to print. 0 prints every match.")
    parser.add_argument("--dir", default="", help="Trace directory. Defaults to TRACE_DIR or data/traces.")
    args = parser.parse_args()
    root = Path(args.dir) if args.dir else trace_root()
    records = select(load_records(root), root, args.session.strip(), args.pdf.strip(), args.user.strip(), args.limit)
    if not records:
        print(f"No traces in {root}")
        return
    print(render(records))


if __name__ == "__main__":
    main()
