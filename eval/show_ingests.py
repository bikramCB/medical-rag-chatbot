"""Print PDF open records: hash, latency, and Vertex cost.

    python eval/show_ingests.py
    python eval/show_ingests.py --hash CONTENT_HASH
    python eval/show_ingests.py --pdf e012009

On the rag-app VM:

    docker cp eval/show_ingests.py rag-app:/tmp/show_ingests.py
    docker exec rag-app python /tmp/show_ingests.py --limit 20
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


def load_events(root: Path) -> list[dict]:
    folder = root / "indexes" / "events"
    records = []
    if not folder.is_dir():
        return records
    for path in folder.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and payload.get("ingest_id"):
            payload["_mtime"] = path.stat().st_mtime
            records.append(payload)
    records.sort(key=lambda item: item.get("_mtime") or 0)
    return records


def render(records: list[dict]) -> str:
    blocks = []
    for index, record in enumerate(records, start=1):
        spans = record.get("spans") or []
        steps = ", ".join(
            f"{span.get('name')} {span.get('latency_ms')}ms"
            for span in spans
            if span.get("name")
        )
        blocks.append("\n".join([
            f"--- {index}. {record.get('pdf_url') or ''}",
            f"hash: {record.get('content_hash') or '-'}  user: {record.get('user_id') or '-'}  cache_hit: {bool(record.get('cache_hit'))}  parser: {record.get('parser') or '-'}",
            (
                f"chunks: {record.get('chunk_count')}  elements: {record.get('element_count')}  "
                f"figures: {record.get('figures_kept')}/{record.get('figures_sent')}"
            ),
            f"wall_ms: {record.get('wall_ms')}",
            f"steps: {steps}",
            (
                f"gemini: {record.get('prompt_tokens') or 0} in / {record.get('completion_tokens') or 0} out  "
                f"chat_cost_usd: {record.get('chat_cost_usd')}"
            ),
            (
                f"embed_chars: {record.get('embed_chars') or 0}  embed_tokens: {record.get('embed_tokens') or 0}  "
                f"embed_cost_usd: {record.get('embed_cost_usd')}"
            ),
            f"cost_usd: {record.get('cost_usd')}",
            f"error: {record.get('error') or '-'}",
        ]))
    return "\n\n".join(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print PDF ingest records.")
    parser.add_argument("--hash", default="", help="SHA256 of the PDF bytes")
    parser.add_argument("--pdf", default="", help="Match a PDF path")
    parser.add_argument("--limit", type=int, default=20, help="Newest opens to print. 0 prints every match.")
    parser.add_argument("--dir", default="", help="Trace directory. Defaults to TRACE_DIR or data/traces.")
    args = parser.parse_args()
    root = Path(args.dir) if args.dir else trace_root()
    chosen = load_events(root)
    if args.hash:
        needle = args.hash.strip().lower()
        chosen = [item for item in chosen if needle in (item.get("content_hash") or "").lower()]
    if args.pdf:
        needle = args.pdf.strip().lower()
        chosen = [item for item in chosen if needle in (item.get("pdf_url") or "").lower()]
    if args.limit > 0:
        chosen = chosen[-args.limit:]
    if not chosen:
        print(f"No ingest records in {root / 'indexes' / 'events'}")
        return
    print(render(chosen))


if __name__ == "__main__":
    main()
