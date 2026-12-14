"""Print the LangGraph nodes stored on each chat trace.

Same filters as show_traces.py. This reads the JSON file on the VM. It does
not call LangSmith and it does not print an API key.

    python eval/show_langsmith.py --session SESSION_ID

On rag-app:

    docker exec rag-app python /app/eval/show_langsmith.py --limit 20

langsmith=on means that run was also sent to the LangSmith project named on
the line. langsmith=off means only this file has the run.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from show_traces import _retrieval_line, load_records, select, trace_root


def _nodes(record: dict) -> list[str]:
    lines = []
    for node in record.get("graph") or []:
        name = node.get("node") or ""
        if not name:
            continue
        ms = node.get("latency_ms")
        detail = node.get("detail") or ""
        lines.append(f"  {name} {ms}ms {detail}".rstrip())
    return lines


def _top_chunks(record: dict) -> list[str]:
    rows = list(record.get("retrieved") or record.get("context") or [])
    rows.sort(key=lambda row: row.get("rank") if isinstance(row.get("rank"), int) else 10**9)
    block = record.get("retrieval_at_k") if isinstance(record.get("retrieval_at_k"), dict) else {}
    cutoff = int(block.get("k") or 8)
    lines = []
    for row in rows[:cutoff]:
        page = row.get("page")
        section = row.get("section") or ""
        score = row.get("rerank_score")
        where = f"p.{page}" if page is not None else "p.?"
        if section:
            where = f"{where} {section}"
        preview = (row.get("text") or "").replace("\n", " ")[:160]
        lines.append(f"  {where} rerank={score} {preview}".rstrip())
    return lines


def render(records: list[dict]) -> str:
    blocks = []
    for index, record in enumerate(records, start=1):
        judge = record.get("judge") if isinstance(record.get("judge"), dict) else {}
        scores = judge.get("scores") if isinstance(judge.get("scores"), dict) else {}
        project = record.get("langsmith_project") or ""
        langsmith = record.get("langsmith") or "off"
        exported = f"langsmith={langsmith}"
        if langsmith == "on" and project:
            exported = f"{exported} project={project}"
        lines = [
            f"--- {index}. {record.get('query') or ''}",
            "",
            f"trace: {record.get('trace_id') or '-'}  session: {record.get('session_id') or '-'}",
            f"runtime: {record.get('graph_runtime') or 'sequential'}  {exported}",
            f"asked: {(record.get('rewritten') or record.get('query') or '').strip()}",
            _retrieval_line(record, scores),
            "nodes:",
        ]
        lines.extend(_nodes(record) or ["  (none)"])
        lines.append("top chunks:")
        lines.extend(_top_chunks(record) or ["  (none)"])
        lines.append("answer:")
        lines.append(record.get("answer") or "")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the LangGraph nodes saved on each trace.")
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
