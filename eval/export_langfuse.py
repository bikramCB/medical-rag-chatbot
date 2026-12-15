"""Copy saved chat traces into Langfuse.

The JSON files stay what show_traces.py prints. This sends the same user,
day, session, steps, chunks, vote, and scores. A trace id is reused, so
running it again updates that trace instead of making a second one.

    python eval/export_langfuse.py --user bikimj03
    python eval/export_langfuse.py --session SESSION_ID

On rag-app, after LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are in the container:

    docker exec rag-app python /app/eval/export_langfuse.py --user bikimj03
    docker exec rag-app python /app/eval/export_langfuse.py --session SESSION_ID
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
for candidate in (ROOT / "chatwithpdf" / "src", ROOT / "src"):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))

from show_traces import load_records, select, trace_root


def _load_dotenv() -> None:
    """Fill missing keys from a local .env. The container already has them."""
    import os
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        return
    for path in (ROOT / ".env", ROOT / "chatwithpdf" / "src" / ".env"):
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text or text.startswith("#") or "=" not in text:
                continue
            name, value = text.split("=", 1)
            name = name.strip()
            if name.startswith("LANGFUSE_") and not os.getenv(name):
                os.environ[name] = value.strip().strip('"').strip("'")


def main() -> int:
    parser = argparse.ArgumentParser(description="Copy saved traces to Langfuse.")
    parser.add_argument("--session", default="", help="32-hex session id from the chat caption")
    parser.add_argument("--user", default="", help="User id typed in the sidebar")
    parser.add_argument("--pdf", default="", help="Match a PDF path or content hash")
    parser.add_argument("--limit", type=int, default=0, help="Newest traces to send. 0 sends every match.")
    parser.add_argument("--dir", default="", help="Trace directory. Defaults to TRACE_DIR or data/traces.")
    args = parser.parse_args()
    _load_dotenv()
    from langfuse_export import export_saved

    root = Path(args.dir) if args.dir else trace_root()
    records = select(load_records(root), root, args.session.strip(), args.pdf.strip(), args.user.strip(), args.limit)
    if not records:
        print(f"No traces matched under {root}.")
        return 0
    failed = 0
    for record in records:
        error = export_saved(record, wait=True)
        user = record.get("user_id") or "-"
        day = record.get("session_day") or "-"
        session = record.get("session_id") or "-"
        trace_id = record.get("trace_id") or "-"
        if error:
            failed += 1
            print(f"failed user={user} day={day} session={session} trace={trace_id} {error}")
        else:
            print(f"sent user={user} day={day} session={session} trace={trace_id}")
    print(f"{len(records) - failed} sent, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
