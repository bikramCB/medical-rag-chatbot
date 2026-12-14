"""Run the golden questions through the chatbot and score the saved traces.

From the repository root, with the API dependencies and Ragas installed:

    pip install -r requirements-eval.txt
    python eval/run_offline.py

A row runs only when both pdf_url and question are filled in.
reference_answer turns on context recall and context precision.
reference_pages turns on Precision@K and Recall@K next to context_relevance.
The default file is eval/golden.jsonl.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "chatwithpdf" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def load_golden(path: Path) -> list[dict]:
    rows = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number} is not an object")
        pdf_url = (row.get("pdf_url") or "").strip()
        question = (row.get("question") or "").strip()
        if not pdf_url or not question:
            continue
        row["pdf_url"] = pdf_url
        row["question"] = question
        row["reference_answer"] = (row.get("reference_answer") or "").strip()
        rows.append(row)
    return rows


def run(path: Path) -> int:
    from eval_judge import score_trace
    from observability import update_trace
    from pdf_chatbot_api_format import PaperChatBot

    rows = load_golden(path)
    if not rows:
        print(f"No runnable rows in {path}. Set pdf_url and question on each line you want scored.")
        return 0

    bots = {}
    failures = 0
    for row in rows:
        pdf_url = row["pdf_url"]
        label = row.get("id") or row["question"][:80]
        print(f"\n--- {label} ---")
        try:
            bot = bots.get(pdf_url)
            if bot is None:
                bot = PaperChatBot(pdf_url)
                bots[pdf_url] = bot
            result = bot.chat(row["question"])
            trace_id = result.get("trace_id") or ""
            if not trace_id:
                raise RuntimeError("chat() did not return a trace_id")
            fields = {"golden_id": row.get("id") or ""}
            if row["reference_answer"]:
                fields["reference_answer"] = row["reference_answer"]
            pages = row.get("reference_pages") or []
            if pages:
                fields["reference_pages"] = pages
            update_trace(trace_id, **fields)
            scored = score_trace(trace_id, "offline", reference=row["reference_answer"])
            print(f"{label}: {scored.get('status')} {scored.get('scores') or scored.get('error')}")
            if scored.get("status") == "error":
                failures += 1
        except Exception as exc:
            failures += 1
            print(f"{label}: failed ({exc})")
    print(f"\nScored {len(rows) - failures} of {len(rows)} questions.")
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description="Score golden questions with the full Ragas set.")
    parser.add_argument(
        "golden",
        nargs="?",
        default=str(ROOT / "eval" / "golden.jsonl"),
        help="JSONL file of questions. Blank pdf_url rows are skipped.",
    )
    args = parser.parse_args()
    path = Path(args.golden)
    if not path.is_file():
        print(f"Golden file not found: {path}")
        return 1
    return run(path)


if __name__ == "__main__":
    sys.exit(main())
