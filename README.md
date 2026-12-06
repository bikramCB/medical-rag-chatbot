# medical-rag-chatbot
Medical research PDF chatbot with hybrid retrieval, citations, and clinical document tools.

Every `/chat` call writes a trace under `data/traces/`. The Streamlit chat can mark an answer useful or not useful. A missing number or a "not useful" vote scores faithfulness, answer relevancy, and reference-free context precision in the background.

The full Ragas set, including context recall and context precision, runs offline:

```
pip install -r requirements-eval.txt
python eval/run_offline.py
```

Fill `pdf_url`, `question`, and `reference_answer` in `eval/golden.jsonl` first. Rows with a blank `pdf_url` are skipped. Set `EVAL_LIVE_JUDGE=false` to keep the traces and the votes without the extra model calls.

On the rag-app VM the same files are in the `rag-traces` volume, and each question is also one row in Postgres (`chat_turns` on the `rag-postgres` container). Each PDF open is a row in `pdf_ingests` (content hash, step latency, Gemini cost, embedding cost). `eval/show_ingests.py` prints those rows. Use the same Postgres, including Cloud SQL, via `TRACE_DATABASE_URL`. Do not add a second VM for this. The sidebar user id groups every session for one person. A session id is one PDF on one calendar day, so a later day gets a new session id under the same user id. The old questions stay on disk and are found by user id, PDF path, or the SHA256. `docs/pipeline_workflow.txt` section 5 has the full field list.

```
docker cp eval/show_traces.py rag-app:/tmp/show_traces.py
docker exec rag-app python /tmp/show_traces.py --session SESSION_ID
docker exec rag-app python -c "import json,urllib.request; print(urllib.request.urlopen('http://127.0.0.1:5000/sessions/SESSION_ID').read().decode())"
docker exec rag-postgres psql -U rag -d rag_obs -c "select updated_at, session_id, left(query,80), route, vote, cost_usd, faithfulness, answer_relevancy, context_relevance, top_rerank_score from chat_turns order by updated_at desc limit 20;"
```

`cost_usd` uses the Vertex list price for the configured Gemini model. Gemini 3.5 Flash on the global endpoint is $1.50 per million input tokens and $9.00 per million output tokens. Judge calls add their tokens onto the same row. Set `VERTEX_INPUT_USD_PER_MILLION` and `VERTEX_OUTPUT_USD_PER_MILLION` only when you want a different rate.

Each retrieved chunk keeps its rerank score. A search answer also gets `context_relevance` in the background: that is the Gemini score for whether those chunks contain what the question asks. Faithfulness and answer relevancy still run when the vote is "not useful" or a number is missing from the chunks.

```
docker exec rag-app ls /data/traces
docker exec rag-app python /app/eval/run_offline.py /app/eval/golden.jsonl
```
