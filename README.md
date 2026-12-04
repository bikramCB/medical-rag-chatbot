# medical-rag-chatbot
Medical research PDF chatbot with hybrid retrieval, citations, and clinical document tools.

Every `/chat` call writes a trace under `data/traces/`. The Streamlit chat can mark an answer useful or not useful. A missing number or a "not useful" vote scores faithfulness, answer relevancy, and reference-free context precision in the background.

The full Ragas set, including context recall and context precision, runs offline:

```
pip install -r requirements-eval.txt
python eval/run_offline.py
```

Fill `pdf_url`, `question`, and `reference_answer` in `eval/golden.jsonl` first. Rows with a blank `pdf_url` are skipped. Set `EVAL_LIVE_JUDGE=false` to keep the traces and the votes without the extra model calls.

On the rag-app VM the same files are in the `rag-traces` volume, and each question is also one row in Postgres (`chat_turns` on the `rag-postgres` container). A chat session id is shown above the conversation. One request returns every question in that session, with step latency, token cost, votes, scores, and the retrieved-chunk previews:

```
docker exec rag-app python -c "import json,urllib.request; print(urllib.request.urlopen('http://127.0.0.1:5000/sessions/SESSION_ID').read().decode())"
docker exec rag-postgres psql -U rag -d rag_obs -c "select query, route, cost_usd, vote, context_relevance, top_rerank_score from chat_turns order by updated_at desc limit 20;"
```

`cost_usd` uses the Vertex list price for the configured Gemini model. Gemini 3.5 Flash on the global endpoint is $1.50 per million input tokens and $9.00 per million output tokens. Judge calls add their tokens onto the same row. Set `VERTEX_INPUT_USD_PER_MILLION` and `VERTEX_OUTPUT_USD_PER_MILLION` only when you want a different rate.

Each retrieved chunk keeps its rerank score. A search answer also gets `context_relevance` in the background: that is the Gemini score for whether those chunks contain what the question asks. Faithfulness and answer relevancy still run when the vote is "not useful" or a number is missing from the chunks.

```
docker exec rag-app ls /data/traces
docker exec rag-app python /app/eval/run_offline.py /app/eval/golden.jsonl
```
