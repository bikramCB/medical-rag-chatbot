# medical-rag-chatbot
Medical research PDF chatbot with hybrid retrieval, citations, and clinical document tools.

Every `/chat` call writes a trace under `data/traces/`. The Streamlit chat can mark an answer useful or not useful. A missing number or a "not useful" vote scores faithfulness, answer relevancy, and reference-free context precision in the background.

The full Ragas set, including context recall and context precision, runs offline:

```
pip install -r requirements-eval.txt
python eval/run_offline.py
```

Fill `pdf_url`, `question`, and `reference_answer` in `eval/golden.jsonl` first. Rows with a blank `pdf_url` are skipped. Set `EVAL_LIVE_JUDGE=false` to keep the traces and the votes without the extra model calls.

On the rag-app VM the same files are in the `rag-traces` volume. A chat session id is shown above the conversation. One request returns every question in that session, with step latency, token cost, votes, scores, and the retrieved-chunk previews:

```
docker exec rag-app python -c "import json,urllib.request; print(urllib.request.urlopen('http://127.0.0.1:5000/sessions/SESSION_ID').read().decode())"
```

Set `VERTEX_INPUT_USD_PER_MILLION` and `VERTEX_OUTPUT_USD_PER_MILLION` to turn token counts into dollars. Unset rates leave `cost_usd` empty.

```
docker exec rag-app ls /data/traces
docker exec rag-app python /app/eval/run_offline.py /app/eval/golden.jsonl
```
