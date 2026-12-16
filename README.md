# Medical RAG chatbot

Chat over a medical research PDF. The app parses the paper, stores section-aware chunks in Weaviate, and answers with page citations, a clinical scorecard, and a record of what each question cost.

This is a reading aid for published papers. It is not a medical device and it does not give clinical advice.

The step-by-step pipeline (parser, embeddings, guardrails, retrieval, and every Python file) is in [docs/pipeline_workflow.txt](docs/pipeline_workflow.txt). Chunk boundaries are in [docs/chunking_strategy.txt](docs/chunking_strategy.txt). The GCP scale target, and the constraints and tradeoffs of that target, are in [docs/Large_scale_pipeline.txt](docs/Large_scale_pipeline.txt). That file describes a system this repository does not run yet. When to stay on the VM and when to build that target is in [docs/when_to_use_the_pipeline.txt](docs/when_to_use_the_pipeline.txt), from a measured day in section 5.6 of the pipeline notes.

## What it does

- Parses a PDF with Docling. Unstructured `hi_res` runs only when Docling returns nothing. Figures large enough to read are described by Gemini.
- Chunks the paper by section (about 600 tokens) and embeds the chunks with Vertex `text-embedding-004`.
- Answers from hybrid search (BM25 plus vectors) and a local MedCPT cross-encoder, then checks that numbers in the answer appear in the retrieved chunks.
- Builds a PICO-style scorecard once per file, checks printed confidence intervals in code, and can look up a DOI and an NCT number.
- Compares several papers in one matrix, and can search a supplement or protocol that belongs to the same study.
- Writes one trace per question and one ingest record per PDF open.

## Requirements

- Python 3.12
- A running Weaviate 1.27 server. The Python client must be at least 4.18 and below 4.25. Client 4.25 refuses server 1.27.
- Google Cloud Application Default Credentials and `VERTEX_PROJECT` or `GOOGLE_CLOUD_PROJECT`. There is no Gemini API key string. Chat and figure calls use `gemini-3.5-flash` on the global endpoint. Embeddings use `us-central1`.
- Optional: Redis (`REDIS_URL`) for session history. Without it, history is a JSON file.
- Optional: Postgres (`TRACE_DATABASE_URL`) for the queryable copy of traces and ingest records. The JSON files are written either way.

```bash
pip install -r requirements.txt
```

Ragas scoring is separate. The API starts without it.

```bash
pip install -r requirements-eval.txt
```

## Run it locally

From `chatwithpdf/src`, start the API, then the page:

```bash
python app.py
streamlit run streamlit_app.py
```

Flask listens on port 5000. Streamlit calls `http://127.0.0.1:5000`. The first run loads Docling's layout models before it serves traffic.

Put settings in `chatwithpdf/.env` or `chatwithpdf/src/.env`. The names and defaults are listed in section 0 of [docs/pipeline_workflow.txt](docs/pipeline_workflow.txt). The ones a local run usually needs:

| Variable | Purpose |
| --- | --- |
| `VERTEX_PROJECT` | Google Cloud project for Gemini and embeddings |
| `WEAVIATE_HOST` | Weaviate HTTP host. Default `localhost` |
| `WEAVIATE_http_port` | Default `8080` |
| `WEAVIATE_GRPC_PORT` | Default `50051` |
| `WEAVIATE_API_KEY` | Sent when the server requires a key. Leave empty for an open local server |
| `TRACE_DATABASE_URL` | Postgres URL. Empty means JSON files only |
| `REDIS_URL` | Shared session history. Empty means a file under `chatwithpdf/state_store` |

Upload a PDF in the sidebar. The sidebar user id is a label stored in the page address, not a login. The first request parses and indexes the file on that same request, so a long paper can hold the call for minutes. A later open of the same bytes reuses the Weaviate collection, which is named from the SHA256 of the file.

## Layout

```
chatwithpdf/src/     Flask API, Streamlit page, parsing, retrieval, prompts
eval/                Trace printers and the offline Ragas run
tests/               Unit tests that do not need Weaviate
docs/                Pipeline, chunking rules, when to scale, and the GCP scale target
ci-cd/               Dockerfile and the container start script
papers/              Sample PDFs
```

`python -m pytest tests` runs the unit tests.

Offline scores, after `eval/golden.jsonl` has `pdf_url` and `question` filled in:

```bash
python eval/run_offline.py
```

A `reference_answer` on a row turns on context recall and context precision. `reference_pages` turns on Precision@K and Recall@K next to context relevance. K is 8. A chunk counts when its page is in that list. `EVAL_LIVE_JUDGE=false` keeps traces and votes and skips the extra model calls.

## Scale target

[docs/Large_scale_pipeline.txt](docs/Large_scale_pipeline.txt) is the design for about 100 to 1,000 concurrent users. It is not deployed. The VM section below is the system that runs.

The binding limits, spelled out in that file: Vertex embed and vision quota caps how many PDFs can be indexed at once, a 1,000-upload burst waits in a queue, chat and Docling run as separate processes, identical PDF bytes are one shared corpus, and the sidebar user string is not an access check. Moving the API onto a second machine before PDFs and traces leave this VM's disks drops data.

## Deployed VM

A push to `main` rebuilds the `rag-app` container on the self-hosted runner and restarts it on port 8501. The same VM also runs Postgres. Weaviate is already on that machine at port 8080. The app reaches Postgres as `rag-postgres` on the `rag-net` Docker network. `TRACE_DATABASE_URL` points at database `rag_obs`.

JSON traces still land on the `rag-traces` volume (`/data/traces` inside the container). Postgres is the copy you query. If Postgres is down, the PDF still indexes and the chat still answers. The JSON file is the record.

### One Postgres database, two tables

`rag-postgres` is one Postgres 16 container. The database name is `rag_obs`. User is `rag`. It holds both of the queryable records:

| Table | What it stores |
| --- | --- |
| `chat_turns` | One row per answer: question, route, answer cost, vote, judge scores, rerank score |
| `pdf_ingests` | One row per PDF open: content hash, parser, per-step latency, Gemini cost, embedding cost |

Parse latency and cost are not inside Weaviate. Weaviate stores the chunk text and the vectors. The timers and the dollar amounts for that parse are the `pdf_ingests` row, keyed by the same SHA256 Weaviate uses as the collection identity.

### Chat answers

The session id is the caption above the conversation. This prints that conversation from the trace files:

```bash
docker exec rag-app python /app/eval/show_traces.py --session 926bb7dfec274f60b7fced7857a3aa11
docker exec rag-app python /app/eval/show_langsmith.py --session 926bb7dfec274f60b7fced7857a3aa11
```

`show_traces.py` prints the answer, the step times, and `precision@8`, `recall@8`, and `context_relevance`. `show_langsmith.py` prints the same scores plus the LangGraph nodes for that question (`refuse`, `route`, `answer`). Both read the JSON file on this VM.

Set `LANGFUSE_SECRET_KEY`, `LANGFUSE_PUBLIC_KEY`, and `LANGFUSE_BASE_URL` in `/home/bikimj03/medical-rag-chatbot/src/.env` on the VM. Those are the three lines from the Langfuse API key dialog. Each new answer is copied to Langfuse with the same user id, session id, and day. In the Langfuse UI, open Users and choose that user id, or open Sessions and choose the session id from the chat caption. Filter traces with the `day:` tag to see one calendar day. The SSH printers do not call Langfuse. Without the keys, `langfuse=off` and the local file is the only copy.

A day that already happened is still only in the JSON files until you copy it:

```bash
docker exec rag-app python /app/eval/show_traces.py --user bikimj03
docker exec rag-app python /app/eval/export_langfuse.py --user bikimj03
docker exec rag-app python /app/eval/export_langfuse.py --session SESSION_ID
```

`precision@8` and `recall@8` stay empty on a live chat until that question has `reference_pages`. Fill them in `eval/golden.jsonl` and run `python eval/run_offline.py`.

Replace the id to read another conversation. `--user`, `--pdf`, and `--limit` are the other filters. A rollup without the full answer body:

```bash
docker exec rag-app python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:5000/sessions/SESSION_ID').read().decode())"
```

Recent answers in Postgres:

```bash
docker exec rag-postgres psql -U rag -d rag_obs -c "select updated_at, user_id, session_day, session_id, left(query,80) as query, route, vote, round(wall_ms) as wall_ms, cost_usd, faithfulness, answer_relevancy, context_relevance, top_rerank_score from chat_turns order by updated_at desc limit 30;"
```

`cost_usd` is the Vertex list price for the configured Gemini model. Gemini 3.5 Flash on the global endpoint is $1.50 per million input tokens and $9.00 per million output tokens. Judge calls add their tokens onto the same row after the user has already seen the answer.

### Parse latency and cost

One open, including each step (parse, chunk, embed, Weaviate write, scorecard, or a cache load):

```bash
docker exec rag-app python /app/eval/show_ingests.py --hash 3db52f02f29acd3b6b7335ef2dffc8c813574e376b5867937a23101f15cd043d
```

The same rows, one line per step, from `pdf_ingests`. `chat_cost_usd` is Gemini (figures, table summaries, scorecard). `embed_cost_usd` is `text-embedding-004`. `cost_usd` is the sum. Docling itself has latency and no token bill.

```bash
docker exec rag-postgres psql -U rag -d rag_obs -c "select regexp_replace(pdf_url, '.*/', '') as pdf, span->>'name' as step, round((span->>'latency_ms')::numeric) as ms, chat_cost_usd, embed_cost_usd, cost_usd from pdf_ingests, jsonb_array_elements(spans) span order by pdf_ingests.updated_at;"
```

Latest opens, one row per file:

```bash
docker exec rag-postgres psql -U rag -d rag_obs -c "select updated_at, user_id, content_hash, cache_hit, parser, chunk_count, round(wall_ms) as wall_ms, chat_cost_usd, embed_cost_usd, cost_usd from pdf_ingests order by updated_at desc limit 20;"
```

A second open of the same bytes sets `cache_hit` true. `embed_cost_usd` stays 0 because the vectors are reused.

One day of that query, 16 December 2026, is written out in section 5.6 of [docs/pipeline_workflow.txt](docs/pipeline_workflow.txt). First opens, in milliseconds:

| PDF | parse | chunk | embed | Weaviate write | cost (USD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| e012009.full.pdf | 19775 | 1328 | 793 | 1090 | 0.005943 |
| BMJ supplement | 3081 | 1189 | 187 | 1045 | 0.001242 |
| protocol_0_SAP_001.pdf | 45259 | 1558 | 956 | 1082 | 0.003031 |
| Skin_Anti_ageing.pdf | 59178 | 6110 | 2674 | 1107 | 0.024429 |

Nineteen later opens of the first three files were cache hits: load 5–15 ms, scorecard 0–6 ms, cost 0.

The chat on `Skin_Anti_ageing.pdf` is session `683f7762a0d04c168870bbaf776e92c6`.

```bash
docker exec rag-app python /app/eval/show_traces.py --session 683f7762a0d04c168870bbaf776e92c6
```

| Question | Route | Wall | Cost (USD) | Where the time went |
| --- | --- | ---: | ---: | --- |
| who is the author of thi spdf? | specific_qa | 44.7 s | 0.035752 | rerank 41.0 s |
| what are the insights of thi spdf? | insights | 29.2 s | 0.012847 | rerank 19.3 s |
| what is skin anti ageing? | out_of_scope | 1.2 s | 0 | route only |
| who is donald trump? | out_of_scope | 1.0 s | 0 | route only |
| what is the methodology or experiment? | methodology_summary | 34.0 s | 0.108271 | generate 33.0 s |
| what is the summary of thi spdf? (no vote) | summary | 63.9 s | 0.125321 | generate 62.9 s |
| what is the summary of thi spdf? (vote up) | summary | 50.9 s | 0.143671 | generate 49.7 s |

The session cost $0.425862. The three whole-paper answers are $0.377 of that. Indexing that PDF cost $0.024. Hybrid search was 52–60 ms. Both retrieval answers were voted up, with context relevance 1.0. [docs/when_to_use_the_pipeline.txt](docs/when_to_use_the_pipeline.txt) is the decision those times support: the VM is still the right place for one reader and for cache hits, and the scale target is the right build once a parse shares the CPU with that rerank, or a longer paper's summary passes 120 seconds.

### Weaviate collections

Set `KEY` in the shell from the Weaviate API key on that VM. Do not commit the key.

```bash
export KEY="your-weaviate-api-key"
```

List collection names. Each paper is one collection. The name is the file SHA256, with a `Pdf` prefix when the hash starts with a digit.

```bash
curl -s -H "Authorization: Bearer $KEY" http://localhost:8080/v1/schema \
  | python3 -c "import sys,json; print('\n'.join(c['class'] for c in json.load(sys.stdin).get('classes',[])))"
```

Count chunks in one collection:

```bash
COL="B735b5baa24ef402f2a627b5e184b2c971ea6abb1ab083e76a02d5c280e07a4d"
curl -s -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d "{\"query\":\"{ Aggregate { ${COL} { meta { count } } } }\"}" \
  http://localhost:8080/v1/graphql | python3 -m json.tool
```

Read a few objects, then a one-line summary of role, study, chunk index, source, and the start of the text:

```bash
curl -s -H "Authorization: Bearer $KEY" "http://localhost:8080/v1/objects?class=${COL}&limit=5" \
  | python3 -m json.tool

curl -s -H "Authorization: Bearer $KEY" "http://localhost:8080/v1/objects?class=${COL}&limit=20" \
  | python3 -c "
import sys, json
for o in json.load(sys.stdin).get('objects', []):
    p = o.get('properties', {})
    print(o.get('id'), '| role=', p.get('doc_role'), '| study=', p.get('study_id'), '| idx=', p.get('chunk_index'), '| src=', p.get('source'), '|', (p.get('text') or '')[:80].replace('\n',' '))
"
```

Delete one collection and every chunk in it. The next open of that file parses and embeds it again. This does not delete the `pdf_ingests` or `chat_turns` rows.

```bash
COL="Pdf3db52f02f29acd3b6b7335ef2dffc8c813574e376b5867937a23101f15cd043d"
curl -X DELETE -H "Authorization: Bearer $KEY" "http://localhost:8080/v1/schema/${COL}"
```

More field definitions and the session-id rules are in section 5 of [docs/pipeline_workflow.txt](docs/pipeline_workflow.txt).
