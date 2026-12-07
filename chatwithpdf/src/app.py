from flask import Flask, Response, request, jsonify
from pdf_chatbot_api_format import PaperChatBot, generate_details_for_chatbot, EmbeddingGenerationError, get_prompt
from observability import (
    bind_request_user,
    delete_user_paper,
    list_user_papers,
    normalize_session_day,
    normalize_user_id,
    remember_user_paper,
    save_feedback,
    schedule_judge,
    summarize_session,
    summarize_user,
    update_trace,
)
from highlight_pdf import paint_citation_boxes
from matrix import build_matrix, unique_pdf_urls
from pathlib import Path
from stateless_synthesis import shared_document_lock, state_get, state_set, stateless_mode
import os
import logging
import concurrent.futures
import threading
import hashlib
from contextlib import contextmanager
import requests

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)


def _startup_error(chatbot, pdf_url: str) -> str:
    detail = getattr(chatbot, "init_error", "") or ""
    if detail:
        return detail
    return f"Could not initialize chatbot for {pdf_url}."


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

# Weaviate clients stay in this process because each one holds a live gRPC connection.
# Chunk text is not the source of truth: stateless mode drops it and reloads from Weaviate.
# shared_document_lock serializes the same PDF across threads, workers, and containers.
chatbot_cache = {}
_BOT_LOCKS = {}
_BOT_LOCKS_GUARD = threading.Lock()


def _lock_for(normalized_pdf_url: str):
    with _BOT_LOCKS_GUARD:
        lock = _BOT_LOCKS.get(normalized_pdf_url)
        if lock is None:
            lock = threading.Lock()
            _BOT_LOCKS[normalized_pdf_url] = lock
        return lock


def _apply_requested_study(chatbot, record: dict, pdf_url: str, requested: str) -> dict:
    """Use the study_id the UI sent when that bundle actually contains this PDF."""
    requested = (requested or "").strip()
    if not requested:
        return record
    from study_bundle import load_study_bundle
    bundle = load_study_bundle(requested) or {}
    target = pdf_url.split("?")[0]
    members = [bundle.get("main_pdf") or ""]
    members.extend((member.get("pdf_url") or "") for member in (bundle.get("members") or []))
    if target not in {item.split("?")[0] for item in members if item}:
        logger.info("Ignoring study_id %s because it does not contain %s", requested, target)
        return record
    chatbot.study_id = requested
    chatbot._cached_study_bundle = bundle
    record["study_id"] = requested
    state_set("documents", record.get("doc_id") or record.get("pdf_url") or target, record)
    state_set("documents_by_url", record.get("pdf_url") or target, record)
    return record


def _document_record(chatbot, pdf_url: str) -> dict:
    from study_bundle import find_bundle_for_pdf
    normalized = pdf_url.split("?")[0]
    bundle = find_bundle_for_pdf(normalized) or find_bundle_for_pdf(pdf_url) or {}
    study_id = (bundle.get("study_id") or getattr(chatbot, "study_id", "") or "").strip()
    if study_id:
        chatbot.study_id = study_id
    return {
        "pdf_url": normalized,
        "doc_id": getattr(chatbot, "rag_index_name", "") or "",
        "study_id": study_id,
        "chunk_count": len(getattr(chatbot, "all_documents", []) or []),
    }


def _remember_document(chatbot, pdf_url: str) -> dict:
    record = _document_record(chatbot, pdf_url)
    state_set("documents", record["doc_id"] or record["pdf_url"], record)
    state_set("documents_by_url", record["pdf_url"], record)
    return record


def _clean_pdf_url(pdf_url: str) -> str:
    cleaned = (pdf_url or "").strip().strip("'\"")
    return cleaned.replace("/'", "/")


def _file_sha256(path: str) -> str:
    if not path or not os.path.isfile(path):
        return ""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _drop_cached_bot(normalized: str):
    chatbot = chatbot_cache.pop(normalized, None)
    client = getattr(chatbot, "weaviate_client", None)
    if client is not None:
        try:
            client.close()
        except Exception:
            pass


def _load_bot(pdf_url: str, force: bool = False):
    """Open the PDF's Weaviate client. Identity comes from the request and the shared store."""
    normalized = _clean_pdf_url(pdf_url).split("?")[0]
    pdf_url = normalized
    known = state_get("documents_by_url", normalized)
    if known:
        logger.info("Resolved doc_id=%s study_id=%s", known.get("doc_id"), known.get("study_id"))
    on_disk = _file_sha256(normalized)
    if force:
        _drop_cached_bot(normalized)
        chatbot = None
    else:
        chatbot = chatbot_cache.get(normalized)
    if chatbot is not None and on_disk and getattr(chatbot, "rag_index_name", "") != on_disk:
        logger.info("File bytes changed for %s. Dropping the cached reader.", normalized)
        _drop_cached_bot(normalized)
        chatbot = None
    if chatbot is None:
        logger.info("Creating chatbot for %s", pdf_url)
        chatbot = PaperChatBot(pdf_url=pdf_url)
        if not chatbot.all_documents:
            raise RuntimeError(_startup_error(chatbot, pdf_url))
        chatbot_cache[normalized] = chatbot
    elif not chatbot.all_documents:
        logger.info("Reloading chunks for %s from Weaviate", pdf_url)
        chatbot.ensure_documents_loaded()
        if not chatbot.all_documents:
            raise RuntimeError(_startup_error(chatbot, pdf_url))
    record = _remember_document(chatbot, normalized)
    return chatbot, list(chatbot.all_documents), record


@contextmanager
def _document_bot(pdf_url: str, force: bool = False):
    normalized = _clean_pdf_url(pdf_url).split("?")[0]
    pdf_url = normalized
    lock = _lock_for(normalized)
    lock.acquire()
    chatbot = None
    try:
        with shared_document_lock(normalized):
            chatbot, docs, record = _load_bot(pdf_url, force=force)
            yield chatbot, docs, record
    finally:
        if chatbot is not None and stateless_mode():
            chatbot.release_loaded_text()
        lock.release()


def _session_history(pdf_url: str, session_id: str, request_history) -> list:
    if request_history:
        return list(request_history)
    if not session_id:
        return []
    saved = state_get("sessions", session_id) or state_get("sessions", pdf_url.split("?")[0])
    history = (saved or {}).get("history") or []
    return history if isinstance(history, list) else []


def _store_session(pdf_url: str, session_id: str, record: dict, history: list, query: str, answer: str):
    updated = list(history) + [{"human": query, "ai": answer}]
    payload = {
        "pdf_url": pdf_url.split("?")[0],
        "doc_id": record.get("doc_id") or "",
        "study_id": record.get("study_id") or "",
        "history": updated[-20:],
    }
    state_set("sessions", session_id or payload["pdf_url"], payload)


@app.route('/chat', methods=['POST'])
def chat_endpoint():
    """
    Flask endpoint to interact with the PaperChatBot.
    Expects a JSON payload with 'pdf_url' and 'query'.
    'history' and 'session_id' are optional.
    """
    data = request.get_json()

    pdf_url = data.get('pdf_url')
    query = data.get('query')
    session_id = (data.get("session_id") or "").strip()
    requested_study = (data.get("study_id") or "").strip()
    request_history = data.get('history') or []
    raw_user = data.get("user_id") or ""
    if str(raw_user).strip() and not normalize_user_id(raw_user):
        return jsonify({"error": "user_id must start with a letter or digit and use only letters, digits, . _ @ -"}), 400
    user_id = bind_request_user(raw_user)
    session_day = normalize_session_day(data.get("session_day") or "")

    if not user_id:
        return jsonify({"error": "Enter a user id before asking a question."}), 400
    if not pdf_url or not query:
        return jsonify({"error": "Missing 'pdf_url' or 'query' in request body"}), 400

    try:
        with _document_bot(pdf_url) as (chatbot, _docs, record):
            record = _apply_requested_study(chatbot, record, pdf_url, requested_study)
            history = _session_history(pdf_url, session_id, request_history)
            result = chatbot.chat(
                query,
                history,
                session_id=session_id,
                user_id=user_id,
                session_day=session_day,
            )
            _store_session(pdf_url, session_id, record, history, query, result.get("answer") or "")
            result["doc_id"] = record.get("doc_id") or ""
            try:
                remember_user_paper(user_id, pdf_url, name=Path(pdf_url).name, doc_id=result["doc_id"])
            except Exception:
                logger.exception("The paper could not be saved on this user's list.")
            result["study_id"] = record.get("study_id") or ""
            if result.get("trace_id"):
                try:
                    update_trace(
                        result["trace_id"],
                        doc_id=result["doc_id"],
                        study_id=result["study_id"],
                    )
                except Exception:
                    logger.exception("The chat trace could not be updated with the document id.")
        return jsonify(result)

    except EmbeddingGenerationError as e:
        logger.error(f"Failed to create chatbot for {pdf_url} due to embedding generation error: {e}")
        return jsonify({"error": "We apologize, but we were unable to process your document at this time. This may be due to a temporary issue. Please try uploading the document again."}), 503

    except Exception as e:
        logger.exception(f"An error occurred while processing request for {pdf_url}")
        return jsonify({"error": str(e)}), 500


@app.route("/feedback", methods=["POST"])
def feedback_endpoint():
    """Store a thumbs vote on the trace for one answer. A down vote starts scoring."""
    data = request.get_json(silent=True) or {}
    trace_id = (data.get("trace_id") or "").strip()
    vote = (data.get("vote") or "").strip().lower()
    if not trace_id or vote not in {"up", "down"}:
        return jsonify({"error": "trace_id and vote (up or down) are required"}), 400
    try:
        save_feedback(trace_id, vote, data.get("comment") or "")
    except FileNotFoundError:
        return jsonify({"error": "Unknown trace_id"}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    if vote == "down":
        schedule_judge(trace_id, "thumbs_down")
    return jsonify({"trace_id": trace_id, "vote": vote})


@app.route("/sessions/<session_id>", methods=["GET"])
def session_endpoint(session_id):
    """One PDF conversation: latency, tokens, cost, votes, scores, and retrieved chunks."""
    try:
        return jsonify(summarize_session(session_id))
    except FileNotFoundError:
        return jsonify({"error": "Unknown session_id"}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/users/<user_id>", methods=["GET"])
def user_endpoint(user_id):
    """Every session for one user id: days, PDFs, tokens, and chat cost."""
    try:
        return jsonify(summarize_user(user_id))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/users/<user_id>/papers", methods=["GET", "POST", "DELETE"])
def user_papers_endpoint(user_id):
    """This person's uploaded papers. DELETE also removes their chats for that file."""
    try:
        if request.method == "GET":
            return jsonify(list_user_papers(user_id))
        data = request.get_json(silent=True) or {}
        pdf_url = (data.get("pdf_url") or "").strip()
        if request.method == "POST":
            saved = remember_user_paper(user_id, pdf_url, name=data.get("name") or "", doc_id=data.get("doc_id") or "")
            return jsonify(saved)
        deleted = delete_user_paper(user_id, pdf_url)
        return jsonify(deleted)
    except FileNotFoundError:
        return jsonify({"error": "That paper is not on this user's list."}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

def _read_pdf_bytes(pdf_url: str) -> bytes:
    if os.path.isfile(pdf_url):
        with open(pdf_url, "rb") as handle:
            return handle.read()
    response = requests.get(pdf_url, timeout=60)
    response.raise_for_status()
    return response.content


@app.route('/highlight', methods=['POST'])
def highlight_endpoint():
    """Return the source PDF with a highlight annotation on each citation box."""
    data = request.get_json(silent=True) or {}
    pdf_url = data.get("pdf_url")
    citations = data.get("citations") or []
    if not pdf_url:
        return jsonify({"error": "Missing 'pdf_url' in request body"}), 400
    try:
        painted = paint_citation_boxes(_read_pdf_bytes(pdf_url), citations)
        return Response(
            painted,
            mimetype="application/pdf",
            headers={"Content-Disposition": "inline; filename=highlighted.pdf"},
        )
    except Exception as e:
        logger.exception(f"Highlight failed for {pdf_url}")
        return jsonify({"error": str(e)}), 500


@app.route('/scorecard', methods=['POST'])
def scorecard_endpoint():
    """Return the clinical PICO card for one PDF. The card is built once and cached by file hash."""
    data = request.get_json(silent=True) or {}
    pdf_url = data.get('pdf_url')
    if not pdf_url:
        return jsonify({"error": "Missing 'pdf_url' in request body"}), 400
    raw_user = data.get("user_id") or ""
    if str(raw_user).strip() and not normalize_user_id(raw_user):
        return jsonify({"error": "user_id must start with a letter or digit and use only letters, digits, . _ @ -"}), 400
    user_id = bind_request_user(raw_user)

    try:
        with _document_bot(pdf_url) as (chatbot, _docs, record):
            card = chatbot.get_evidence_card(force=bool(data.get("force")))
            card["doc_id"] = record.get("doc_id") or ""
            card["chunk_count"] = record.get("chunk_count") or 0
            if record.get("study_id"):
                card["study_id"] = record["study_id"]
            if user_id:
                try:
                    remember_user_paper(
                        user_id,
                        pdf_url,
                        name=Path(pdf_url).name,
                        doc_id=card.get("doc_id") or "",
                    )
                except Exception:
                    logger.exception("The paper could not be saved on this user's list.")
        return jsonify(card)
    except EmbeddingGenerationError:
        return jsonify({"error": "We apologize, but we were unable to process your document at this time. This may be due to a temporary issue. Please try uploading the document again."}), 503
    except Exception as e:
        logger.exception(f"Scorecard failed for {pdf_url}")
        return jsonify({"error": str(e)}), 500


def _get_or_build_bot(pdf_url: str, force: bool = False):
    chatbot, docs, _record = _load_bot(pdf_url, force=force)
    return chatbot, docs


@app.route('/matrix', methods=['POST'])
def matrix_endpoint():
    """Compare scorecards for several PDFs. Cells keep the page and box of the source outcome."""
    data = request.get_json(silent=True) or {}
    pdf_urls = data.get("pdf_urls")
    if not pdf_urls or not isinstance(pdf_urls, list):
        return jsonify({"error": "Missing 'pdf_urls' list in request body"}), 400
    pdf_urls, dropped = unique_pdf_urls(pdf_urls)
    cards = []
    errors = []
    for pdf_url in pdf_urls:
        try:
            with _document_bot(pdf_url) as (chatbot, _docs, record):
                card = chatbot.get_evidence_card(force=bool(data.get("force")))
                card["chunk_count"] = record.get("chunk_count") or 0
                if card.get("error"):
                    errors.append({"source_pdf": pdf_url, "error": card["error"]})
                else:
                    cards.append(card)
        except Exception as exc:
            logger.exception(f"Matrix skipped {pdf_url}")
            errors.append({"source_pdf": pdf_url, "error": str(exc)})
    matrix = build_matrix(cards)
    matrix["errors"] = errors
    matrix["dropped_duplicates"] = dropped
    return jsonify(matrix)


@app.route('/batch_generate_details', methods=['POST'])
def batch_generate_details_endpoint():
    """
    Flask endpoint to generate titles and descriptions for multiple PDFs in parallel.
    Expects a JSON payload with 'pdf_urls'.
    """
    data = request.get_json()
    pdf_urls = data.get('pdf_urls')

    if not pdf_urls or not isinstance(pdf_urls, list):
        return jsonify({"error": "Missing 'pdf_urls' list in request body"}), 400

    title_task = get_prompt("title", "instructions")
    description_task = get_prompt("description", "instructions")

    all_generated_info = []
    
    # --- Step 1: Initialize all chatbots ---
    # This step involves downloading and processing PDFs, which can be time-consuming.
    # A ThreadPoolExecutor is used to do this in parallel for multiple URLs.
    chatbots_to_process = []
    with concurrent.futures.ThreadPoolExecutor() as executor:
        future_to_url = {executor.submit(PaperChatBot, pdf_url=url): url for url in pdf_urls if url and url.strip()}
        for future in concurrent.futures.as_completed(future_to_url):
            url = future_to_url[future]
            try:
                chatbot = future.result()
                if chatbot.all_documents:
                    chatbots_to_process.append(chatbot)
                else:
                    logger.warning(f"Could not initialize chatbot for {url}. Skipping.")
                    all_generated_info.append({"source_pdf": url, "error": "Could not initialize chatbot or document is empty."})
            except Exception as exc:
                logger.error(f"Error initializing chatbot for {url}: {exc}")
                all_generated_info.append({"source_pdf": url, "error": str(exc)})

    # --- Step 2: Generate titles and descriptions in parallel ---
    # This step uses the successfully initialized chatbots to generate content.
    with concurrent.futures.ThreadPoolExecutor() as executor:
        future_to_chatbot = {
            executor.submit(generate_details_for_chatbot, chatbot, title_task, description_task): chatbot 
            for chatbot in chatbots_to_process
        }
        for future in concurrent.futures.as_completed(future_to_chatbot):
            chatbot_instance = future_to_chatbot[future]
            try:
                info = future.result()
                all_generated_info.append(info)
            except Exception as exc:
                logger.error(f'Error generating details for {chatbot_instance.pdf_url}: {exc}')
                all_generated_info.append({"source_pdf": chatbot_instance.pdf_url, "error": str(exc)})
    
    return jsonify(all_generated_info)


from study_bundle import compute_study_id, save_study_bundle, tag_documents_for_study


@app.post("/bundle")
def build_study_bundle():
    data = request.get_json(silent=True) or {}
    main_pdf = (data.get("main_pdf") or "").strip()
    supplement_pdfs = [p.strip() for p in (data.get("supplement_pdfs") or []) if isinstance(p, str) and p.strip()]
    protocol_pdfs = [p.strip() for p in (data.get("protocol_pdfs") or []) if isinstance(p, str) and p.strip()]
    force = bool(data.get("force", False))

    if not main_pdf:
        return jsonify({"error": "main_pdf is required"}), 400

    try:
        return _build_study_bundle(main_pdf, supplement_pdfs, protocol_pdfs, force)
    except EmbeddingGenerationError as exc:
        logger.exception("Bundle embedding failed")
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:
        logger.exception("Bundle failed")
        return jsonify({"error": str(exc)}), 500


def _build_study_bundle(main_pdf: str, supplement_pdfs: list, protocol_pdfs: list, force: bool):
    members = [{"doc_role": "main", "pdf_url": main_pdf}]
    members.extend({"doc_role": "supplement", "pdf_url": p} for p in supplement_pdfs)
    members.extend({"doc_role": "protocol", "pdf_url": p} for p in protocol_pdfs)

    study_id = compute_study_id(members)
    indexed_files = []

    for entry in members:
        role = entry["doc_role"]
        pdf_path = entry["pdf_url"]
        with _document_bot(pdf_path, force=force) as (bot, docs, _record):
            tag_documents_for_study(docs, study_id=study_id, doc_role=role, source_label=Path(pdf_path).name)
            bot.study_id = study_id
            bot.doc_role = role
            if hasattr(bot, "_cached_study_bundle"):
                del bot._cached_study_bundle
            tagged = bot.persist_study_tags(docs)
            if docs and tagged == 0:
                raise RuntimeError(
                    f"Study tags were not saved for {pdf_path}. Supplement search would miss this file."
                )
        indexed_files.append({
            "doc_role": role,
            "pdf_url": pdf_path,
            "chunk_count": len(docs or []),
            "tagged_chunks": tagged,
        })

    with _document_bot(main_pdf, force=force) as (main_bot, _main_docs, _record):
        main_bot.study_id = study_id
        if hasattr(main_bot, "_cached_study_bundle"):
            del main_bot._cached_study_bundle
        card = main_bot.get_evidence_card(force=force)
    card["study_id"] = study_id
    state_set("studies", study_id, {
        "study_id": study_id,
        "main_pdf": main_pdf,
        "doc_id": card.get("content_hash") or card.get("doc_id") or "",
        "members": indexed_files,
    })

    bundle = save_study_bundle({
        "study_id": study_id,
        "main_pdf": main_pdf,
        "supplement_pdfs": supplement_pdfs,
        "protocol_pdfs": protocol_pdfs,
        "members": indexed_files,
    })

    return jsonify({
        "study_id": study_id,
        "bundle": bundle,
        "evidence_card": card,
    })


if __name__ == '__main__':
    # Host '0.0.0.0' makes it accessible from outside a container.
    # Load Docling before the first upload so that paper does not pay for model startup.
    try:
        from chunking import warm_docling
        warm_docling()
    except Exception as exc:
        logger.warning("Docling warmup skipped (%s).", exc)
    app.run(host='0.0.0.0', port=5000, debug=False)

