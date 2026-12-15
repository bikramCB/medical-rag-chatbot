"""Score one saved trace with Ragas.

Faithfulness, answer relevancy, and reference-free context precision run on
a live failure. Context recall and reference context precision run only when
the trace carries a written reference answer. Precision@K and Recall@K are
page-level scores from reference_pages and are written next to context_relevance.

Ragas is imported inside the scoring call. The chat server still starts when
the package is not installed; the trace is marked skipped.
"""
import contextvars
import math
import re

from observability import load_trace, metric_names, page_retrieval_at_k, update_trace

_billing_trace = contextvars.ContextVar("billing_trace", default="")


def score_trace(trace_id: str, reason: str, reference: str = "") -> dict:
    record = load_trace(trace_id)
    reference = (reference or record.get("reference_answer") or "").strip()
    if reference and reference != (record.get("reference_answer") or ""):
        record = update_trace(trace_id, reference_answer=reference)
    names = metric_names(bool(record.get("used_retrieval")), bool(reference), reason)
    labeled = _labeled_rank_scores(record)
    update_trace(trace_id, judge={"status": "running", "reason": reason, "scores": dict(labeled), "error": ""})
    billing = _billing_trace.set(trace_id)
    try:
        scores = _score_record(record, names, reference, reason)
    except ImportError:
        payload = {
            "status": "skipped",
            "reason": reason,
            "scores": dict(labeled),
            "error": "Install Ragas with: pip install -r requirements-eval.txt",
        }
        update_trace(trace_id, judge=payload)
        _push_langfuse_scores(trace_id, payload["scores"])
        return payload
    except Exception as exc:
        payload = {"status": "error", "reason": reason, "scores": dict(labeled), "error": str(exc)[:2000]}
        update_trace(trace_id, judge=payload)
        _push_langfuse_scores(trace_id, payload["scores"])
        return payload
    finally:
        _billing_trace.reset(billing)
    latest = load_trace(trace_id).get("judge") or {}
    merged = dict(latest.get("scores") or {})
    merged.update({name: value for name, value in scores.items() if value is not None})
    merged.update(labeled)
    kept_reason = latest.get("reason") if latest.get("reason") in {"thumbs_down", "missing_number", "offline"} else reason
    payload = {"status": "done", "reason": kept_reason, "scores": merged, "error": ""}
    update_trace(trace_id, judge=payload)
    _push_langfuse_scores(trace_id, merged)
    return payload


def _push_langfuse_scores(trace_id: str, scores: dict) -> None:
    try:
        from langfuse_export import export_scores
        export_scores(trace_id, scores)
    except Exception as exc:
        print(f"WARNING: Langfuse scores were not sent ({exc}).")


def _labeled_rank_scores(record: dict) -> dict:
    """Precision@K and Recall@K sit beside context_relevance when pages are labeled."""
    ranked = page_retrieval_at_k(record.get("retrieved") or [], record.get("reference_pages") or [])
    if ranked.get("precision_at_k") is None:
        return {}
    return {
        "precision_at_k": ranked["precision_at_k"],
        "recall_at_k": ranked["recall_at_k"],
    }


def _score_record(record: dict, names: list[str], reference: str, reason: str) -> dict:
    sample_cls, metrics = _ragas_metrics(names, reason)
    contexts = _contexts_for(record, ranking=False)
    ranking_contexts = _contexts_for(record, ranking=True) if record.get("used_retrieval") else contexts
    if not contexts:
        raise RuntimeError("This trace has no context text to score.")
    sample = sample_cls(
        user_input=record.get("rewritten") or record.get("query") or "",
        response=record.get("answer") or "",
        retrieved_contexts=contexts,
        reference=reference or None,
    )
    ranking_sample = sample
    if ranking_contexts != contexts:
        ranking_sample = sample_cls(
            user_input=sample.user_input,
            response=sample.response,
            retrieved_contexts=ranking_contexts,
            reference=reference or None,
        )
    scores = {}
    for name, metric in metrics:
        chosen = ranking_sample if name.startswith("context_") else sample
        value = metric.single_turn_score(chosen)
        scores[name] = _finite(value)
    if (
        "context_relevance" in names
        and scores.get("context_relevance") is None
        and record.get("used_retrieval")
    ):
        scores["context_relevance"] = _fallback_context_relevance(record)
    return scores


def _contexts_for(record: dict, ranking: bool) -> list[str]:
    rows = record.get("retrieved") if ranking else record.get("context")
    if not rows:
        rows = record.get("context") or record.get("retrieved") or []
    texts = []
    for row in rows:
        text = (row.get("text") or "").strip()
        if text:
            texts.append(text)
    return texts


def _ragas_metrics(names: list[str], reason: str):
    from ragas import SingleTurnSample
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy

    judge = LangchainLLMWrapper(_judge_llm())
    embeddings = _judge_embeddings()
    built = []
    for name in names:
        if name == "faithfulness":
            built.append((name, Faithfulness(llm=judge)))
        elif name == "answer_relevancy":
            metric = ResponseRelevancy(
                llm=judge,
                embeddings=embeddings,
                strictness=3 if reason == "offline" else 1,
            )
            built.append((name, metric))
        elif name == "context_relevance":
            try:
                built.append((name, _reference_free_context_metric(judge)))
            except ImportError:
                continue
        elif name == "context_precision":
            from ragas.metrics import LLMContextPrecisionWithReference
            built.append((name, LLMContextPrecisionWithReference(llm=judge)))
        elif name == "context_recall":
            from ragas.metrics import LLMContextRecall
            built.append((name, LLMContextRecall(llm=judge)))
    return SingleTurnSample, built


def _reference_free_context_metric(judge):
    """Ragas names this reference-free context precision, not context relevance.

    It asks whether the higher-ranked chunks are the useful ones. That is the
    live signal for retrieval quality when no golden answer exists.
    """
    try:
        from ragas.metrics import LLMContextPrecisionWithoutReference
    except ImportError as exc:
        raise ImportError(
            "This Ragas install has no LLMContextPrecisionWithoutReference. "
            "Use the version in requirements-eval.txt."
        ) from exc
    return LLMContextPrecisionWithoutReference(llm=judge)


def _fallback_context_relevance(record: dict):
    """Score retrieved chunks with the same Vertex model when Ragas has no such metric."""
    contexts = _contexts_for(record, ranking=True)[:5]
    if not contexts:
        return None
    question = record.get("rewritten") or record.get("query") or ""
    numbered = "\n\n".join(f"[{index}] {text[:1200]}" for index, text in enumerate(contexts))
    from langchain.schema import HumanMessage
    llm = _judge_llm()
    prompt = (
        "You grade retrieval. Reply with one decimal from 0 to 1 and no other text. "
        "1 means the chunks contain what the question asks. 0 means they do not.\n\n"
        f"Question: {question}\n\nChunks:\n{numbered}"
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    text = getattr(response, "content", "") or str(response)
    match = re.search(r"\d(?:\.\d+)?", text)
    if not match:
        return None
    return _finite(min(1.0, float(match.group(0))))


try:
    from langchain_core.callbacks import BaseCallbackHandler
except ImportError:  # pragma: no cover - langchain-core is installed with the app
    BaseCallbackHandler = object


class _BillGemini(BaseCallbackHandler):
    """Add the judge call's Gemini tokens onto the same trace row."""

    def on_llm_end(self, response, **kwargs):
        trace_id = _billing_trace.get()
        prompt, completion = _usage_from(response)
        if not trace_id or (not prompt and not completion):
            return
        try:
            record = load_trace(trace_id)
            update_trace(
                trace_id,
                prompt_tokens=int(record.get("prompt_tokens") or 0) + prompt,
                completion_tokens=int(record.get("completion_tokens") or 0) + completion,
            )
        except Exception as exc:
            print(f"WARNING: judge tokens for {trace_id} were not added ({exc}).")


def _usage_from(response):
    usage = {}
    llm_output = getattr(response, "llm_output", None) or {}
    if isinstance(llm_output, dict):
        usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
    prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    if prompt or completion:
        return prompt, completion
    try:
        message = response.generations[0][0].message
        meta = getattr(message, "usage_metadata", None) or {}
        return int(meta.get("input_tokens") or 0), int(meta.get("output_tokens") or 0)
    except (AttributeError, IndexError, TypeError, ValueError):
        return 0, 0


def _judge_llm():
    from pdf_chatbot_api_format import vertex_chat_model
    # Keep the real ChatOpenAI object. Ragas reads temperature, and a
    # RunnableBinding from with_config does not have that field.
    return vertex_chat_model(callbacks=[_BillGemini()])


def _judge_embeddings():
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from weaviate_store import WeaviateStoreMixin

    class _VertexEmbeddings:
        def embed_query(self, text: str):
            return WeaviateStoreMixin._vertex_embed(self, [text], "RETRIEVAL_QUERY")[0]

        def embed_documents(self, texts):
            return WeaviateStoreMixin._vertex_embed(self, list(texts), "RETRIEVAL_DOCUMENT")

        async def aembed_query(self, text: str):
            return self.embed_query(text)

        async def aembed_documents(self, texts):
            return self.embed_documents(texts)

    return LangchainEmbeddingsWrapper(_VertexEmbeddings())


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return round(number, 4)
