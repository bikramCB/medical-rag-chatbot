"""Shape chat requests so Vertex's OpenAI endpoint keeps the question.

Gemini's compatibility layer copies a system message into systemInstruction and
builds contents from user messages only. A system message with no user text, or
a content list it does not read, becomes "Model input cannot be empty".
thinking_budget 0 does the same on Gemini 3. Gemini 3 uses thinking_level.
"""
import json
import re


def message_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(part for part in parts if part)
    return str(content)


def fold_system_into_user(messages: list) -> list:
    """One user message carries the instructions and the question."""
    system_parts = []
    rest = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        role = (message.get("role") or "").strip().lower()
        text = message_text(message.get("content")).strip()
        if role in {"system", "developer"}:
            if text:
                system_parts.append(text)
            continue
        copied = dict(message)
        if role == "user":
            copied["content"] = text
        rest.append(copied)
    if not system_parts:
        return rest
    preface = "\n\n".join(system_parts)
    for message in rest:
        if message.get("role") == "user":
            user_text = message_text(message.get("content")).strip()
            message["content"] = f"{preface}\n\n{user_text}".strip()
            return rest
    rest.insert(0, {"role": "user", "content": preface})
    return rest


def thinking_extra(model: str) -> dict:
    """Gemini 3 has no thinking_budget 0. Minimal is the short-answer setting."""
    name = (model or "").lower()
    if "gemini-3" in name:
        return {"google": {"thinking_config": {"thinking_level": "minimal"}}}
    return {"google": {"thinking_config": {"thinking_budget": 0}}}


def repair_chat_payload(payload: dict) -> dict:
    if not isinstance(payload, dict):
        return payload
    messages = payload.get("messages")
    if isinstance(messages, list):
        payload["messages"] = fold_system_into_user(messages)
    return payload


def repair_request_body(raw: bytes) -> bytes | None:
    if not raw:
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or "messages" not in payload:
        return None
    repaired = repair_chat_payload(payload)
    return json.dumps(repaired, ensure_ascii=False).encode("utf-8")


def apply_repair(request) -> None:
    """Rewrite a prepared httpx request. Leave non-chat calls alone."""
    raw = getattr(request, "_content", None)
    if not isinstance(raw, (bytes, bytearray)):
        return
    updated = repair_request_body(bytes(raw))
    if not updated or updated == bytes(raw):
        return
    # httpx sends request.stream, not request._content. Updating only the
    # cached bytes leaves Content-Length shorter than the body on the wire,
    # and h11 aborts with "Too much data for declared Content-Length".
    # The OpenAI client reports that as "Connection error."
    request._content = updated
    try:
        from httpx import ByteStream
        request.stream = ByteStream(updated)
        request.headers["Content-Length"] = str(len(updated))
    except Exception:
        return


_WORD = re.compile(r"[A-Za-z0-9]{4,}")
_STOP = {
    "what", "which", "where", "when", "does", "with", "from", "this", "that",
    "paper", "study", "about", "have", "were", "been", "into", "your", "their",
}


def expansion_keeps_question(expanded: str, question: str) -> bool:
    """Reject a model reply that dropped the question and invented a new prompt."""
    words = []
    seen = set()
    for token in _WORD.findall(question or ""):
        lowered = token.lower()
        if lowered in _STOP or lowered in seen:
            continue
        seen.add(lowered)
        words.append(lowered)
        if len(words) == 6:
            break
    if not words:
        return bool((expanded or "").strip())
    text = (expanded or "").lower()
    return any(word in text for word in words)
