"""Study bundle management and supplementary appendix routing helpers."""
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

_BUNDLE_DIR = Path(__file__).resolve().parent.parent / "bundles"
_SUPPLEMENT_RE = re.compile(
    r"\b(?:supplement(?:ary|al)?|appendix|appendices|table\s*s\d+|fig(?:ure)?\s*s\d+)\b",
    re.I,
)
_PROTOCOL_RE = re.compile(
    r"\b(?:sap|statistical analysis plan|estimand|analysis sets?|non-?inferiority|"
    r"intention[- ]to[- ]treat|per[- ]protocol)\b",
    re.I,
)
# Only an explicit pointer in the article should open a companion search.
# A methods sentence that merely says "analysis set" must not.
_POINTER_RE = re.compile(
    r"\b(?:supplement(?:ary)?(?:\s+appendix)?|appendix|statistical analysis plan|\bsap\b)\b"
    r"|\b(?:table|fig(?:ure)?)\s*s\d+",
    re.I,
)
def compute_study_id(files: Iterable[dict]) -> str:
    """Deterministic bundle ID from ordered (role, path/hash) entries."""
    normalized = []
    for item in files or []:
        if not isinstance(item, dict):
            continue
        role = (item.get("doc_role") or "main").strip().lower()
        ident = (item.get("content_hash") or item.get("pdf_url") or "").strip()
        if ident:
            normalized.append(f"{role}:{ident}")
    raw = "|".join(normalized) or "empty_bundle"
    return "study_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def bundle_path(study_id: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", study_id or "")
    return _BUNDLE_DIR / f"{safe}.json"


def save_study_bundle(bundle: dict) -> dict:
    _BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    sid = bundle.get("study_id") or compute_study_id(bundle.get("members") or [])
    bundle["study_id"] = sid
    bundle_path(sid).write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


def find_bundle_for_pdf(pdf_url: str) -> dict | None:
    """Return the saved bundle whose main paper or a member file is this PDF."""
    target = (pdf_url or "").strip()
    if not target or not _BUNDLE_DIR.is_dir():
        return None
    for path in _BUNDLE_DIR.glob("*.json"):
        try:
            bundle = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (bundle.get("main_pdf") or "").strip() == target:
            return bundle
        for member in bundle.get("members") or []:
            if (member.get("pdf_url") or "").strip() == target:
                return bundle
    return None


def load_study_bundle(study_id: str) -> dict | None:
    path = bundle_path(study_id)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def tag_documents_for_study(documents, study_id: str, doc_role: str = "main", source_label: str = ""):
    """Attach study_id, doc_role, and bundle_source to every document chunk."""
    role = (doc_role or "main").strip().lower()
    if role not in {"main", "supplement", "protocol"}:
        role = "main"
    for doc in documents or []:
        meta = getattr(doc, "metadata", None)
        if not isinstance(meta, dict):
            continue
        if study_id:
            meta["study_id"] = study_id
        meta["doc_role"] = role
        if source_label:
            meta["bundle_source"] = source_label
    return documents


def companion_roles_for_query(query: str, context_docs=None) -> set:
    """Which companion PDFs this question needs.

    An ordinary main-paper question returns an empty set, so retrieval does not
    search the appendix or the SAP. SAP, estimand, and analysis-set wording
    selects the protocol. Appendix and Table S wording selects the supplement.
    """
    roles = set()
    text = query or ""
    if _PROTOCOL_RE.search(text):
        roles.add("protocol")
    if _SUPPLEMENT_RE.search(text):
        roles.add("supplement")
    if roles or not context_docs:
        return roles
    blob = "\n".join((getattr(doc, "page_content", "") or "")[:400] for doc in list(context_docs)[:8])
    if not _POINTER_RE.search(blob):
        return roles
    if re.search(r"\b(?:sap|statistical analysis plan)\b", blob, re.I):
        roles.add("protocol")
    if _SUPPLEMENT_RE.search(blob):
        roles.add("supplement")
    return roles


def query_needs_supplement(query: str, context_docs=None) -> bool:
    """Return True when the question or the retrieved main text points at a companion PDF."""
    return bool(companion_roles_for_query(query, context_docs))


def belongs_to_study(doc, study_id: str) -> bool:
    """A chunk with no study tag is kept. A chunk tagged to another study is not."""
    expected = (study_id or "").strip()
    if not expected:
        return True
    other = ((getattr(doc, "metadata", None) or {}).get("study_id") or "").strip()
    return (not other) or other == expected


def _pin_key(doc) -> tuple:
    meta = getattr(doc, "metadata", None) or {}
    return (
        meta.get("chunk_index"),
        meta.get("page_number"),
        (getattr(doc, "page_content", "") or "")[:120],
        meta.get("doc_role"),
    )


def _pin_score(doc) -> float:
    score = (getattr(doc, "metadata", None) or {}).get("rerank_score")
    if isinstance(score, (int, float)) and score == score and score not in (float("inf"), float("-inf")):
        return float(score)
    return float("-inf")


def pin_role_documents(selected, pool, roles, slots: int = 2, max_total: int = 12):
    """Keep the best-scored companion chunks after the main-paper shortlist.

    The cross-encoder margin compares every chunk with the best article hit, so a
    supplement or protocol page is often dropped even when it answers the question.
    These slots are filled from the scores already computed, highest first. They
    are appended and do not replace the main-paper hits.
    """
    chosen = list(selected or [])
    seen = set()
    for doc in chosen:
        seen.add(_pin_key(doc))
    for role in sorted(roles or []):
        already = 0
        for doc in chosen:
            if ((getattr(doc, "metadata", None) or {}).get("doc_role") or "main") == role:
                already += 1
        need = slots - already
        if need <= 0:
            continue
        waiting = []
        for doc in pool or []:
            meta = getattr(doc, "metadata", None) or {}
            if (meta.get("doc_role") or "") != role:
                continue
            if _pin_key(doc) in seen:
                continue
            waiting.append(doc)
        waiting.sort(key=_pin_score, reverse=True)
        for doc in waiting:
            if need <= 0 or len(chosen) >= max_total:
                break
            chosen.append(doc)
            seen.add(_pin_key(doc))
            need -= 1
    return chosen