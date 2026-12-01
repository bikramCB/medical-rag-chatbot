"""Lightweight Biomedical Named Entity Recognition & Normalization (NERN).

The local registry covers the oncology concepts this pipeline sees most often.
Query expansion also asks RxNorm and MeSH for names the registry does not contain.
Chunk indexing stays on the local registry so a paper load does not call those APIs.
"""
import os
import re
from typing import Dict, List, Set

import requests

# Canonical biomedical concept registry:
# concept_id -> {"type": ..., "canonical": ..., "aliases": [...]}
_CONCEPT_REGISTRY: Dict[str, dict] = {
    "RXNORM:OSIMERTINIB": {
        "type": "drug",
        "canonical": "osimertinib",
        "aliases": ["osimertinib", "azd9291", "azd-9291", "tagrisso", "mereletinib"],
    },
    "RXNORM:PEMBROLIZUMAB": {
        "type": "drug",
        "canonical": "pembrolizumab",
        "aliases": ["pembrolizumab", "mk-3475", "mk3475", "keytruda", "lambrolizumab"],
    },
    "RXNORM:NIVOLUMAB": {
        "type": "drug",
        "canonical": "nivolumab",
        "aliases": ["nivolumab", "bms-936558", "bms936558", "ono-4538", "opdivo"],
    },
    "RXNORM:TRASTUZUMAB": {
        "type": "drug",
        "canonical": "trastuzumab",
        "aliases": ["trastuzumab", "herceptin", "t-dm1", "ado-trastuzumab emtansine", "kadcyla", "t-dxd", "trastuzumab deruxtecan", "enhertu"],
    },
    "RXNORM:BEVACIZUMAB": {
        "type": "drug",
        "canonical": "bevacizumab",
        "aliases": ["bevacizumab", "avastin", "mvasi", "zyrabez"],
    },
    "RXNORM:SOTORASIB": {
        "type": "drug",
        "canonical": "sotorasib",
        "aliases": ["sotorasib", "amg 510", "amg-510", "amg510", "lumakras"],
    },
    "RXNORM:ADAGRASIB": {
        "type": "drug",
        "canonical": "adagrasib",
        "aliases": ["adagrasib", "mrtx849", "mrtx-849", "krazati"],
    },
    "HGNC:ERBB2": {
        "type": "gene",
        "canonical": "ERBB2",
        "aliases": ["erbb2", "erbb-2", "her2", "her2/neu", "her-2", "neu", "cd340"],
    },
    "HGNC:EGFR": {
        "type": "gene",
        "canonical": "EGFR",
        "aliases": ["egfr", "erbb1", "her1", "t790m", "l858r", "exon 19del", "exon 19 deletion"],
    },
    "HGNC:KRAS": {
        "type": "gene",
        "canonical": "KRAS",
        "aliases": ["kras", "k-ras", "kras g12c", "g12c"],
    },
    "HGNC:ALK": {
        "type": "gene",
        "canonical": "ALK",
        "aliases": ["alk", "anaplastic lymphoma kinase", "alk fusion", "eml4-alk"],
    },
    "HGNC:CD274": {
        "type": "gene",
        "canonical": "CD274",
        "aliases": ["cd274", "pd-l1", "pdl1", "programmed death-ligand 1", "b7-h1"],
    },
    "MESH:NSCLC": {
        "type": "disease",
        "canonical": "non-small cell lung cancer",
        "aliases": ["nsclc", "non-small cell lung cancer", "non-small-cell lung cancer", "non small cell lung carcinoma"],
    },
    "MESH:BREAST_CANCER": {
        "type": "disease",
        "canonical": "breast cancer",
        "aliases": ["breast cancer", "breast carcinoma", "tnbc", "triple-negative breast cancer", "hr+/her2-", "her2+ breast cancer"],
    },
}

# Build fast lookup table: normalized_alias -> concept_id
_ALIAS_TO_CONCEPT: Dict[str, str] = {}
_ALIAS_PATTERNS: List[tuple[str, re.Pattern]] = []

for _cid, _info in _CONCEPT_REGISTRY.items():
    for _alias in _info["aliases"]:
        _norm = re.sub(r"\s+", " ", _alias.strip().lower())
        if not _norm:
            continue
        _ALIAS_TO_CONCEPT[_norm] = _cid
        _escaped = re.escape(_norm).replace(r"\ ", r"[\s\-/]+")
        _pattern = re.compile(rf"(?<![a-z0-9]){_escaped}(?![a-z0-9])", re.IGNORECASE)
        _ALIAS_PATTERNS.append((_cid, _pattern))


def normalize_biomedical_text(text: str, max_extra_terms: int = 8) -> dict:
    """Extract matched biomedical concepts and return canonical IDs plus expansion aliases."""
    if not text or not text.strip():
        return {"concept_ids": [], "entities": [], "expansion_terms": []}

    matched_ids: List[str] = []
    seen_ids: Set[str] = set()
    matched_mentions: Set[str] = set()

    for cid, pattern in _ALIAS_PATTERNS:
        for match in pattern.finditer(text):
            matched_mentions.add(match.group(0).strip())
            if cid not in seen_ids:
                seen_ids.add(cid)
                matched_ids.append(cid)

    entities: List[dict] = []
    expansion_terms: List[str] = []
    seen_terms: Set[str] = {t.strip().lower() for t in re.findall(r"[a-z0-9\-+/]{2,}", text.lower())}

    for cid in matched_ids:
        entry = _CONCEPT_REGISTRY[cid]
        entities.append({
            "concept_id": cid,
            "type": entry["type"],
            "canonical": entry["canonical"],
        })
        for candidate in [entry["canonical"], *entry["aliases"]]:
            low = candidate.strip().lower()
            if low and low not in seen_terms:
                seen_terms.add(low)
                expansion_terms.append(candidate)
                if len(expansion_terms) >= max_extra_terms:
                    break
        if len(expansion_terms) >= max_extra_terms:
            break

    return {
        "concept_ids": matched_ids,
        "entities": entities,
        "matched_mentions": sorted(matched_mentions),
        "expansion_terms": expansion_terms[:max_extra_terms],
    }


_EXTERNAL_CACHE: Dict[str, List[str]] = {}
_QUERY_STOP = {
    "what", "which", "where", "when", "does", "with", "from", "this", "that", "paper",
    "study", "trial", "patient", "patients", "group", "table", "figure", "result",
    "results", "method", "methods", "versus", "compared", "between", "after", "before",
    "overall", "survival", "response", "treatment", "therapy", "analysis", "primary",
}


def _external_lookup_enabled() -> bool:
    raw = (os.getenv("NERN_EXTERNAL", "true") or "").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _candidate_terms(text: str, skip: Set[str]) -> List[str]:
    """Terms worth an ontology lookup: codes, hyphenated names, or uncommon tokens."""
    found: List[str] = []
    seen: Set[str] = set()
    for match in re.findall(r"\b[A-Za-z][A-Za-z0-9\-]{3,}\b", text or ""):
        low = match.lower()
        if low in _QUERY_STOP or low in skip or low in seen:
            continue
        looks_like_entity = any(ch.isdigit() for ch in match) or "-" in match or len(match) >= 6
        if not looks_like_entity:
            continue
        seen.add(low)
        found.append(match)
        if len(found) >= 4:
            break
    return found


def _rxnorm_aliases(name: str, timeout: float = 3.0) -> List[str]:
    """Brand, ingredient, and synonym names from the public RxNorm API."""
    response = requests.get(
        "https://rxnav.nlm.nih.gov/REST/drugs.json",
        params={"name": name},
        timeout=timeout,
    )
    response.raise_for_status()
    aliases: List[str] = []
    seen: Set[str] = {name.strip().lower()}
    groups = ((response.json().get("drugGroup") or {}).get("conceptGroup")) or []
    for group in groups:
        for concept in group.get("conceptProperties") or []:
            for label in (concept.get("name"), concept.get("synonym")):
                cleaned = re.sub(r"\s+", " ", (label or "").strip())
                low = cleaned.lower()
                if cleaned and low not in seen:
                    seen.add(low)
                    aliases.append(cleaned)
            if len(aliases) >= 4:
                return aliases
    return aliases


def _mesh_aliases(term: str, timeout: float = 3.0) -> List[str]:
    """MeSH headings for a term the local registry did not already match."""
    search = requests.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={"db": "mesh", "term": term, "retmode": "json", "retmax": 2},
        timeout=timeout,
    )
    search.raise_for_status()
    id_list = ((search.json().get("esearchresult") or {}).get("idlist")) or []
    if not id_list:
        return []
    summary = requests.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
        params={"db": "mesh", "id": ",".join(id_list[:2]), "retmode": "json"},
        timeout=timeout,
    )
    summary.raise_for_status()
    result_map = summary.json().get("result") or {}
    aliases: List[str] = []
    seen: Set[str] = {term.strip().lower()}
    for uid in id_list[:2]:
        entry = result_map.get(str(uid)) or {}
        heading = ((entry.get("ds_meshterms") or [None])[0] or "").strip()
        if not heading:
            heading = (entry.get("title") or "").strip()
        low = heading.lower()
        if heading and low not in seen:
            seen.add(low)
            aliases.append(heading)
    return aliases


def external_expansion_terms(text: str, skip: Set[str] | None = None, limit: int = 4) -> List[str]:
    """RxNorm then MeSH aliases for entity-like tokens missing from the local registry."""
    if limit <= 0 or not _external_lookup_enabled():
        return []
    extras: List[str] = []
    have = {item.strip().lower() for item in (skip or set()) if str(item).strip()}
    for term in _candidate_terms(text, have):
        key = term.strip().lower()
        if key in _EXTERNAL_CACHE:
            found = _EXTERNAL_CACHE[key]
        else:
            found = []
            try:
                found = _rxnorm_aliases(term)
            except Exception:
                found = []
            if not found:
                try:
                    found = _mesh_aliases(term)
                except Exception:
                    found = []
            _EXTERNAL_CACHE[key] = found
        for alias in found:
            low = alias.strip().lower()
            if not low or low in have:
                continue
            have.add(low)
            extras.append(alias.strip())
            if len(extras) >= limit:
                return extras
    return extras


def query_expansion_terms(text: str, max_extra_terms: int = 6) -> List[str]:
    """Local registry aliases, then RxNorm/MeSH for names the registry does not cover."""
    info = normalize_biomedical_text(text, max_extra_terms=max_extra_terms)
    extras = [str(term).strip() for term in (info.get("expansion_terms") or []) if str(term).strip()]
    if len(extras) < max_extra_terms:
        extras.extend(external_expansion_terms(text, skip=set(extras), limit=max_extra_terms - len(extras)))
    return extras[:max_extra_terms]


def expand_query_with_nern(query: str, max_extra_terms: int = 6) -> str:
    """Append canonical names and key aliases for matched biomedical entities in a query."""
    cleaned = re.sub(r"\s+", " ", (query or "").strip())
    if not cleaned:
        return cleaned
    extras = query_expansion_terms(cleaned, max_extra_terms=max_extra_terms)
    if not extras:
        return cleaned
    return f"{cleaned} {' '.join(extras)}"


def stamp_biomedical_metadata(doc, max_aliases: int = 8):
    """Write concept_ids and expansion aliases onto chunk metadata. Page text stays unchanged."""
    meta = getattr(doc, "metadata", None)
    if not isinstance(meta, dict):
        return doc
    info = normalize_biomedical_text(getattr(doc, "page_content", "") or "", max_extra_terms=max_aliases)
    meta["concept_ids"] = info.get("concept_ids") or []
    meta["entity_aliases"] = info.get("expansion_terms") or []
    return doc