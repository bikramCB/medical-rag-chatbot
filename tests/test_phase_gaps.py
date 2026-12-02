import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chatwithpdf" / "src"))

if "langchain.schema" not in sys.modules:
    langchain_mod = types.ModuleType("langchain")
    schema_mod = types.ModuleType("langchain.schema")

    class Document:
        def __init__(self, page_content="", metadata=None):
            self.page_content = page_content
            self.metadata = metadata or {}

    schema_mod.Document = Document
    langchain_mod.schema = schema_mod
    sys.modules["langchain"] = langchain_mod
    sys.modules["langchain.schema"] = schema_mod

from langchain.schema import Document

from biomedical_nern import expand_query_with_nern, external_expansion_terms, query_expansion_terms
from multi_hop import plan_followup_steps
from stateless_synthesis import shared_document_lock


def test_local_registry_expands_a_brand_without_calling_out():
    expanded = expand_query_with_nern("What dose of Tagrisso was used?", max_extra_terms=4)
    lowered = expanded.lower()
    assert "tagrisso" in lowered
    assert "osimertinib" in lowered


def test_external_lookup_can_be_turned_off():
    import os
    os.environ["NERN_EXTERNAL"] = "false"
    try:
        assert external_expansion_terms("Zanubatinib response") == []
    finally:
        os.environ.pop("NERN_EXTERNAL", None)


def test_unknown_name_uses_rxnorm_aliases(monkeypatch):
    import biomedical_nern as nern
    nern._EXTERNAL_CACHE.clear()
    monkeypatch.setattr(nern, "_rxnorm_aliases", lambda name, timeout=3.0: ["invented-ingredient"])
    monkeypatch.setattr(nern, "_mesh_aliases", lambda term, timeout=3.0: [])
    terms = query_expansion_terms("effect of Zanubatinib", max_extra_terms=4)
    assert "invented-ingredient" in terms


def test_supplementary_table_followup_targets_the_companion_pdf():
    docs = [Document(page_content="See Table S2 for the grade 3 events.", metadata={"element_type": "text"})]
    steps = plan_followup_steps("What were the adverse events?", docs, max_queries=2)
    assert steps
    assert steps[0]["scope"] == "companion"
    assert "table s2" in steps[0]["query"].lower()


def test_quote_grounding_accepts_pdf_dashes_and_thousands_separators():
    from evidence import ground_source

    doc = Document(
        page_content="A total of 1,204 patients – aged 50 to 70 years – received the topical serum.",
        metadata={"page_number": 3, "chunk_index": 1, "section_category": "Methods"},
    )
    grounded = ground_source(
        {
            "value": "1204 patients aged 50 to 70 years",
            "verbatim_quote": "1,204 patients - aged 50 to 70 years - received the topical serum.",
            "chunk_id": 0,
        },
        [doc],
    )
    assert grounded["quote_found"] is True
    assert grounded["value"].startswith("1204")
    assert grounded["page"] == 3


def test_quote_grounding_drops_a_quote_that_is_not_in_the_chunk():
    from evidence import ground_source

    doc = Document(page_content="The study enrolled adults with photoaged skin.", metadata={"page_number": 1})
    grounded = ground_source(
        {"value": "photoaged skin", "verbatim_quote": "this sentence never appears in the paper at all", "chunk_id": 0},
        [doc],
    )
    assert grounded["quote_found"] is False
    assert grounded["value"] == ""


def test_repeated_paper_paths_collapse_to_one_row():
    from matrix import unique_pdf_urls

    kept, dropped = unique_pdf_urls([
        "/app/src/uploads/Skin_Anti_ageing.pdf",
        "  /app/src/uploads/'Skin_Anti_ageing.pdf  ",
        "/app/src/uploads/Other_trial.pdf",
    ])
    assert kept == [
        "/app/src/uploads/Skin_Anti_ageing.pdf",
        "/app/src/uploads/Other_trial.pdf",
    ]
    assert dropped == ["/app/src/uploads/Skin_Anti_ageing.pdf"]


def test_shared_document_lock_releases_for_the_next_caller():
    with shared_document_lock("phase-gap-test", blocking_timeout=2, lease_seconds=30):
        held = True
    assert held
    with shared_document_lock("phase-gap-test", blocking_timeout=2, lease_seconds=30):
        held_again = True
    assert held_again
