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


def test_review_scorecard_keeps_the_title_page_when_methods_are_absent():
    from evidence import render_evidence_context, select_evidence_chunks

    title_page = (
        "Review\nHelen Knaggs and Edwin D. Lephart\n"
        "Abstract: The narrative for this overview focuses on four lifestyle factors "
        "that can improve dermal health."
    )
    documents = [
        Document(page_content=title_page, metadata={"page_number": 1, "chunk_index": 0, "section_category": "Front matter", "element_type": "NarrativeText"}),
        Document(page_content="This narrative overview examines lifestyle factors and skin aging.", metadata={"page_number": 2, "chunk_index": 1, "section_category": "Introduction", "element_type": "NarrativeText"}),
        Document(page_content="Table 1. Nutrient influence on skin.", metadata={"page_number": 14, "chunk_index": 2, "section_category": "Introduction", "element_type": "Table"}),
        Document(page_content="This work was funded by the university.", metadata={"page_number": 20, "chunk_index": 3, "section_category": "Funding/COI", "element_type": "NarrativeText"}),
    ]
    selected = select_evidence_chunks(documents)
    sections = [doc.metadata["section_category"] for doc in selected]
    assert "Front matter" in sections
    assert "Funding/COI" in sections
    rendered = render_evidence_context(selected)
    assert "Helen Knaggs" in rendered
    assert "narrative for this overview" in rendered


def test_figure_jpeg_caps_the_long_edge_and_docling_batches_a_short_paper():
    from PIL import Image

    if "unstructured.partition.pdf" not in sys.modules:
        partition_mod = types.ModuleType("unstructured.partition.pdf")
        partition_mod.partition_pdf = lambda *_args, **_kwargs: []
        sys.modules.setdefault("unstructured", types.ModuleType("unstructured"))
        sys.modules.setdefault("unstructured.partition", types.ModuleType("unstructured.partition"))
        sys.modules["unstructured.partition.pdf"] = partition_mod
    from chunking import configure_docling_options, figure_image_bytes

    wide = Image.new("RGB", (3200, 400), "white")
    payload, mime = figure_image_bytes(wide)
    assert mime == "image/jpeg"
    assert payload[:2] == b"\xff\xd8"
    assert Image.open(__import__("io").BytesIO(payload)).size[0] == 1600
    small = Image.new("RGB", (200, 120), "white")
    small_bytes, _mime = figure_image_bytes(small)
    assert Image.open(__import__("io").BytesIO(small_bytes)).size == (200, 120)

    class Options:
        generate_picture_images = False
        images_scale = 2.0
        do_ocr = True
        do_table_structure = False
        layout_batch_size = 1
        table_batch_size = 1
        ocr_batch_size = 1
        table_structure_options = types.SimpleNamespace(do_cell_matching=False, mode="accurate")

    options = Options()
    configure_docling_options(options, False)
    assert options.do_ocr is False
    assert options.layout_batch_size == 8
    assert options.table_batch_size == 8
    assert options.table_structure_options.do_cell_matching is True


def test_sap_question_selects_protocol_and_not_the_appendix():
    from study_bundle import companion_roles_for_query, pin_role_documents, query_needs_supplement

    question = "In the SAP, what is the non-inferiority margin and how is the main analysis set defined?"
    assert companion_roles_for_query(question) == {"protocol"}
    assert query_needs_supplement(question)
    assert companion_roles_for_query("what was the sample size?") == set()
    methods = Document(page_content="The analysis set included every randomised adult.", metadata={"page_number": 4})
    assert companion_roles_for_query("what was the sample size?", [methods]) == set()
    assert companion_roles_for_query("what does Table S2 in the appendix show?") == {"supplement"}

    main = Document(page_content="The trial randomised 3906 adults.", metadata={"chunk_index": 0, "page_number": 2, "doc_role": "main"})
    sap = Document(page_content="The non-inferiority margin is 5% and the main analysis set is all randomised participants.", metadata={"chunk_index": 3, "page_number": 8, "doc_role": "protocol", "bundle_source": "SAP_001.pdf"})
    pinned = pin_role_documents([main], [main, sap], {"protocol"}, slots=2, max_total=4)
    assert pinned[0] is main
    assert sap in pinned
    weak = Document(
        page_content="The protocol cover page names the sponsor.",
        metadata={"chunk_index": 0, "page_number": 1, "doc_role": "protocol", "rerank_score": 1.2},
    )
    strong = Document(
        page_content="The non-inferiority margin is 5%.",
        metadata={"chunk_index": 9, "page_number": 18, "doc_role": "protocol", "rerank_score": 11.4},
    )
    ranked = pin_role_documents([main], [weak, strong], {"protocol"}, slots=1, max_total=4)
    assert strong in ranked
    assert weak not in ranked


def test_author_question_pins_the_title_page():
    from evidence import is_paper_metadata_question, opening_documents
    from multi_hop import merge_unique_documents

    assert is_paper_metadata_question("who are the authors of this paper?")
    assert not is_paper_metadata_question("what lifestyle factors reduce skin aging?")
    title = Document(
        page_content="Helen Knaggs and Edwin D. Lephart",
        metadata={"page_number": 1, "chunk_index": 0, "section_category": "Front matter"},
    )
    later = Document(
        page_content="This narrative overview examines lifestyle factors.",
        metadata={"page_number": 2, "chunk_index": 1, "section_category": "Introduction"},
    )
    pinned = merge_unique_documents(opening_documents([title, later]), [later], max_total=8)
    assert pinned[0].page_content.startswith("Helen Knaggs")
    assert later in pinned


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
