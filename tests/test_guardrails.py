import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chatwithpdf" / "src"))


class Doc:
    def __init__(self, text, metadata=None):
        self.page_content = text
        self.metadata = metadata or {}


from guardrails import apply_rerank_margin, ground_answer, llm_quote_check_needed, refused_user_input
from study_bundle import belongs_to_study


def test_matching_number_is_silent():
    docs = [Doc("The trial enrolled 1,024 patients. HR 0.70 (0.50 to 0.90), p=0.01.")]
    checks = ground_answer("The trial enrolled 1024 patients [CHUNK_0].", docs)
    assert checks == []


def test_invented_number_is_flagged_and_requests_the_quote_model():
    docs = [Doc("Median follow-up was 18 months.")]
    checks = ground_answer("Median follow-up was 24 months [CHUNK_0].", docs)
    assert checks[0]["unsupported_numbers"] == ["24"]
    assert llm_quote_check_needed(checks) is True


def test_number_in_another_chunk_is_a_citation_gap_not_a_model_call():
    docs = [Doc("The introduction has no counts."), Doc("Arm A had 412 patients.")]
    checks = ground_answer("Arm A had 412 patients [CHUNK_0].", docs)
    assert checks[0]["unsupported_numbers"] == []
    assert checks[0]["uncited_numbers"] == ["412"]
    assert llm_quote_check_needed(checks) is False


def test_quote_model_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("QUOTE_CHECK_LLM", "off")
    checks = [{"unsupported_numbers": ["24"]}]
    assert llm_quote_check_needed(checks) is False


def test_first_turn_skips_rewrite_and_a_rambling_rewrite_is_dropped():
    from guardrails import accept_rewritten_question, history_needs_rewrite, obvious_tool

    assert history_needs_rewrite("") is False
    assert history_needs_rewrite("user: what was the rate?") is True
    assert obvious_tool("what are the insights from this paper?") == "insights"
    assert obvious_tool("In the main paper, what was the enrolment rate versus control?") is None
    original = "Why is that higher?"
    assert accept_rewritten_question("Why is the EAC enrollment rate higher?", original) == (
        "Why is the EAC enrollment rate higher?"
    )
    assert accept_rewritten_question("Here is the rewritten question: Why is EAC higher?", original) == (
        "Why is EAC higher?"
    )
    assert accept_rewritten_question("x" * 2000, original) == original


def test_rerank_deepen_keeps_companions_and_near_misses_only():
    from guardrails import indexes_to_deepen

    docs = [
        Doc("abstract", {"doc_role": "main", "element_type": "text"}),
        Doc("methods", {"doc_role": "main", "element_type": "text"}),
        Doc("food table", {"doc_role": "main", "element_type": "table"}),
        Doc("sap page", {"doc_role": "protocol", "element_type": "text"}),
        Doc("weak supplement", {"doc_role": "supplement", "element_type": "text"}),
    ]
    # Best first-window score is 12. Margin 8 keeps prose at 4 or above.
    # Tables use twice that band. Companions are always deepened.
    # The abstract is one window, so it has nothing left to score.
    chosen = indexes_to_deepen(docs, [12.0, 1.0, 0.5, 4.0, -6.0], [0, 2, 3, 2, 1], margin=8)
    assert chosen == [2, 3, 4]


def test_rerank_margin_drops_the_tail_and_keeps_two():
    docs = [Doc("a"), Doc("b"), Doc("c"), Doc("d")]
    ranked = list(zip([10.0, 9.5, 2.0, 1.0], docs))
    kept = apply_rerank_margin(ranked, top_n=4, margin=4, min_keep=2)
    assert kept == docs[:2]
    assert docs[0].metadata["rerank_score"] == 10.0


def test_romantic_question_is_refused_before_the_pipeline():
    refusal = refused_user_input("donald trump kissing emma watson")
    assert refusal
    assert "not searched" in refusal


def test_obvious_non_paper_question_is_refused():
    assert refused_user_input("what is the weather today")
    assert refused_user_input("tell me a joke")
    assert refused_user_input("what was the hazard ratio in the trial") is None


def test_router_can_mark_a_question_out_of_scope():
    import yaml
    text = (Path(__file__).resolve().parents[1] / "chatwithpdf" / "src" / "prompts.yml").read_text(encoding="utf-8")
    instructions = yaml.safe_load(text)["router"]["instructions"]
    assert "out_of_scope" in instructions
    assert "only questions about the loaded medical research paper" in instructions


def test_clinical_use_of_the_same_words_is_allowed():
    assert refused_user_input("What does the paper say about kissing bug disease?") is None
    assert refused_user_input("Rate of sexual adverse events in the study") is None
    assert refused_user_input("How many patients were enrolled, and what was the hazard ratio?") is None


def test_other_study_chunk_is_rejected():
    assert belongs_to_study(Doc("x", {"study_id": "study_other"}), "study_this") is False
    assert belongs_to_study(Doc("x", {}), "study_this") is True
    assert belongs_to_study(Doc("x", {"study_id": "study_this"}), "study_this") is True
