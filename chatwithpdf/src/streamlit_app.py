"""Local UI for the evidence API in src/app.py.

Start the API first, from the src directory:
    python app.py
Then:
    streamlit run streamlit_app.py
"""
import hashlib
import os
import re
import uuid
from datetime import date
from pathlib import Path

import requests
import streamlit as st

from matrix import unique_pdf_urls

ROOT = Path(__file__).resolve().parent
UPLOADS = ROOT / "uploads"
EXAMPLE_PDF = ROOT / "chatwithpdf" / "papers" / "Advances_nutritions.pdf"
PICO_FIELDS = (
    "population",
    "sample_size",
    "inclusion",
    "exclusion",
    "demographics",
    "intervention",
    "dosage",
    "route",
    "schedule",
    "comparator",
    "study_design",
    "trial_id",
    "funding",
    "conflicts_of_interest",
)


def api_base() -> str:
    return st.session_state.get("api_base", "http://127.0.0.1:5000").rstrip("/")


_USER_RE = re.compile(r"^[a-z0-9][a-z0-9_.@-]{0,63}$")


def current_user_id() -> str:
    text = (st.session_state.get("user_id") or "").strip().lower()
    if not _USER_RE.fullmatch(text):
        return ""
    return text


def post_json(path: str, payload: dict, timeout: int = 600):
    response = requests.post(f"{api_base()}{path}", json=payload, timeout=timeout)
    try:
        body = response.json()
    except ValueError:
        body = {"error": response.text[:500]}
    if response.status_code >= 400:
        raise RuntimeError(body.get("error") or response.text[:500])
    return body


def save_upload(uploaded, name: str) -> str:
    """Store a PDF without replacing a different paper that already uses this filename."""
    UPLOADS.mkdir(exist_ok=True)
    data = uploaded.getvalue()
    target = UPLOADS / name
    if target.exists() and target.read_bytes() != data:
        digest = hashlib.sha256(data).hexdigest()[:8]
        target = UPLOADS / f"{Path(name).stem}_{digest}{Path(name).suffix}"
    target.write_bytes(data)
    return str(target.resolve())


def _remember_paper(path: str, name: str) -> bool:
    library = st.session_state.setdefault("library", [])
    if any(item["path"] == path for item in library):
        return False
    library.append({"name": name or Path(path).name, "path": path})
    st.session_state["library"] = library
    _register_paper(path, name or Path(path).name)
    return True


def _register_paper(path: str, name: str):
    user_id = current_user_id()
    if not user_id or not path:
        return
    try:
        post_json(
            f"/users/{user_id}/papers",
            {"pdf_url": path, "name": name},
            timeout=30,
        )
    except Exception:
        pass


def _reset_conversation():
    st.session_state["chat_result"] = {}
    st.session_state["history"] = []
    st.session_state["study_bundle"] = {}
    st.session_state["card"] = {}
    st.session_state["card_error"] = ""
    st.session_state["pdf_url"] = ""
    st.session_state["scored_pdf"] = ""
    st.session_state.pop("session_identity", None)
    st.session_state.pop("chat_session", None)


def _load_library_for_user(user_id: str):
    """Show the papers saved for this id. A different id starts a clean list."""
    if st.session_state.get("library_user") == user_id:
        return
    st.session_state["library_user"] = user_id
    st.session_state["library"] = []
    st.session_state["seen_uploads"] = []
    st.session_state.pop("paper_pick", None)
    st.session_state.pop("paper_pick_next", None)
    _reset_conversation()
    if not user_id:
        return
    try:
        response = requests.get(f"{api_base()}/users/{user_id}/papers", timeout=30)
        body = response.json()
    except Exception as exc:
        st.session_state["card_error"] = str(exc)
        return
    if response.status_code >= 400:
        st.session_state["card_error"] = body.get("error") or "Could not load this user's papers."
        return
    st.session_state["library"] = [
        {
            "name": item.get("name") or Path(item.get("pdf_url") or "").name,
            "path": item.get("pdf_url"),
        }
        for item in (body.get("papers") or [])
        if item.get("pdf_url")
    ]


def _library_index(path: str) -> int:
    for index, item in enumerate(st.session_state.get("library") or []):
        if item["path"] == path:
            return index
    return 0


def _absorb_uploads(files) -> list:
    """Add each new PDF to the session library. A later upload does not erase the earlier one."""
    seen = st.session_state.setdefault("seen_uploads", [])
    added = []
    for item in files or []:
        if item is None:
            continue
        token = hashlib.sha256(item.getvalue()).hexdigest()
        path = save_upload(item, item.name)
        if token not in seen:
            seen.append(token)
        if _remember_paper(path, item.name):
            added.append(path)
    st.session_state["seen_uploads"] = seen
    return added


def _card_is_blank(card: dict) -> bool:
    if not card or card.get("error"):
        return False
    if any(field_value(card, name) for name in PICO_FIELDS):
        return False
    return not (card.get("outcomes") or [])


def _load_scorecard(path: str, force: bool = False):
    previous = st.session_state.get("pdf_url")
    try:
        body = {"pdf_url": path, "force": force}
        if current_user_id():
            body["user_id"] = current_user_id()
        card = post_json("/scorecard", body)
        if not force and _card_is_blank(card) and not st.session_state.get(f"retried:{path}"):
            st.session_state[f"retried:{path}"] = True
            card = post_json("/scorecard", {"pdf_url": path, "force": True})
        st.session_state["card"] = card
        st.session_state["card_error"] = ""
        st.session_state["scored_pdf"] = path
        st.session_state["pdf_url"] = path
        if previous != path:
            st.session_state["chat_result"] = {}
            st.session_state["history"] = []
            st.session_state["study_bundle"] = {}
    except Exception as exc:
        st.session_state["card_error"] = f"{Path(path).name}: {exc}"


def _sync_papers_text():
    library_text = "\n".join(item["path"] for item in st.session_state.get("library") or [])
    if st.session_state.get("_library_text") != library_text:
        st.session_state["papers_text"] = library_text
        st.session_state["_library_text"] = library_text


def field_value(card: dict, name: str) -> str:
    field = card.get(name) or {}
    if isinstance(field, dict):
        return field.get("value") or ""
    return ""


def show_card(card: dict):
    if card.get("error"):
        st.error(card["error"])
    active = st.session_state.get("pdf_url") or card.get("source_pdf") or ""
    if active:
        st.caption(f"Scorecard for `{Path(active).name}`")
    rows = []
    for name in PICO_FIELDS:
        value = field_value(card, name)
        field = card.get(name) or {}
        rows.append({
            "Field": name.replace("_", " "),
            "Value": value or "—",
            "Page": field.get("page") if isinstance(field, dict) else None,
            "Quote": (field.get("verbatim_quote") or "") if isinstance(field, dict) else "",
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)
    outcomes = card.get("outcomes") or []
    if outcomes:
        st.markdown("**Outcomes**")
        outcome_rows = []
        for outcome in outcomes:
            stats = outcome.get("statistics") or {}
            outcome_rows.append({
                "Endpoint": outcome.get("endpoint"),
                "Role": outcome.get("role"),
                "Effect": outcome.get("effect"),
                "CI": outcome.get("ci"),
                "p": outcome.get("p_value"),
                "Crosses null": stats.get("crosses_null"),
                "Significant by CI": stats.get("significant_by_ci"),
                "Spin": stats.get("spin"),
                "Page": outcome.get("page"),
            })
        st.dataframe(outcome_rows, use_container_width=True, hide_index=True)
    else:
        st.caption("No grounded outcomes. A review with no printed hazard ratio or interval stays blank here.")
    filled = sum(1 for name in PICO_FIELDS if field_value(card, name))
    if card and not card.get("error") and filled == 0 and not (card.get("outcomes") or []):
        chunks = card.get("chunk_count")
        detail = f"{chunks} chunks are indexed. " if isinstance(chunks, int) else ""
        st.warning(detail + "Every extracted field was dropped because its quote was not in those chunks. Rebuild scorecard to extract again.")


def show_appraisal(card: dict):
    appraisal = card.get("appraisal") or {}
    if not appraisal:
        st.info("Load the scorecard first. The checklist is part of that response.")
        return
    st.write(f"Checklist: {appraisal.get('checklist') or 'not set'}")
    st.caption("This is an automated checklist. It is not an official GRADE or Cochrane rating.")
    flags = appraisal.get("red_flags") or []
    if flags:
        for flag in flags:
            st.warning(f"{flag.get('flag')}: {flag.get('detail')}")
    else:
        st.success("No automatic red flags on this paper.")
    items = appraisal.get("items") or []
    if items:
        st.dataframe(
            [{"Item": item.get("item"), "Status": item.get("status"), "Note": item.get("note"), "Page": item.get("page")} for item in items],
            use_container_width=True,
            hide_index=True,
        )
    if appraisal.get("error"):
        st.error(appraisal["error"])


def render_study_bundle_panel():
    """Allow attaching supplementary appendix and protocol PDFs under one study bundle."""
    main_pdf = st.session_state.get("pdf_url") or ""
    with st.expander("Study bundle (Appendix / Protocol)"):
        if not main_pdf:
            st.caption("Upload a main paper PDF first to attach supplements or protocols.")
            return

        supp_files = st.file_uploader(
            "Supplementary appendix PDF(s)",
            type=["pdf"],
            accept_multiple_files=True,
            key="bundle_supp_files",
        )
        proto_files = st.file_uploader(
            "Protocol / SAP PDF(s)",
            type=["pdf"],
            accept_multiple_files=True,
            key="bundle_proto_files",
        )

        if st.button("Build study bundle", key="build_bundle_btn"):
            supp_paths = [save_upload(f, f"supplement_{index}_{f.name}") for index, f in enumerate(supp_files or [])]
            proto_paths = [save_upload(f, f"protocol_{index}_{f.name}") for index, f in enumerate(proto_files or [])]
            with st.spinner("Indexing main paper with supplementary/protocol files..."):
                try:
                    res = post_json(
                        "/bundle",
                        {
                            "main_pdf": main_pdf,
                            "supplement_pdfs": supp_paths,
                            "protocol_pdfs": proto_paths,
                            "force": False,
                        },
                        timeout=900,
                    )
                    st.session_state["study_bundle"] = res.get("bundle") or {}
                    if res.get("evidence_card"):
                        st.session_state["card"] = res["evidence_card"]
                    st.success(f"Bundle ready: `{res.get('study_id')}`")
                except Exception as exc:
                    st.error(str(exc))

        active_bundle = st.session_state.get("study_bundle") or {}
        if active_bundle.get("study_id"):
            st.caption(f"Active study_id: `{active_bundle['study_id']}`")
            for m in active_bundle.get("members") or []:
                st.caption(f"- [{m.get('doc_role')}] {Path(m.get('pdf_url') or '').name} ({m.get('chunk_count', 0)} chunks)")
                

def show_live(card: dict):
    live = card.get("live_evidence") or {}
    if not live:
        st.info("Load the scorecard first. Retraction, trial, and citation lookups are part of that response.")
        return
    if live.get("skipped"):
        st.info("Live lookups are off. Set LIVE_EVIDENCE=true on the API and reload.")
        return
    retracted = live.get("retracted")
    if retracted:
        st.error("This DOI is marked retracted.")
    else:
        st.success("No retraction was found for the paper DOI.")
    crossref = live.get("crossref") or {}
    if crossref.get("title"):
        st.write(crossref["title"])
    alerts = live.get("cited_paper_alerts") or []
    if alerts:
        st.warning("A cited DOI has a retraction or correction.")
        st.json(alerts)
    else:
        st.caption("Cited DOIs that were checked have no retraction or correction notice.")
    trials = live.get("trials") or []
    if trials:
        for trial in trials:
            switch = trial.get("outcome_switch") or {}
            st.write(f"{trial.get('nct_id')}: {trial.get('status')}")
            if trial.get("last_update_date"):
                st.caption(f"Last updated on ClinicalTrials.gov: {trial['last_update_date']}")
            if trial.get("amendment_note"):
                st.caption(f"Protocol note: {trial['amendment_note']}")
            ae = trial.get("adverse_events") or {}
            if ae.get("posted"):
                if ae.get("serious_summary"):
                    st.write(f"Posted AEs — {ae['serious_summary']}")
                if ae.get("top_events"):
                    st.dataframe(ae["top_events"], use_container_width=True, hide_index=True)
            else:
                st.caption("No posted adverse event results on ClinicalTrials.gov yet.")
            if switch.get("flag"):
                st.warning(switch.get("reason"))
    else:
        st.caption("No NCT number was printed in the paper, so ClinicalTrials.gov was not called.")
    citations = live.get("citations") or {}
    newer = citations.get("newer_citing_papers") or []
    if citations.get("cited_by_count") is not None:
        st.write(f"Cited by {citations['cited_by_count']} papers. Newer citing papers are listed, not judged.")
    if newer:
        st.dataframe(newer, use_container_width=True, hide_index=True)
    for error in live.get("errors") or []:
        st.caption(error)


def show_statistics(card: dict, chat_result: dict | None):
    rows = []
    for outcome in (card or {}).get("outcomes") or []:
        stats = outcome.get("statistics") or {}
        if not stats:
            continue
        rows.append({"Source": outcome.get("endpoint") or "outcome", **{key: stats.get(key) for key in (
            "measure", "estimate", "ci_low", "ci_high", "crosses_null", "significant_by_ci", "significant_by_p", "ci_p_disagree", "spin"
        )}})
    for check in (chat_result or {}).get("quote_checks") or []:
        for stats in check.get("statistics") or []:
            rows.append({"Source": (check.get("claim") or "")[:80], **{key: stats.get(key) for key in (
                "measure", "estimate", "ci_low", "ci_high", "crosses_null", "significant_by_ci", "significant_by_p", "ci_p_disagree", "spin"
            )}})
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.caption("No printed interval has been audited yet. A review that never prints a confidence interval stays empty.")


def show_matrix(matrix: dict):
    rows = []
    for row in matrix.get("rows") or []:
        outcomes = row.get("primary_outcomes") or [{}]
        first = outcomes[0]
        stats = first.get("statistics") or {}
        rows.append({
            "Paper": row.get("source_pdf"),
            "Design": row.get("study_design"),
            "N": row.get("sample_size"),
            "Intervention": row.get("intervention"),
            "Comparator": row.get("comparator"),
            "Primary endpoint": first.get("endpoint"),
            "Effect": first.get("effect"),
            "CI": first.get("ci"),
            "Crosses null": stats.get("crosses_null"),
            "Page": first.get("page"),
            "Median OS/PFS": row.get("median_os_pfs"),
            "Grade >=3 AEs": row.get("grade_3_plus_ae"),
            "Key limitations": row.get("key_limitations"),
        })
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
    for item in matrix.get("contradictions") or []:
        st.warning(f"Disagreement: {item.get('endpoints')}")
    for item in matrix.get("consensus") or []:
        st.success(f"{item.get('count')} papers agree on {item.get('shared_term')} ({item.get('direction')}).")
    for error in matrix.get("errors") or []:
        st.error(f"{error.get('source_pdf')}: {error.get('error')}")


st.set_page_config(page_title="Evidence Intelligence", layout="wide")
st.title("Evidence Intelligence")
st.caption("This page calls the API in src/app.py. Scorecard, checklist, live lookups, and interval checks come back together. Compare papers uses /matrix.")

st.session_state.setdefault("api_base", "http://127.0.0.1:5000")
force = False

with st.sidebar:
    if "user_id" not in st.session_state:
        st.session_state["user_id"] = (st.query_params.get("user") or "").strip().lower()
    st.text_input(
        "User ID",
        key="user_id",
        help="Required before upload or questions. The same id brings this person's papers back. Removing a paper deletes its chats.",
    )
    typed_user = current_user_id()
    _load_library_for_user(typed_user)
    if (st.session_state.get("user_id") or "").strip() and not typed_user:
        st.caption("Use 1–64 characters: a letter or digit first, then letters, digits, . _ @ -")
    elif typed_user and st.query_params.get("user") != typed_user:
        st.query_params["user"] = typed_user
    if not typed_user:
        st.info("Enter a user id before uploading a paper or asking a question.")
        uploaded = None
    else:
        uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    added = _absorb_uploads([uploaded] if uploaded is not None else [])
    library = st.session_state.get("library") or []
    if added:
        st.session_state["paper_pick"] = _library_index(added[-1])
    if library:
        pending = st.session_state.pop("paper_pick_next", None)
        if pending is not None:
            st.session_state["paper_pick"] = pending
        if not isinstance(st.session_state.get("paper_pick"), int) or st.session_state["paper_pick"] >= len(library):
            st.session_state["paper_pick"] = 0
        st.radio(
            "Loaded papers",
            options=list(range(len(library))),
            format_func=lambda index: f"{index + 1}. {library[index]['name']}",
            key="paper_pick",
        )
        active_path = library[st.session_state["paper_pick"]]["path"]
        if st.button("Remove this paper and its chats", key="delete_paper"):
            try:
                response = requests.delete(
                    f"{api_base()}/users/{typed_user}/papers",
                    json={"pdf_url": active_path},
                    timeout=60,
                )
                body = response.json()
                if response.status_code >= 400:
                    raise RuntimeError(body.get("error") or "The paper could not be removed.")
                st.session_state["library"] = [item for item in library if item["path"] != active_path]
                if st.session_state.get("pdf_url") == active_path:
                    _reset_conversation()
                st.session_state["paper_pick_next"] = 0
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        rebuild = st.session_state.pop("scorecard_force", False)
        if rebuild or active_path != st.session_state.get("scored_pdf"):
            with st.spinner("Reading the paper. The first load parses, indexes, and checks outside sources."):
                _load_scorecard(active_path, force=rebuild)
    render_study_bundle_panel()

card = st.session_state.get("card") or {}
if st.session_state.get("card_error"):
    st.error(st.session_state["card_error"])

score_tab, appraisal_tab, live_tab, stats_tab, matrix_tab, chat_tab = st.tabs(
    ["Scorecard", "Appraisal", "Live evidence", "Statistics", "Compare papers", "Chat"]
)

with score_tab:
    if card:
        show_card(card)
        if st.button("Rebuild scorecard"):
            st.session_state["scorecard_force"] = True
            st.rerun()
    else:
        st.info("Load a PDF from the sidebar. Each new upload stays in Loaded papers.")

with appraisal_tab:
    show_appraisal(card)

with live_tab:
    show_live(card)

with stats_tab:
    show_statistics(card, st.session_state.get("chat_result"))

with matrix_tab:
    st.write("Every PDF uploaded in this session is listed. Each path is one row. A disagreement is shown only when both papers print related intervals that do not agree.")
    if not current_user_id():
        st.info("Enter a user id in the sidebar before adding papers.")
        extra = []
    else:
        extra = st.file_uploader("Add more PDFs", type=["pdf"], accept_multiple_files=True, key="matrix_files")
    _absorb_uploads(extra)
    _sync_papers_text()
    paper_list = st.text_area("Papers", key="papers_text", height=120)
    if st.button("Build matrix"):
        typed = [line.strip() for line in paper_list.splitlines() if line.strip()]
        urls, dropped = unique_pdf_urls(typed)
        if dropped:
            st.warning("The same paper was listed more than once, so it is only one row: " + ", ".join(dropped))
        if len(urls) < 1:
            st.warning("Add at least one paper.")
        else:
            with st.spinner("Building one scorecard per paper."):
                try:
                    st.session_state["matrix"] = post_json("/matrix", {"pdf_urls": urls, "force": force})
                    st.session_state["matrix_error"] = ""
                except Exception as exc:
                    st.session_state["matrix_error"] = str(exc)
    if st.session_state.get("matrix_error"):
        st.error(st.session_state["matrix_error"])
    if st.session_state.get("matrix"):
        show_matrix(st.session_state["matrix"])

def chat_session_id() -> str:
    """One conversation per user, PDF, and calendar day.

    The same person coming back tomorrow gets a new session id and the same user id.
    Switching papers also starts a new session. Questions in one sitting stay together.
    """
    pdf_url = st.session_state.get("pdf_url") or ""
    identity = f"{current_user_id()}|{pdf_url}|{date.today().isoformat()}"
    if st.session_state.get("session_identity") != identity:
        st.session_state["session_identity"] = identity
        st.session_state["chat_session"] = uuid.uuid4().hex
        st.session_state["history"] = []
        st.session_state["chat_result"] = {}
    return st.session_state["chat_session"]


def send_feedback(trace_id: str, vote: str):
    post_json("/feedback", {"trace_id": trace_id, "vote": vote}, timeout=30)
    st.session_state.setdefault("feedback", {})[trace_id] = vote


with chat_tab:
    if not current_user_id():
        st.info("Enter a user id in the sidebar. Questions stay closed until that id is set.")
    elif not st.session_state.get("pdf_url"):
        st.info("Upload a PDF from the sidebar. It stays on this user id, including after a refresh.")
    else:
        who = current_user_id()
        st.caption(f"User {who} · day {date.today().isoformat()} · session {chat_session_id()}")
        with st.expander("Usage for this user"):
            try:
                usage = requests.get(f"{api_base()}/users/{who}", timeout=30)
                body = usage.json()
                if usage.status_code >= 400:
                    st.caption(body.get("error") or "Usage is not available yet.")
                else:
                    st.caption(
                        f"{body.get('sessions') or 0} sessions · {body.get('turns') or 0} questions · "
                        f"chat cost ${body.get('cost_usd') or 0}"
                    )
                    rows = body.get("by_session") or []
                    if rows:
                        st.dataframe(rows, use_container_width=True, hide_index=True)
                    else:
                        st.caption("No saved sessions for this id yet. Ask a question and open this again.")
            except Exception as exc:
                st.caption(str(exc))
        if "history" not in st.session_state:
            st.session_state["history"] = []
        votes = st.session_state.setdefault("feedback", {})
        for turn in st.session_state["history"]:
            with st.chat_message(turn["role"]):
                st.markdown(turn["content"])
                trace_id = turn.get("trace_id") or ""
                if turn["role"] != "assistant" or not trace_id:
                    continue
                current_vote = votes.get(trace_id)
                if current_vote == "up":
                    st.caption("Marked useful.")
                elif current_vote == "down":
                    st.caption("Marked not useful. A quality check runs on this answer in the background.")
                else:
                    useful, not_useful, _rest = st.columns([1, 1.4, 4])
                    if useful.button("Useful", key=f"up-{trace_id}"):
                        try:
                            send_feedback(trace_id, "up")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))
                    if not_useful.button("Not useful", key=f"down-{trace_id}"):
                        try:
                            send_feedback(trace_id, "down")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))
        question = st.chat_input("Ask about the loaded paper")
        if question:
            pdf_url = st.session_state.get("pdf_url")
            st.session_state["history"].append({"role": "user", "content": question})
            prior = []
            messages = st.session_state["history"][:-1]
            for index in range(0, len(messages) - 1, 2):
                if messages[index]["role"] == "user" and messages[index + 1]["role"] == "assistant":
                    prior.append({"human": messages[index]["content"], "ai": messages[index + 1]["content"]})
            with st.spinner("Answering from the indexed paper."):
                try:
                    payload = {
                        "pdf_url": pdf_url,
                        "query": question,
                        "history": prior,
                        "session_id": chat_session_id(),
                        "user_id": current_user_id(),
                        "session_day": date.today().isoformat(),
                    }
                    study_id = ((st.session_state.get("study_bundle") or {}).get("study_id") or "").strip()
                    if not study_id:
                        study_id = ((st.session_state.get("card") or {}).get("study_id") or "").strip()
                    if study_id:
                        payload["study_id"] = study_id
                    result = post_json("/chat", payload)
                    st.session_state["chat_result"] = result
                    st.session_state["history"].append({
                        "role": "assistant",
                        "content": result.get("answer") or "",
                        "trace_id": result.get("trace_id") or "",
                    })
                    if result.get("evidence_card"):
                        st.session_state["card"] = result["evidence_card"]
                except Exception as exc:
                    st.session_state["history"].append({"role": "assistant", "content": str(exc)})
            st.rerun()
        result = st.session_state.get("chat_result") or {}
        citations = result.get("citations") or []
        if citations:
            st.markdown("**Citations**")
            st.dataframe(
                [{
                    "Chunk": item.get("chunk"),
                    "Role": (item.get("metadata") or {}).get("doc_role") or "main",
                    "File": (item.get("metadata") or {}).get("bundle_source") or "",
                    "Page": (item.get("metadata") or {}).get("page"),
                    "Section": (item.get("metadata") or {}).get("section_category"),
                } for item in citations],
                use_container_width=True,
                hide_index=True,
            )
            pdf_url = st.session_state.get("pdf_url")
            if pdf_url and st.button("Highlight these citations on the PDF"):
                try:
                    painted = requests.post(
                        f"{api_base()}/highlight",
                        json={"pdf_url": pdf_url, "citations": citations},
                        timeout=120,
                    )
                    painted.raise_for_status()
                    st.download_button("Download highlighted PDF", data=painted.content, file_name="highlighted.pdf", mime="application/pdf")
                except Exception as exc:
                    st.error(str(exc))


def build_matrix_citation(row: dict, selection_key: str):
    """Build a /highlight-compatible citation dict from a chosen matrix cell."""
    if selection_key == "primary_outcome":
        outcomes = row.get("primary_outcomes") or []
        if not outcomes:
            return None
        first = outcomes[0]
        page = first.get("page")
        bbox = first.get("bbox")
        chunk_idx = first.get("chunk_index")
    else:
        meta = (row.get("field_meta") or {}).get(selection_key) or {}
        page = meta.get("page")
        bbox = meta.get("bbox")
        chunk_idx = meta.get("chunk_index")

    if page is None or not isinstance(bbox, dict):
        return None

    normalized_bbox = {
        "page": bbox.get("page", page),
        "x0": bbox.get("x0"),
        "y0": bbox.get("y0"),
        "x1": bbox.get("x1"),
        "y1": bbox.get("y1"),
    }
    if not all(isinstance(normalized_bbox[k], (int, float)) for k in ("x0", "y0", "x1", "y1")):
        return None

    chunk_label = f"CHUNK_{chunk_idx}" if isinstance(chunk_idx, int) else "CHUNK_0"
    return {
        "chunk": chunk_label,
        "page_content": "",
        "metadata": {
            "source": row.get("source_pdf") or "",
            "chunk_id": f"doc_{chunk_idx}" if isinstance(chunk_idx, int) else "unknown",
            "page": page,
            "section_category": "",
            "bbox": normalized_bbox,
        },
    }


def render_matrix_cell_highlighter(matrix_rows_list: list):
    """Let the user pick a matrix paper + column and download a PDF with that box highlighted."""
    if not matrix_rows_list:
        return
    st.markdown("**Highlight source location in PDF**")
    paper_options = [r.get("source_pdf") or f"Paper {i + 1}" for i, r in enumerate(matrix_rows_list)]
    selected_paper = st.selectbox("Paper", options=paper_options, key="matrix_hl_paper")
    row = matrix_rows_list[paper_options.index(selected_paper)]

    cell_options = [
        "primary_outcome",
        "median_os_pfs",
        "grade_3_plus_ae",
        "key_limitations",
        "study_design",
        "sample_size",
        "intervention",
        "comparator",
    ]
    selected_cell = st.selectbox("Column / field", options=cell_options, key="matrix_hl_field")
    citation = build_matrix_citation(row, selected_cell)

    if citation is None:
        st.caption("No bounding-box coordinates were recorded for this cell.")
        return

    st.caption(f"Target: Page {citation['metadata']['page']} (`{citation['chunk']}`)")
    if st.button("Prepare highlighted PDF for cell", key="matrix_hl_btn"):
        try:
            resp = requests.post(
                f"{api_base()}/highlight",
                json={"pdf_url": row.get("source_pdf"), "citations": [citation]},
                timeout=120,
            )
            resp.raise_for_status()
            st.session_state["matrix_highlighted_pdf"] = resp.content
            st.session_state["matrix_highlighted_name"] = f"{Path(row.get('source_pdf') or 'paper').stem}_{selected_cell}_highlighted.pdf"
        except Exception as exc:
            st.error(str(exc))

    if st.session_state.get("matrix_highlighted_pdf"):
        st.download_button(
            "Download cell-highlighted PDF",
            data=st.session_state["matrix_highlighted_pdf"],
            file_name=st.session_state.get("matrix_highlighted_name") or "highlighted.pdf",
            mime="application/pdf",
            key="matrix_hl_download",
        )

