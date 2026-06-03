import streamlit as st
from datetime import datetime
import uuid
import os
import sys
import re

REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.observability.logger import get_logger  # noqa: E402
from src.config import Config, get_device  # noqa: E402
from src.documents.session_store import SessionDocumentStore  # noqa: E402
from src.agent.graph import run_query  # noqa: E402
from src.ui_helpers import average_relevance, coerce_distance  # noqa: E402

logger = get_logger(__name__)

st.set_page_config(page_title="LexIQ — Legal Research Assistant", page_icon="⚖️", layout="wide")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "session_store" not in st.session_state:
    st.session_state.session_store = SessionDocumentStore(st.session_state.session_id)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "research_history" not in st.session_state:
    st.session_state.research_history = []

st.sidebar.markdown("# LexIQ")
st.sidebar.write(f"Model: {Config.OLLAMA_MODEL}")
st.sidebar.write(f"Device: {get_device()}")
st.sidebar.divider()
# Qwen3 thinking mode toggle
thinking_default = getattr(Config, 'OLLAMA_THINKING_MODE', False)
thinking_mode = st.sidebar.checkbox("Enable Qwen3 thinking mode (adds `think` param)", value=thinking_default)
# Update runtime config based on sidebar toggle so agent calls include the param
Config.OLLAMA_THINKING_MODE = bool(thinking_mode)

# Initialize filter variables with defaults
court_filter = None
date_after = None
date_before = None

with st.sidebar.expander("⚙️ Search Filters", expanded=False):
    court_filter = st.text_input("Filter by Court (optional):", placeholder="e.g., 'U.S. Supreme Court'", value="") or None
    date_after = st.text_input("Cases after (YYYY-MM-DD):", placeholder="2020-01-01", value="") or None
    date_before = st.text_input("Cases before (YYYY-MM-DD):", placeholder="2024-12-31", value="") or None

st.sidebar.divider()

# Document upload section
st.sidebar.subheader("📄 Upload Document")
uploaded_files = st.sidebar.file_uploader(
    "Upload legal documents (PDF, DOCX, TXT) to search for related sources",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
    key="sidebar_uploads"
)

if uploaded_files:
    from src.documents.parser import DocumentParser
    parser = DocumentParser()
    
    for file in uploaded_files:
        if file.name not in st.session_state.get("uploaded_docs", {}):
            with st.spinner(f"Processing {file.name}..."):
                try:
                    content = parser.parse_file(file)
                    if "uploaded_docs" not in st.session_state:
                        st.session_state.uploaded_docs = {}
                    st.session_state.uploaded_docs[file.name] = {
                        "content": content,
                        "size": file.size
                    }
                    st.sidebar.success(f"✅ {file.name} uploaded")
                except Exception as e:
                    st.sidebar.error(f"Error processing {file.name}: {str(e)}")

st.sidebar.divider()
st.sidebar.write("⚠️ LexIQ is a research tool, not legal advice.")

if st.sidebar.button("Clear Chat History"):
    st.session_state.messages = []
    st.session_state.research_history = []
    st.rerun()

st.title("⚖️ LexIQ — Legal Research Assistant")
st.write("Ask questions about U.S. case law, statutes, and regulations. LexIQ will search its knowledge base and provide sourced answers.")


def _source_key(source: dict) -> tuple:
    return (
        source.get("type"),
        source.get("citation"),
    )


def _source_status_rank(status: str | None) -> int:
    return 1 if status == "used" else 0


def _dedupe_sources(sources: list[dict]) -> list[dict]:
    seen: dict[tuple, dict] = {}
    for source in sources:
        key = _source_key(source)
        existing = seen.get(key)
        if existing is None or _source_status_rank(source.get("status")) > _source_status_rank(existing.get("status")):
            seen[key] = source
    return list(seen.values())


def _normalize_display_source_type(source_type: str | None) -> str:
    mapping = {
        'CASE': 'Case Law',
        'CASE LAW': 'Case Law',
        'STATUTE': 'U.S. Code',
        'U.S. CODE': 'U.S. Code',
        'REGULATION': 'Regulation',
        'TEXTBOOK': 'Textbook',
        'SESSION': 'Session Doc',
    }
    if not source_type:
        return 'Source'
    return mapping.get(source_type.upper(), source_type)


def _render_source_badge(status: str | None) -> str:
    if status == "used":
        return (
            "<span style=\"display:inline-block;padding:0.1rem 0.45rem;border-radius:999px;"
            "background:#166534;color:white;font-size:0.72rem;font-weight:700;line-height:1.4;\">"
            "USED</span>"
        )
    return (
        "<span style=\"display:inline-block;padding:0.1rem 0.45rem;border-radius:999px;"
        "background:#6b7280;color:white;font-size:0.72rem;font-weight:700;line-height:1.4;\">"
        "RETRIEVED</span>"
    )


def _render_treatment_badge(source: dict) -> str:
    tag = source.get('treatment_tag') or ''
    older_tag = source.get('older_authority_tag') or ''
    badges = []
    if tag:
        if 'followed' in tag:
            color = '#15803d'
        elif 'overruled' in tag or 'criticized' in tag:
            color = '#b45309'
        else:
            color = '#6b7280'
        badges.append(
            f"<span style=\"display:inline-block;margin-left:0.35rem;padding:0.08rem 0.4rem;border-radius:999px;"
            f"background:{color};color:white;font-size:0.68rem;font-weight:700;vertical-align:middle;\">{tag}</span>"
        )
    if older_tag:
        badges.append(
            f"<span style=\"display:inline-block;margin-left:0.35rem;padding:0.08rem 0.4rem;border-radius:999px;"
            f"background:#92400e;color:white;font-size:0.68rem;font-weight:700;vertical-align:middle;\">{older_tag}</span>"
        )
    return ''.join(badges)


def _render_irac_answer(answer: str):
    pattern = re.compile(r'^(Issue|Rule|Application|Conclusion):\s*$', re.MULTILINE)
    matches = list(pattern.finditer(answer or ''))
    if not matches:
        st.markdown(answer)
        return

    sections = []
    for index, match in enumerate(matches):
        title = match.group(1)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(answer)
        body = answer[start:end].strip()
        sections.append((title, body))

    for index, (title, body) in enumerate(sections):
        if index > 0:
            st.markdown('---')
        st.markdown(f"<span style='font-variant:small-caps; letter-spacing:0.06em; color:#6b7280; font-size:0.78rem;'>{title}</span>", unsafe_allow_html=True)
        st.markdown(body)

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("📎 Sources", expanded=False):
                for source in message["sources"]:
                    st.write(f"**{source['type']}**: {source['citation']}")
        if message.get("metrics"):
            metrics = message["metrics"]
            with st.expander("📊 Metrics", expanded=False):
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("📜 Cases", metrics.get("cases", 0))
                with col2:
                    st.metric("📋 Statutes", metrics.get("statutes", 0))
                with col3:
                    st.metric("⚖️ Regulations", metrics.get("regulations", 0))
                with col4:
                    st.metric("📚 Textbooks", metrics.get("textbooks", 0))
                st.caption(f"Total sources: {metrics.get('total', 0)}")

# Chat input
query = st.chat_input("Ask a legal research question...")
if query:
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": query})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(query)
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🔍 Researching legal sources..."):
            try:
                # Run the agent
                result = run_query(
                    query=query,
                    session_id=st.session_state.session_id,
                    history=st.session_state.research_history,
                    court_filter=court_filter,
                    date_after=date_after,
                    date_before=date_before
                )
                
                # Extract answer
                answer = result.get('final_answer', 'No answer generated')
                if not answer or answer.strip() == '':
                    answer = "I could not find relevant information to answer your question. Try rephrasing or searching for related terms."
                
                # Display answer
                if Config.ENABLE_IRAC_FORMAT:
                    _render_irac_answer(answer)
                else:
                    st.markdown(answer)

                if result.get('decomposition_fired') and result.get('research_sub_questions'):
                    with st.expander("Query breakdown", expanded=False):
                        for index, item in enumerate(result.get('research_sub_questions') or [], start=1):
                            st.write(f"{index}. {item}")

                jurisdiction_hint = result.get('jurisdiction_hint') or {}
                if jurisdiction_hint.get('confidence', 0.0) >= 0.6 and jurisdiction_hint.get('level') not in (None, 'unknown'):
                    parts = []
                    if jurisdiction_hint.get('circuit'):
                        parts.append(f"{jurisdiction_hint.get('circuit')} Circuit")
                    elif jurisdiction_hint.get('level') == 'scotus':
                        parts.append('SCOTUS')
                    elif jurisdiction_hint.get('state'):
                        parts.append(jurisdiction_hint.get('state'))
                    else:
                        parts.append(jurisdiction_hint.get('level').title())
                    st.info(f"Detected jurisdiction: {parts[0]} — results weighted accordingly.")
                
                # Show uploaded documents if available
                if st.session_state.get("uploaded_docs"):
                    st.info(f"📄 **Context from uploaded documents:** {len(st.session_state.uploaded_docs)} document(s) included in search")
                
                # Collect sources from results. Prefer showing the sources actually included in the prompt (used_sources) when available.
                sources = []
                used = result.get('used_sources') or []
                used_source_keys = set()
                if used:
                    # used_sources entries are dicts with keys: type, citation, score, distance
                    for u in used:
                        try:
                            t = _normalize_display_source_type(u.get('type'))
                            citation = u.get('citation') or 'Unknown'
                            source = {
                                "type": t,
                                "citation": citation,
                                "distance": coerce_distance(u.get('distance')),
                                "status": "used",
                                "treatment_tag": u.get('treatment_tag') or u.get('treatment') or '',
                                "older_authority_tag": u.get('older_authority_tag') or '',
                            }
                            sources.append(source)
                            used_source_keys.add(_source_key(source))
                        except Exception:
                            continue
                else:
                    try:
                        cases = result.get('retrieved_cases', []) if isinstance(result.get('retrieved_cases'), list) else []
                        for case in cases:
                            if isinstance(case, dict):
                                meta = case.get('metadata', {})
                                case_name = meta.get('case_name', 'Unknown')
                                citation = meta.get('bluebook_cite') or case_name
                                sources.append({
                                    "type": "Case Law",
                                    "citation": citation,
                                    "distance": coerce_distance(case.get('distance')),
                                    "status": "retrieved",
                                    "treatment_tag": case.get('treatment_tag') or case.get('treatment') or '',
                                    "older_authority_tag": case.get('older_authority_tag') or '',
                                })
                    except Exception as e:
                        logger.warning(f"Error processing cases: {str(e)}")
                
                try:
                    statutes = result.get('retrieved_statutes', []) if isinstance(result.get('retrieved_statutes'), list) else []
                    for statute in statutes:
                        if isinstance(statute, dict):
                            meta = statute.get('metadata', {})
                            citation = meta.get('usc_citation', 'Unknown')
                            sources.append({
                                "type": "U.S. Code",
                                "citation": citation,
                                "distance": coerce_distance(statute.get('distance')),
                                "status": "retrieved" if _source_key({"type": "U.S. Code", "citation": citation}) not in used_source_keys else "used",
                                "treatment_tag": statute.get('treatment_tag') or statute.get('treatment') or '',
                                "older_authority_tag": statute.get('older_authority_tag') or '',
                            })
                except Exception as e:
                    logger.warning(f"Error processing statutes: {str(e)}")
                
                try:
                    regs = result.get('retrieved_regs', []) if isinstance(result.get('retrieved_regs'), list) else []
                    for reg in regs:
                        if isinstance(reg, dict):
                            meta = reg.get('metadata', {})
                            citation = meta.get('cfr_citation', 'Unknown')
                            sources.append({
                                "type": "Regulation",
                                "citation": citation,
                                "distance": coerce_distance(reg.get('distance')),
                                "status": "retrieved" if _source_key({"type": "Regulation", "citation": citation}) not in used_source_keys else "used",
                                "treatment_tag": reg.get('treatment_tag') or reg.get('treatment') or '',
                                "older_authority_tag": reg.get('older_authority_tag') or '',
                            })
                except Exception as e:
                    logger.warning(f"Error processing regulations: {str(e)}")

                try:
                    textbooks = result.get('retrieved_textbooks', []) if isinstance(result.get('retrieved_textbooks'), list) else []
                    for textbook in textbooks:
                        if isinstance(textbook, dict):
                            meta = textbook.get('metadata', {})
                            citation = meta.get('book_title') or meta.get('source_filename') or meta.get('textbook_id') or 'Unknown'
                            sources.append({
                                "type": "Textbook",
                                "citation": citation,
                                "distance": coerce_distance(textbook.get('distance')),
                                "status": "retrieved" if _source_key({"type": "Textbook", "citation": citation}) not in used_source_keys else "used",
                                "treatment_tag": textbook.get('treatment_tag') or textbook.get('treatment') or '',
                                "older_authority_tag": textbook.get('older_authority_tag') or '',
                            })
                except Exception as e:
                    logger.warning(f"Error processing textbooks: {str(e)}")
                
                sources = _dedupe_sources(sources)

                used_count = len([s for s in sources if s.get('status') == 'used'])
                retrieved_only_count = len(sources) - used_count

                # Display sources
                if sources:
                    with st.expander(f"📎 Sources ({len(sources)})", expanded=True):
                        st.caption(f"{used_count} used in prompt, {retrieved_only_count} retrieved only")
                        for source in sources:
                            badge = _render_source_badge(source.get('status'))
                            treatment_badge = _render_treatment_badge(source)
                            st.markdown(
                                f"**{source['type']}**: {source['citation']} {badge}{treatment_badge}",
                                unsafe_allow_html=True,
                            )

                if result.get('answer_attribution'):
                    grounding_pct = result.get('answer_grounding_percentage')
                    if grounding_pct is None:
                        grounding_pct = 0.0
                    if any(item.get('label') != 'grounded' for item in result.get('answer_attribution') or []):
                        with st.expander("Answer grounding analysis", expanded=False):
                            st.write(f"Grounding score: {grounding_pct:.1f}%")
                            for item in result.get('answer_attribution') or []:
                                label = item.get('label')
                                if label == 'grounded':
                                    color = '#166534'
                                elif label == 'partial':
                                    color = '#b45309'
                                else:
                                    color = '#b91c1c'
                                st.markdown(
                                    f"<span style='color:{color};font-weight:700;'>{label.title()}</span> "
                                    f"<span style='color:#374151;'>({item.get('score', 0.0):.2f})</span> — "
                                    f"{item.get('sentence')}<br/>"
                                    f"<span style='color:#6b7280;'>Best source: {item.get('best_source_id') or 'n/a'}</span>",
                                    unsafe_allow_html=True,
                                )
                
                # Calculate and display metrics
                metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
                
                cases_retrieved = len([s for s in sources if s['type'] == 'Case Law'])
                statutes_retrieved = len([s for s in sources if s['type'] == 'U.S. Code'])
                regs_retrieved = len([s for s in sources if s['type'] == 'Regulation'])
                textbooks_retrieved = len([s for s in sources if s['type'] == 'Textbook'])
                
                with metrics_col1:
                    st.metric("📜 Cases Retrieved", cases_retrieved)
                
                with metrics_col2:
                    st.metric("📋 Statutes Retrieved", statutes_retrieved)
                
                with metrics_col3:
                    st.metric("⚖️ Regulations Retrieved", regs_retrieved)

                if textbooks_retrieved > 0:
                    st.metric("📚 Textbooks Retrieved", textbooks_retrieved)
                
                # Calculate average relevance scores (1 - distance, normalized)
                if cases_retrieved > 0:
                    cases = [s for s in sources if s['type'] == 'Case Law']
                    avg_case_score = average_relevance(cases)
                    st.write(f"**Case Relevance Score:** {avg_case_score:.1%}" if avg_case_score is not None else "**Case Relevance Score:** n/a")
                
                if statutes_retrieved > 0:
                    statutes = [s for s in sources if s['type'] == 'U.S. Code']
                    avg_stat_score = average_relevance(statutes)
                    st.write(f"**Statute Relevance Score:** {avg_stat_score:.1%}" if avg_stat_score is not None else "**Statute Relevance Score:** n/a")
                
                if regs_retrieved > 0:
                    regs = [s for s in sources if s['type'] == 'Regulation']
                    avg_reg_score = average_relevance(regs)
                    st.write(f"**Regulation Relevance Score:** {avg_reg_score:.1%}" if avg_reg_score is not None else "**Regulation Relevance Score:** n/a")
                
                # Overall coverage metric
                total_sources = cases_retrieved + statutes_retrieved + regs_retrieved + textbooks_retrieved
                if total_sources > 0:
                    st.divider()
                    coverage_text = f"✓ **Query Coverage:** Found {total_sources} relevant legal sources across {sum([1 for x in [cases_retrieved, statutes_retrieved, regs_retrieved, textbooks_retrieved] if x > 0])} source types"
                    st.info(coverage_text)
                
                # Add to message history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "metrics": {
                        "cases": cases_retrieved,
                        "statutes": statutes_retrieved,
                        "regulations": regs_retrieved,
                            "textbooks": textbooks_retrieved,
                        "total": total_sources
                    }
                })
                
                # Add to research history for context
                st.session_state.research_history.append({
                    "query": query,
                    "answer": answer,
                    "timestamp": datetime.now().isoformat()
                })
                
            except RuntimeError as e:
                error_msg = f"⚠️ Error: {str(e)}"
                st.error(error_msg)
                logger.error(str(e))
            except Exception as e:
                import traceback
                error_msg = f"⚠️ An error occurred: {str(e)}"
                st.error(error_msg)
                logger.error(f"Error: {str(e)}\nTraceback: {traceback.format_exc()}")
                # Try to provide more debugging info
                try:
                    logger.debug(f"Result type: {type(result)}, Result: {result}")
                except Exception:
                    pass
