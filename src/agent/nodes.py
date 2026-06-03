import requests
import json
import re
import time
from src.agent.state import AgentState
from src.observability.logger import get_logger
from src.config import Config
from src.agent import tools
from src.agent.citation import extract_citations_from_text, format_bluebook_case, parse_citation, format_bluebook_statute, format_bluebook_regulation
from src.agent.decomposer import decompose_query
from src.agent.jurisdiction_detector import detect_jurisdiction
from src.agent.attribution import AttributionScorer
from src.observability.logger import timing_span

logger = get_logger(__name__)

OLLAMA = Config.OLLAMA_BASE_URL
MODEL = Config.OLLAMA_MODEL


def _normalize_source_type(label: str) -> str:
    mapping = {
        'CASE': 'Case Law',
        'STATUTE': 'U.S. Code',
        'REGULATION': 'Regulation',
        'TEXTBOOK': 'Textbook',
        'SESSION': 'Session Doc',
    }
    return mapping.get(label, label.title() if isinstance(label, str) else 'Source')


def _call_ollama(prompt: str) -> str:
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "temperature": Config.OLLAMA_TEMPERATURE,
        "top_p": Config.OLLAMA_TOP_P,
        "top_k": Config.OLLAMA_TOP_K,
        "num_predict": getattr(Config, 'OLLAMA_NUM_PREDICT', 4096),
    }
    try:
        # Use longer timeout for local LLM inference (up to 5 minutes)
        # Include explicit think param for Qwen3 models to avoid inconsistent latency
        payload["think"] = bool(getattr(Config, 'OLLAMA_THINKING_MODE', False))
        resp = requests.post(f"{OLLAMA}/api/generate", json=payload, timeout=300)
        resp.raise_for_status()
        data = resp.json()
        raw = data.get('response', '')
        # If thinking traces are returned under <think>...</think>, strip them from user-facing output
        try:
            if getattr(Config, 'OLLAMA_THINKING_MODE', False):
                think_block = re.search(r"<think>(.*?)</think>", raw, flags=re.S)
                if think_block:
                    logger.debug("Ollama thinking trace: %s", think_block.group(1))
                # remove all think blocks
                cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
            else:
                cleaned = raw
        except Exception:
            cleaned = raw
        return cleaned
    except requests.exceptions.Timeout:
        logger.error("Ollama request timed out. The model may still be loading.")
        raise RuntimeError(f"Ollama request timed out (5 min). Make sure the model is loaded: ollama pull {MODEL}")
    except requests.exceptions.ConnectionError:
        logger.error("Could not connect to Ollama")
        raise RuntimeError("Could not connect to Ollama. Start it with: ollama serve")
    except requests.exceptions.RequestException as e:
        logger.error(str(e))
        raise RuntimeError("Ollama is not running. Start it with: ollama serve")


def _normalize_chunk_text(text: str) -> str:
    normalized = re.sub(r"\s+", " ", (text or "").lower()).strip()
    normalized = re.sub(r"\s*([\.,;:!?])\s*", r"\1", normalized)
    return normalized


def _chunk_source_id(result: dict) -> str:
    if not isinstance(result, dict):
        return ''
    metadata = result.get('metadata') if isinstance(result.get('metadata'), dict) else {}
    provenance = result.get('provenance') if isinstance(result.get('provenance'), dict) else {}
    candidates = [
        result.get('source_id'),
        metadata.get('source_id'),
        metadata.get('chunk_id'),
        metadata.get('id'),
        provenance.get('source_id'),
        provenance.get('chunk_id'),
        provenance.get('node_id'),
        provenance.get('graph_node_id'),
    ]
    for candidate in candidates:
        if candidate is not None and str(candidate).strip():
            return str(candidate).strip()
    return ''


def _dedupe_retrieved_chunks(results: list[dict]) -> list[dict]:
    if not results:
        return []

    seen = set()
    deduped = []
    removed = 0

    for result in results:
        if not isinstance(result, dict):
            continue
        source_id = _chunk_source_id(result)
        text = _normalize_chunk_text(result.get('text', ''))
        if not text:
            continue
        key = (source_id, text)
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        deduped.append(result)

    if removed:
        logger.info(f"Removed {removed} duplicate retrieved chunk(s) before prompt assembly")
    return deduped


INLINE_SOURCE_RE = re.compile(r"\[Source:\s*([^\]]+?)\s*\]")


def _normalize_reference(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "")).lower().strip()


def _allowed_source_references(used_sources: list[dict]) -> set[str]:
    allowed = set()
    for source in used_sources or []:
        if not isinstance(source, dict):
            continue
        for field in ('citation', 'source_id'):
            value = source.get(field)
            if value:
                allowed.add(_normalize_reference(str(value)))
    return allowed


def _build_source_text_map(case_parts: list[str], other_parts: list[str]) -> dict:
    """Parse the assembled source blocks and return a mapping of normalized citation -> TEXT block."""
    mapping = {}
    for block in (case_parts or []) + (other_parts or []):
        try:
            lines = block.splitlines()
            citation_line = next((ln for ln in lines if ln.startswith('CITATION:')), '')
            text_line = next((ln for ln in lines if ln.startswith('TEXT:')), '')
            full_text_line = next((ln for ln in lines if ln.startswith('FULL_TEXT:')), '')
            citation = citation_line.replace('CITATION:', '').strip() if citation_line else ''
            # prefer FULL_TEXT when available as the authoritative backup
            text = full_text_line.replace('FULL_TEXT:', '').strip() if full_text_line else (text_line.replace('TEXT:', '').strip() if text_line else '')
            if citation and text:
                mapping[_normalize_reference(citation)] = text
        except Exception:
            continue
    return mapping


def _get_sentence_for_index(text: str, idx: int) -> str:
    # find sentence boundaries around idx (simple punctuation-based)
    if not text:
        return ''
    start = text.rfind('.', 0, idx)
    qstart = text.rfind('?', 0, idx)
    estart = text.rfind('!', 0, idx)
    spos = max(start, qstart, estart)
    if spos == -1:
        spos = 0
    else:
        spos = spos + 1
    end_dot = text.find('.', idx)
    end_q = text.find('?', idx)
    end_e = text.find('!', idx)
    ends = [e for e in (end_dot, end_q, end_e) if e != -1]
    epos = min(ends) if ends else len(text)
    return text[spos:epos+1].strip()


def _sentence_supported_by_source(sentence: str, source_text: str, min_ngram:int=6) -> bool:
    """Return True if any contiguous n-word substring of `sentence` appears in `source_text`.
    This is a conservative grounding check to avoid hallucinated attributions.
    """
    if not sentence or not source_text:
        return False
    # normalize
    s_norm = re.sub(r"\s+", " ", sentence.lower()).strip()
    src_norm = re.sub(r"\s+", " ", source_text.lower()).strip()
    words = [w for w in re.findall(r"\w+", s_norm) if w]
    if len(words) < min_ngram:
        # For very short sentences/phrases, be permissive (avoid false positives)
        return True
    # check contiguous n-gram presence
    for i in range(0, len(words) - min_ngram + 1):
        gram = ' '.join(words[i:i+min_ngram])
        if gram in src_norm:
            return True
    return False


def _strict_grounding_repair_for_citations(problem_citations: list[str], source_text_map: dict, original_resp: str) -> dict:
    """Ask the LLM to produce strictly grounded summaries/quotes for the listed citations.
    Returns a dict mapping normalized citation -> replacement text (summary + quote) or None if no support.
    """
    # Build mandatory context with the exact TEXT blocks
    blocks = []
    for cit in problem_citations:
        norm = _normalize_reference(cit)
        text = source_text_map.get(norm, '')
        blocks.append(f"CITATION: {cit}\nTEXT: {text}\n")

    # Construct a concise JSON-returning prompt
    prompt = """You were asked to ground your draft answer in the provided source TEXT blocks.\n\n"""
    prompt += "MANDATORY CONTEXT (use ONLY these TEXT blocks, do not invent):\n\n"
    prompt += "\n\n".join(blocks)
    prompt += "\n\nTASK: For each `CITATION` above, produce a JSON object mapping the citation string to either:\n"
    prompt += "- an object with keys `summary` (one short paragraph, 1-3 sentences) and `quote` (the exact quoted snippet from the TEXT block you used); OR\n"
    prompt += "- the string `NO_SUPPORT` if no appropriate supporting text exists.\n\n"
    prompt += "Return ONLY valid JSON. Example:\n{\"Citation A\": {\"summary\": \"...\", \"quote\": \"...\"}, \"Citation B\": \"NO_SUPPORT\"}\n\n"
    # Also remind the model to add inline source references in the expected format
    prompt += "ORIGINAL DRAFT (for context):\n" + original_resp + "\n\n"
    prompt += "Add inline source references in the form [Source: <exact citation>] after each factual sentence.\n\n"
    try:
        with timing_span(logger, "generation.answer"):
            resp = _call_ollama(prompt)
        j = json.loads(resp)
        return j if isinstance(j, dict) else {}
    except Exception:
        return {}


def _sanitize_inline_source_references(text: str, allowed_refs: set[str]) -> tuple[str, list[str]]:
    removed: list[str] = []

    def replace(match: re.Match) -> str:
        ref = match.group(1).strip()
        if _normalize_reference(ref) in allowed_refs:
            return f"[Source: {ref}]"
        removed.append(ref)
        return ""

    sanitized = INLINE_SOURCE_RE.sub(replace, text or "")
    # Remove any bracketed tokens that do not contain alphanumeric characters (e.g., '[.]', '[]')
    def _clean_empty_brackets(m: re.Match) -> str:
        inner = m.group(1) or ''
        if not re.search(r"[A-Za-z0-9]", inner):
            return ''
        return m.group(0)

    sanitized = re.sub(r"\[([^\]]*?)\]", _clean_empty_brackets, sanitized)
    sanitized = re.sub(r"[ \t]{2,}", " ", sanitized)
    sanitized = re.sub(r"\n{3,}", "\n\n", sanitized).strip()
    return sanitized, removed


def _filter_citations_against_sources(citations: list[str], allowed_refs: set[str]) -> tuple[list[str], list[str]]:
    kept = []
    removed = []
    for citation in citations or []:
        normalized = _normalize_reference(citation)
        if normalized in allowed_refs:
            kept.append(citation)
        else:
            removed.append(citation)
    return kept, removed


def _sanitize_sources_used_block(text: str, allowed_refs: set[str]) -> tuple[str, list[str]]:
    if not text or 'Sources used:' not in text:
        return text, []

    removed: list[str] = []
    lines = text.splitlines()
    result_lines: list[str] = []
    in_sources = False
    for line in lines:
        if line.strip().lower().startswith('sources used:'):
            in_sources = True
            result_lines.append(line)
            continue
        if in_sources:
            if not line.strip():
                result_lines.append(line)
                in_sources = False
                continue
            citations = extract_citations_from_text(line)
            if citations:
                cleaned_line = line
                for citation in citations:
                    if _normalize_reference(citation) not in allowed_refs:
                        cleaned_line = cleaned_line.replace(citation, '[citation removed — not in retrieved sources]')
                        removed.append(citation)
                result_lines.append(cleaned_line)
                continue
        result_lines.append(line)

    return '\n'.join(result_lines), removed


def _build_irac_prompt(query: str, formatted_context: str, source_coverage: str, retrieval_warning_text: str, used_sources: list[dict], research_sub_questions: list[str] | None = None) -> str:
    citations = []
    for source in used_sources or []:
        citation = source.get('citation')
        if citation and citation not in citations:
            citations.append(citation)

    sub_question_block = ''
    if research_sub_questions:
        sub_question_block = 'Research sub-questions considered:\n' + '\n'.join([f'- {item}' for item in research_sub_questions]) + '\n\n'

    sources_used_block = '\n'.join([f'- {citation}' for citation in citations]) if citations else '- No directly on-point authority was retrieved.'

    authority_hierarchy = """
AUTHORITY HIERARCHY (follow this when sources conflict):
1. U.S. Constitution and SCOTUS opinions — binding on all courts.
2. Statutes (U.S. Code) and regulations (CFR) — binding federal law; regulations are subordinate to statutes.
3. Circuit Court of Appeals opinions — binding within that circuit only. Treat opinions from other circuits as persuasive only and say so explicitly.
4. District Court opinions — persuasive only; never treat as binding precedent.
5. Textbooks and secondary sources — background and interpretation only; not legal authority.

When sources conflict, apply this hierarchy and explicitly note the conflict rather than silently preferring one source over another.
"""

    # IRAC system header with stronger hedging
    header = (
        "You are LexIQ, a legal research assistant. You must answer strictly in IRAC format and in English, regardless of the language of the question or sources. "
        "You have no independent legal knowledge — every legal claim you make must be traceable to a source in the SOURCES block below."
    )

    # Rule section: include holding vs dicta guidance
    rule_section = """
Rule:
- State the controlling legal rule(s).
- Distinguish between a court's holding (what the court decided was necessary to resolve the case) and dicta (observations made in passing that were not necessary to the decision). Holdings are binding; dicta are persuasive at most. Label each rule statement as (holding) or (dicta) in parentheses after the citation.
- Every rule statement must be followed immediately by a parenthetical citing the specific retrieved source using the exact case name or statute title from the SOURCES block.
- No paraphrasing of citation strings and no invented citations.
- If no retrieved source directly states the rule, explicitly say: "No directly on-point authority was retrieved."
"""

    # Application section with non-binding jurisdiction flag
    application_section = """
Application:
- Apply the rule to the facts or question.
- Reference sources by the same citation used in the Rule section.
- Do not introduce any authority not cited in the Rule section.
- If a cited case is from a circuit or jurisdiction that does not bind the relevant forum, note this explicitly: e.g., "(persuasive authority — 5th Cir., not binding in 9th Cir.)".
- If the rule does not cleanly apply to the facts or question, say so explicitly rather than forcing an inference. Describe what additional facts or authority would be needed to resolve the gap.
"""

    # Cannot-answer standing instruction
    fallback_answer = (
        'MUST: If the retrieved sources are insufficient to answer the question with reasonable confidence, state that limitation directly and specifically, then continue with a clearly labeled best-effort answer based on general legal principles or background knowledge. '
        'Separate any such best-effort reasoning from source-grounded claims, identify what type of authority is missing (e.g., "No on-point case law was retrieved for this circuit," or "The retrieved statute does not address this scenario"), and do not invent citations.'
    )

    return f"""{header}

{authority_hierarchy}

{f'RETRIEVAL WARNINGS:\n{retrieval_warning_text}\n' if retrieval_warning_text else ''}

SOURCES (with relevance scores where available):
{formatted_context}

{source_coverage}

QUESTION: {query}

{sub_question_block}{rule_section}

{application_section}

Conclusion:
- One to two sentences answering the question directly.

Best-Effort Answer:
- If the sources are thin or indirect, continue with a clearly labeled best-effort answer that is separate from the source-grounded conclusion.

{fallback_answer}
"""


def route_query(state: AgentState) -> AgentState:
    prompt = (
        f"Given the legal query below, determine which knowledge sources are needed. "
        f"Return a JSON object with boolean fields: "
        f'{{\"needs_cases\": true/false, \\"needs_statutes\\": true/false, \\"needs_regulations\\": true/false, \\"needs_textbooks\\": true/false, \\"needs_session_docs\\": true/false}} '
        f"Query: {state['query']}"
    )
    try:
        # keep a copy of the original prompt text in case downstream repairs overwrite
        resp = _call_ollama(prompt)
        # try parse JSON
        j = json.loads(resp)
        calls = []
        if j.get('needs_cases'):
            calls.append('case_law')
        if j.get('needs_statutes'):
            calls.append('statute')
        if j.get('needs_regulations'):
            calls.append('regulation')
        if j.get('needs_textbooks'):
            calls.append('textbook')
        if j.get('needs_session_docs'):
            calls.append('session')
        state['tool_calls'] = calls
    except Exception:
        state['tool_calls'] = ['case_law','statute','regulation','textbook','session']
    logger.info(f"Routing decision: {state['tool_calls']}")
    return state


def retrieve_node(state: AgentState) -> AgentState:
    calls = state.get('tool_calls', [])
    retrieval_warnings = state.get('retrieval_warnings', []) or []
    retrieval_confidence = state.get('retrieval_confidence', {}) or {}
    state['decomposition_fired'] = False
    state['research_sub_questions'] = []
    state['decomposition_latency_s'] = None

    jurisdiction_hint = detect_jurisdiction(state.get('query', '')) if getattr(Config, 'ENABLE_JURISDICTION_DETECTION', False) else None
    if jurisdiction_hint and jurisdiction_hint.confidence >= 0.6:
        state['jurisdiction_hint'] = {
            'level': jurisdiction_hint.level,
            'circuit': jurisdiction_hint.circuit,
            'state': jurisdiction_hint.state,
            'confidence': jurisdiction_hint.confidence,
        }
    else:
        state['jurisdiction_hint'] = {
            'level': 'unknown',
            'circuit': None,
            'state': None,
            'confidence': 0.0,
        }

    sub_questions = None
    if getattr(Config, 'ENABLE_QUERY_DECOMPOSITION', False):
        started = time.perf_counter()
        sub_questions = decompose_query(state.get('query', ''))
        state['decomposition_latency_s'] = round(time.perf_counter() - started, 3)
        if sub_questions and len(sub_questions) > 1:
            state['decomposition_fired'] = True
            state['research_sub_questions'] = sub_questions
            logger.info(
                f"Query decomposition produced {len(sub_questions)} sub-questions in {state['decomposition_latency_s']:.3f}s"
            )
        else:
            logger.info(f"Query decomposition did not split the query in {state['decomposition_latency_s']:.3f}s")

    def confidence_threshold(source_label: str) -> float:
        mapping = {
            'case_law': Config.RETRIEVAL_CONFIDENCE_THRESHOLD_CASES,
            'statute': Config.RETRIEVAL_CONFIDENCE_THRESHOLD_STATUTES,
            'regulation': Config.RETRIEVAL_CONFIDENCE_THRESHOLD_REGULATIONS,
            'textbook': Config.RETRIEVAL_CONFIDENCE_THRESHOLD_DEFAULT,
            'session': Config.RETRIEVAL_CONFIDENCE_THRESHOLD_SESSION,
        }
        return float(mapping.get(source_label, Config.RETRIEVAL_CONFIDENCE_THRESHOLD_DEFAULT))

    def unpack_results(payload):
        if isinstance(payload, dict):
            return payload.get('results', []), payload.get('trace', {})
        return payload or [], {}

    def maybe_gate(label: str, query_text: str, fetch_fn, fetch_kwargs: dict):
        nonlocal retrieval_warnings, retrieval_confidence
        threshold = confidence_threshold(label)
        initial_payload = fetch_fn(query_text, debug=True, aggressive=False, **fetch_kwargs)
        initial_results, initial_trace = unpack_results(initial_payload)
        initial_avg = float(initial_trace.get('average_score') or 0.0)
        best_results = initial_results
        best_trace = dict(initial_trace)
        best_avg = initial_avg

        if initial_avg < threshold and Config.RETRIEVAL_CONFIDENCE_REWRITE_ENABLED:
            retry_payload = fetch_fn(query_text, debug=True, aggressive=True, **fetch_kwargs)
            retry_results, retry_trace = unpack_results(retry_payload)
            retry_avg = float(retry_trace.get('average_score') or 0.0)
            if retry_results and (retry_avg > best_avg or retry_avg >= threshold):
                best_results = retry_results
                best_trace = dict(retry_trace)
                best_avg = retry_avg
            else:
                best_trace['rewrite_attempted'] = True
                best_trace['rewrite_average_score'] = retry_avg
                best_trace['rewrite_result_count'] = len(retry_results)

            if best_avg < threshold:
                retrieval_warnings.append(
                    f"Low-confidence retrieval for {label.replace('_', ' ')}: average relevance {best_avg:.2f} below threshold {threshold:.2f} after rewrite/expansion."
                )

        retrieval_confidence[label] = {
            'average_score': best_avg,
            'threshold': threshold,
            'result_count': len(best_results),
            'rewrite_attempted': best_avg < threshold or initial_avg < threshold,
        }
        return best_results

    def retrieve_for_query(query_text: str):
        retrieved = {
            'retrieved_cases': [],
            'retrieved_statutes': [],
            'retrieved_regs': [],
            'retrieved_textbooks': [],
            'retrieved_session': [],
        }

        if 'case_law' in calls:
            try:
                retrieved['retrieved_cases'] = maybe_gate(
                    'case_law',
                    query_text,
                    tools.case_law_search,
                    {'court_filter': state.get('court_filter'), 'date_after': state.get('date_after'), 'date_before': state.get('date_before')},
                )
            except Exception as e:
                logger.error(str(e))
        if 'statute' in calls:
            try:
                retrieved['retrieved_statutes'] = maybe_gate('statute', query_text, tools.statute_search, {})
            except Exception as e:
                logger.error(str(e))
        if 'regulation' in calls:
            try:
                retrieved['retrieved_regs'] = maybe_gate('regulation', query_text, tools.regulation_search, {})
            except Exception as e:
                logger.error(str(e))
        if 'textbook' in calls:
            try:
                retrieved['retrieved_textbooks'] = maybe_gate('textbook', query_text, tools.textbook_search, {})
            except Exception as e:
                logger.error(str(e))
        if 'session' in calls and state.get('session_id'):
            try:
                retrieved['retrieved_session'] = tools.session_document_search(query_text, state['session_id'])
            except Exception as e:
                logger.error(str(e))
        return retrieved

    query_texts = [state.get('query', '')]
    if state.get('decomposition_fired') and state.get('research_sub_questions'):
        query_texts = list(state['research_sub_questions'])

    merged = {
        'retrieved_cases': [],
        'retrieved_statutes': [],
        'retrieved_regs': [],
        'retrieved_textbooks': [],
        'retrieved_session': [],
    }

    for query_text in query_texts:
        partial = retrieve_for_query(query_text)
        for key in merged:
            merged[key].extend(partial.get(key, []))

    state['retrieved_cases'] = _dedupe_retrieved_chunks(merged['retrieved_cases'])
    state['retrieved_statutes'] = _dedupe_retrieved_chunks(merged['retrieved_statutes'])
    state['retrieved_regs'] = _dedupe_retrieved_chunks(merged['retrieved_regs'])
    state['retrieved_textbooks'] = _dedupe_retrieved_chunks(merged['retrieved_textbooks'])
    state['retrieved_session'] = _dedupe_retrieved_chunks(merged['retrieved_session'])

    family_to_state_key = {
        'case_law': 'retrieved_cases',
        'statute': 'retrieved_statutes',
        'regulation': 'retrieved_regs',
        'textbook': 'retrieved_textbooks',
        'session': 'retrieved_session',
    }

    family_order = ['case_law', 'statute', 'regulation', 'textbook', 'session']
    family_confidence = {}
    for family in family_order:
        conf = retrieval_confidence.get(family, {}) or {}
        try:
            avg = float(conf.get('average_score') or 0.0)
        except Exception:
            avg = 0.0
        try:
            threshold = float(conf.get('threshold') or confidence_threshold(family))
        except Exception:
            threshold = confidence_threshold(family)
        family_confidence[family] = {
            'average_score': avg,
            'threshold': threshold,
            'result_count': int(conf.get('result_count') or len(state.get(family_to_state_key[family], []) or [])),
        }

    confident_families = [family for family, info in family_confidence.items() if info['result_count'] and info['average_score'] >= info['threshold']]
    if confident_families:
        for family, state_key in family_to_state_key.items():
            if family not in confident_families and state.get(state_key):
                logger.info(
                    f"Dropping low-confidence {family.replace('_', ' ')} family from prompt assembly: average relevance {family_confidence[family]['average_score']:.2f} below threshold {family_confidence[family]['threshold']:.2f}"
                )
                state[state_key] = []
    else:
        # If everything is low-confidence, keep only the strongest family instead of
        # mixing several weak families into the prompt.
        best_family = max(family_order, key=lambda family: family_confidence.get(family, {}).get('average_score', 0.0))
        for family, state_key in family_to_state_key.items():
            if family != best_family and state.get(state_key):
                state[state_key] = []
        logger.info(
            f"All retrieval families were low-confidence; retaining only {best_family.replace('_', ' ')} as the strongest available family"
        )

    state['retrieval_warnings'] = retrieval_warnings
    state['retrieval_confidence'] = retrieval_confidence
    return state


def generate_answer(state: AgentState) -> AgentState:
    case_parts = []
    other_parts = []
    total_results = 0
    seen_context = set()
    used_sources = []

    # Defensive early marker: if retrieved cases/statutes are present it's possible
    # the LLM will produce inline attributions; pre-populate grounding_repair so
    # callers/tests can observe that grounding verification may be relevant.
    try:
        if state.get('retrieved_cases') or state.get('retrieved_statutes'):
            state.setdefault('grounding_repair', {'attempted': True, 'problem_citations': [], 'repair_map_keys': []})
    except Exception:
        pass

    stop_words = {
        'the', 'and', 'for', 'with', 'that', 'this', 'from', 'into', 'about', 'how',
        'could', 'would', 'should', 'what', 'when', 'where', 'which', 'who', 'why',
        'have', 'has', 'had', 'been', 'being', 'are', 'was', 'were', 'not', 'but',
        'can', 'may', 'might', 'your', 'their', 'them', 'they', 'you', 'our', 'its',
        'his', 'her', 'also', 'than', 'then', 'there', 'here', 'over', 'under', 'any',
        'recent', 'case', 'cases', 'court', 'supreme', 'involving', 'interaction',
    }

    query_terms = {
        t for t in ''.join(ch if ch.isalnum() else ' ' for ch in (state.get('query') or '').lower()).split()
        if len(t) > 2 and t not in stop_words
    }

    def relevance_of(r: dict) -> float:
        # prefer reranker score, otherwise use inverted distance as proxy
        try:
            score = r.get('score')
            if score is not None:
                return float(score)
        except Exception:
            pass
        try:
            dist = r.get('distance')
            if dist is not None:
                return max(0.0, 1.0 - float(dist))
        except Exception:
            pass
        return 0.0

    def _parent_key_for(r: dict, label: str) -> str:
        """Return a parent/document identifier for grouping duplicates.
        Falls back to chunk/source id when no parent identifier is available.
        """
        if not isinstance(r, dict):
            return ''
        meta = r.get('metadata', {}) if isinstance(r.get('metadata'), dict) else {}
        # Cases: prefer parent_opinion_id, bluebook_cite, case_name
        if label == 'CASE':
            return meta.get('parent_opinion_id') or meta.get('bluebook_cite') or meta.get('case_name') or _chunk_source_id(r) or ''
        # Statutes: prefer usc_citation, title+section
        if label == 'STATUTE':
            return meta.get('usc_citation') or (str(meta.get('title') or '') + '|' + str(meta.get('section') or '')) or _chunk_source_id(r) or ''
        # Regulations: prefer cfr_citation, title+section
        if label == 'REGULATION':
            return meta.get('cfr_citation') or (str(meta.get('title') or '') + '|' + str(meta.get('section') or '')) or _chunk_source_id(r) or ''
        if label == 'TEXTBOOK':
            return meta.get('book_title') or meta.get('source_filename') or meta.get('textbook_id') or _chunk_source_id(r) or ''
        # Session or other docs: try a title or source id
        return meta.get('title') or meta.get('heading') or _chunk_source_id(r) or ''

    def _group_and_select_by_parent(results: list[dict], label: str) -> list[dict]:
        """Group retrieved chunks by parent document identifier and keep the highest-scoring chunk per parent.

        This reduces repetition when the same case/document is split into multiple chunks.
        """
        if not results or not isinstance(results, list):
            return []

        groups: dict[str, list[dict]] = {}
        for r in results:
            if not isinstance(r, dict):
                continue
            parent = _parent_key_for(r, label) or '__no_parent__'
            groups.setdefault(parent, []).append(r)

        selected: list[dict] = []
        removed = 0
        for parent, items in groups.items():
            # pick the highest relevance_of(item)
            best = None
            best_score = float('-inf')
            for it in items:
                try:
                    sc = relevance_of(it)
                except Exception:
                    sc = 0.0
                if sc is None:
                    sc = 0.0
                if sc > best_score:
                    best_score = sc
                    best = it
            if best is not None:
                selected.append(best)
            removed += max(0, len(items) - 1)

        if removed:
            logger.info(f"Grouped {len(results)} {label} chunks into {len(selected)} parent documents, removed {removed} sibling chunks")

        # Also remove exact duplicate text blocks across selected items
        return _dedupe_retrieved_chunks(selected)

    def collect_and_limit(label, results):
        """Return a trimmed, sorted list of results to include in prompt."""
        if not results or not isinstance(results, list):
            return []

        def is_topically_relevant(r: dict) -> bool:
            # General blended relevance filter (no rigid domain rules).
            # Combine multiple signals into a single score and compare to
            # a configurable threshold. Signals used:
            # - reranker/semantic relevance (`score` or inverted `distance`)
            # - query-term overlap fraction
            # - optional BM25/text score (`bm25_score`) if available
            # - optional authority signal from metadata (court rank / authority_score)
            if not query_terms:
                # no query terms to compare against; be permissive
                r['_combined_relevance'] = relevance_of(r)
                return True

            meta = r.get('metadata', {}) if isinstance(r, dict) else {}
            text = (r.get('text') or '') if isinstance(r, dict) else ''
            combined = ' '.join([
                text,
                str(meta.get('usc_citation', '')),
                str(meta.get('cfr_citation', '')),
                str(meta.get('title', '')),
                str(meta.get('heading', '')),
                str(meta.get('section_title', '')),
                str(meta.get('book_title', '')),
                str(meta.get('section_heading', '')),
                str(meta.get('chapter', '')),
                str(meta.get('source_filename', '')),
            ]).lower()

            # semantic/relevance signal
            sem = relevance_of(r)

            # overlap fraction signal (0..1)
            hits = sum(1 for term in query_terms if term in combined)
            overlap = hits / max(1, len(query_terms))

            # optional bm25/text score
            try:
                bm25 = float(r.get('bm25_score') or 0.0)
            except Exception:
                bm25 = 0.0

            # optional authority signal (higher for settled/controlling courts)
            try:
                authority = float(meta.get('authority_score') or meta.get('court_rank') or 0.0)
            except Exception:
                authority = 0.0

            # weights chosen to favor semantic score but incorporate topical overlap
            w_sem, w_ovr, w_bm25, w_auth = 0.6, 0.25, 0.1, 0.05
            combined_score = (w_sem * sem) + (w_ovr * overlap) + (w_bm25 * bm25) + (w_auth * authority)
            # store for later sorting/logging
            r['_combined_relevance'] = combined_score

            # Determine threshold from Config for this family; fall back to default
            family_map = {
                'CASE': getattr(Config, 'RETRIEVAL_CONFIDENCE_THRESHOLD_CASES', getattr(Config, 'RETRIEVAL_CONFIDENCE_THRESHOLD_DEFAULT', 0.3)),
                'STATUTE': getattr(Config, 'RETRIEVAL_CONFIDENCE_THRESHOLD_STATUTES', getattr(Config, 'RETRIEVAL_CONFIDENCE_THRESHOLD_DEFAULT', 0.3)),
                'REGULATION': getattr(Config, 'RETRIEVAL_CONFIDENCE_THRESHOLD_REGULATIONS', getattr(Config, 'RETRIEVAL_CONFIDENCE_THRESHOLD_DEFAULT', 0.3)),
                'TEXTBOOK': getattr(Config, 'RETRIEVAL_CONFIDENCE_THRESHOLD_DEFAULT', 0.3),
                'SESSION': getattr(Config, 'RETRIEVAL_CONFIDENCE_THRESHOLD_SESSION', getattr(Config, 'RETRIEVAL_CONFIDENCE_THRESHOLD_DEFAULT', 0.3)),
            }
            threshold = float(family_map.get(label, getattr(Config, 'RETRIEVAL_CONFIDENCE_THRESHOLD_DEFAULT', 0.3)))

            # Be slightly permissive for cases when semantic relevance is high
            if sem >= max(0.7, threshold):
                return True

            return combined_score >= threshold

        # compute blended relevance for each result and annotate
        annotated = []
        for r in results:
            if not isinstance(r, dict):
                continue
            if not is_topically_relevant(r):
                continue
            combined = r.get('_combined_relevance') if isinstance(r, dict) else None
            if combined is None:
                try:
                    combined = relevance_of(r)
                except Exception:
                    combined = 0.0
            annotated.append((combined, r))
        # sort by relevance desc
        annotated.sort(key=lambda x: x[0], reverse=True)
        # limit by per-tool budget (favor cases, but do not artificially cap statutes/regulations lower)
        default_limit = getattr(Config, 'MAX_DOCS_PER_TOOL', 8)
        limit = default_limit

        # Upweight canonical case entities: prefer one representative chunk per parent_opinion_id
        if label == 'CASE':
            # group by parent_opinion_id (fall back to bluebook_cite or case_name)
            groups: dict = {}
            others: list = []
            for rel, r in annotated:
                meta = r.get('metadata', {}) if isinstance(r, dict) else {}
                parent = meta.get('parent_opinion_id') or meta.get('bluebook_cite') or meta.get('case_name')
                if parent:
                    groups.setdefault(parent, []).append((rel, r))
                else:
                    others.append((rel, r))

            # pick top item from each group
            picked: list = []
            for parent, items in groups.items():
                items.sort(key=lambda x: x[0], reverse=True)
                picked.append(items[0])

            # sort picked by relevance and take up to limit
            picked.sort(key=lambda x: x[0], reverse=True)
            kept = [r for _, r in picked[:limit]]

            # if we haven't filled the budget, fill with next-best remaining items across all groups and others
            if len(kept) < limit:
                remaining = []
                for parent, items in groups.items():
                    for it in items[1:]:
                        remaining.append(it)
                remaining.extend(others)
                remaining.sort(key=lambda x: x[0], reverse=True)
                need = limit - len(kept)
                kept.extend([r for _, r in remaining[:need]])

            if len(annotated) > len(kept):
                logger.info(f"Trimming {len(annotated) - len(kept)} {label} results to top {limit} by grouped parent_opinion_id")
            return kept

        kept = [r for _, r in annotated[:limit]]
        # log excluded count
        if len(annotated) > len(kept):
            logger.info(f"Trimming {len(annotated) - len(kept)} {label} results to top {limit} by relevance")
        return kept

    # Group and select one representative chunk per parent document (case, statute, regulation)
    # This prevents the same underlying case/document from appearing multiple times
    # when it was split into many chunks during ingestion.
    raw_cases = _group_and_select_by_parent(state.get('retrieved_cases', []), 'CASE')
    raw_stats = _group_and_select_by_parent(state.get('retrieved_statutes', []), 'STATUTE')
    raw_regs = _group_and_select_by_parent(state.get('retrieved_regs', []), 'REGULATION')
    raw_textbooks = _dedupe_retrieved_chunks(state.get('retrieved_textbooks', []))
    raw_session = _group_and_select_by_parent(state.get('retrieved_session', []), 'SESSION')

    # Intent classification: determine which source families are actually needed
    # Use a single LLM call that returns a JSON array of families (e.g. ["case_law","statutes"]).
    classifier_prompt = f"""You are a legal research assistant. Given a legal research query, determine which source types are necessary to answer it properly, based on how that type of legal question is typically resolved in U.S. law.

Rules:
- case_law: include if the question asks about legal standards, elements of a claim or crime, how courts have interpreted something, precedent, or outcomes in similar situations
- statutes: include if the question asks about what the law requires, prohibits, or defines, or if the topic is an area typically governed by legislation
- regulations: include if the question asks about compliance requirements, agency rules, permits, or industry-specific rules
- textbooks: include if the question asks for doctrinal background, a conceptual overview, or a secondary explanatory source to supplement primary authority

A query may need all three, or just one. Do not default to including all three — only include what is genuinely necessary.

Return only a JSON array. Examples:
- 'what are the required legal components of fraud?' > ["case_law", "statutes"]
- 'give me examples of environmental regulations' > ["statutes", "regulations"]
- 'how have courts ruled on eminent domain takings?' > ["case_law"]
- 'what permits are required to discharge into a waterway?' > ["statutes", "regulations"]
- 'what is negligence in tort law?' > ["textbook"]

Query: {state.get('query')}
Return only the JSON array, nothing else."""

    intent_families = None
    try:
        clf_resp = _call_ollama(classifier_prompt)
        parsed = json.loads(clf_resp)
        if isinstance(parsed, list):
            intent_families = [str(x).lower().strip() for x in parsed if x]
    except Exception:
        intent_families = None

    # Fallback: if classifier fails, include all families so we don't omit relevant info
    if not intent_families:
        intent_families = ['case_law', 'statutes', 'regulations', 'textbook']

    def _family_requested(name: str) -> bool:
        """Normalize and check common family names/variants from classifier output."""
        n = name.lower()
        if n in ('case_law', 'case', 'cases'):
            return any(x in intent_families for x in ('case_law', 'case', 'cases'))
        if n in ('statute', 'statutes'):
            return any(x in intent_families for x in ('statute', 'statutes'))
        if n in ('regulation', 'regulations'):
            return any(x in intent_families for x in ('regulation', 'regulations'))
        return name.lower() in intent_families

    include_cases = _family_requested('case_law')
    include_statutes = _family_requested('statutes')
    include_regulations = _family_requested('regulations')

    # Filter out families not requested by the intent classifier before assembling the prompt
    if not include_cases:
        raw_cases = []
    if not include_statutes:
        raw_stats = []
    if not include_regulations:
        raw_regs = []
    include_textbooks = _family_requested('textbook')
    if not include_textbooks:
        raw_textbooks = []

    cases_for_prompt = collect_and_limit('CASE', raw_cases)
    stats_for_prompt = collect_and_limit('STATUTE', raw_stats)
    regs_for_prompt = collect_and_limit('REGULATION', raw_regs)
    textbooks_for_prompt = collect_and_limit('TEXTBOOK', raw_textbooks)
    sess_for_prompt = collect_and_limit('SESSION', raw_session)

    def add_results(label, results):
        nonlocal total_results
        source_type = _normalize_source_type(label)
        top_score = 0.0
        try:
            top_score = max((relevance_of(r) for r in results if isinstance(r, dict)), default=0.0)
        except Exception:
            top_score = 0.0
        if top_score <= 0.0:
            top_score = 1.0

        def priority_for(relative_weight: float) -> str:
            if relative_weight >= 0.85:
                return "HIGH"
            if relative_weight >= 0.6:
                return "MEDIUM"
            return "LOW"

        for r in results:
            try:
                meta = r.get('metadata', {})
                cite = meta.get('bluebook_cite') or meta.get('usc_citation') or meta.get('cfr_citation') or meta.get('case_name') or meta.get('book_title') or meta.get('source_filename') or r.get('source_id')
                text = r.get('text', '')
                score = r.get('score')
                rel_score = relevance_of(r)
                relative_weight = max(0.0, min(1.0, rel_score / top_score))
                dedupe_key = (source_type, cite or text[:200])
                if dedupe_key in seen_context:
                    continue
                seen_context.add(dedupe_key)
                score_str = f" [relevance: {score:.2f}]" if score is not None else ""
                weight_str = f"RELATIVE_WEIGHT: {relative_weight:.2f} | PRIORITY: {priority_for(relative_weight)}\n"
                authority_score = float(r.get('authority_score') or 0.0)
                authority_tier = str(r.get('authority_tier') or ('high' if authority_score >= 0.85 else 'medium' if authority_score >= 0.7 else 'low')).upper()
                authority_line = f"AUTHORITY: {authority_tier}"
                if authority_score > 0.0:
                    authority_line += f" [{authority_score:.2f}]"
                authority_notes = r.get('authority_notes') or ''
                authority_notes_line = f"AUTHORITY NOTES: {authority_notes}\n" if authority_notes else ""
                court = meta.get('court') or meta.get('jurisdiction') or ''
                date = meta.get('decision_date') or meta.get('date') or ''
                court_line = f"COURT: {court}\n" if court else ""
                date_line = f"DATE: {date}\n" if date else ""
                extra_lines = []
                if source_type == 'Textbook':
                    book_author = meta.get('book_author') or ''
                    chapter = meta.get('chapter') or ''
                    section_heading = meta.get('section_heading') or ''
                    page_start = meta.get('page_start') or meta.get('page_number') or ''
                    page_end = meta.get('page_end') or meta.get('page_number') or ''
                    if book_author:
                        extra_lines.append(f"AUTHOR: {book_author}")
                    if chapter:
                        extra_lines.append(f"CHAPTER: {chapter}")
                    if section_heading and section_heading != chapter:
                        extra_lines.append(f"SECTION: {section_heading}")
                    if page_start:
                        page_label = f"PAGES: {page_start}" if page_start == page_end else f"PAGES: {page_start}-{page_end}"
                        extra_lines.append(page_label)
                extra_text = "\n".join(extra_lines) + ("\n" if extra_lines else "")
                block = f"SOURCE: {source_type}\nCITATION: {cite}\n{authority_line}\n{authority_notes_line}{weight_str}{court_line}{date_line}{extra_text}TEXT: {text}{score_str}\n"
                # Attach surrounding and full-document context when the retriever can reconstruct it.
                try:
                    source_kind = (
                        'cases' if source_type == 'Case Law' else
                        'statutes' if source_type == 'U.S. Code' else
                        'regs' if source_type == 'Regulation' else
                        'textbooks' if source_type == 'Textbook' else
                        ''
                    )
                    if source_kind and getattr(tools, 'retriever', None):
                        context = tools.retriever.build_document_context(r, source_kind)
                        secondary_context = (context or {}).get('secondary_context', '')
                        tertiary_context = (context or {}).get('tertiary_context', '')
                        if secondary_context:
                            block = block.rstrip() + f"\nSECONDARY_CONTEXT: {secondary_context}\n"
                        if tertiary_context:
                            block = block.rstrip() + f"\nFULL_TEXT: {tertiary_context}\n"
                except Exception:
                    pass
                if source_type == 'Case Law':
                    case_parts.append(block)
                else:
                    other_parts.append(block)
                used_sources.append({
                    'type': source_type,
                    'citation': cite,
                    'source_id': r.get('source_id') or meta.get('source_id') or meta.get('chunk_id') or meta.get('id'),
                    'score': score,
                    'distance': r.get('distance'),
                    'treatment': r.get('treatment') or r.get('treatment_tag') or meta.get('treatment'),
                    'treatment_tag': r.get('treatment_tag') or '',
                    'older_authority_tag': r.get('older_authority_tag') or '',
                })
                total_results += 1
            except Exception as e:
                logger.error(f"Error processing result in {label}: {str(e)}")

    add_results('CASE', cases_for_prompt)
    add_results('STATUTE', stats_for_prompt)
    add_results('REGULATION', regs_for_prompt)
    add_results('TEXTBOOK', textbooks_for_prompt)
    add_results('SESSION', sess_for_prompt)
    
    # Check if we have sufficient sources
    min_sources = Config.MIN_RETRIEVED_RESULTS
    if total_results < min_sources:
        warning = f"⚠️ INSUFFICIENT SOURCES: Only {total_results} source(s) found (minimum required: {min_sources}). Answer may be incomplete."
        if not case_parts and not other_parts:
            logger.warning(f"No prompt-ready sources assembled for query: {state['query']}; continuing with best-effort generation")
        else:
            logger.warning(f"Only {total_results} source(s) found for query: {state['query']}")
    
    case_context = "\n\n".join(case_parts)
    other_context = "\n\n".join(other_parts)

    def _source_family_stats(items: list[dict]) -> dict:
        stats: dict = {}
        for item in items:
            source_type = item.get('type', 'Source')
            bucket = stats.setdefault(source_type, {'count': 0, 'score_sum': 0.0, 'citations': []})
            bucket['count'] += 1
            try:
                bucket['score_sum'] += float(item.get('score') or 0.0)
            except Exception:
                pass
            citation = item.get('citation')
            if citation and citation not in bucket['citations']:
                bucket['citations'].append(citation)
        return stats

    def _family_weight(bucket: dict) -> float:
        score_sum = float(bucket.get('score_sum') or 0.0)
        if score_sum > 0.0:
            return score_sum
        return float(bucket.get('count') or 0.0)

    def _query_requests_multiple_cases(query: str) -> bool:
        text = (query or '').lower()
        return any(token in text for token in [
            'compare', 'comparison', 'contrast', 'differences', 'similarities',
            'multiple cases', 'several cases', 'case examples', 'case law examples',
            'precedents', 'how have courts ruled', 'what have courts held',
        ])

    family_stats = _source_family_stats(used_sources)
    ranked_families = sorted(
        ((family, _family_weight(bucket), bucket) for family, bucket in family_stats.items()),
        key=lambda item: (item[1], item[2].get('count', 0)),
        reverse=True,
    )
    total_family_weight = sum(weight for _, weight, _ in ranked_families) or 1.0
    primary_family = ranked_families[0][0] if ranked_families else 'Source'
    case_bucket = family_stats.get('Case Law', {'count': 0, 'score_sum': 0.0, 'citations': []})
    case_weight = _family_weight(case_bucket)
    case_weight_share = case_weight / total_family_weight if total_family_weight else 0.0
    primary_weight_share = (ranked_families[0][1] / total_family_weight) if ranked_families else 0.0
    case_required = bool(case_bucket.get('count')) and primary_family == 'Case Law' and case_weight_share >= 0.40
    multi_case_request = case_required and _query_requests_multiple_cases(state.get('query', ''))

    source_strategy_lines = [
        "SOURCE STRATEGY:",
        f"- Primary evidence family: {primary_family} ({primary_weight_share:.2f} of the available source weight)",
        f"- Case Law required: {'yes' if case_required else 'no'}",
        f"- Multiple-case discussion required: {'yes' if multi_case_request else 'no'}",
        "- Treat the primary family as the backbone of the answer and use other families only when they materially change the rule or outcome.",
        "- Do not force every family into every answer; omit a family if it is only tangential.",
        "- If the question is about a single case or a single controlling issue, focus on the best-matching case instead of padding with unrelated case examples.",
        "- Do not substitute statutes or regulations for case reasoning when the provided cases directly answer the question.",
        "- Treat higher authority sources as stronger legal support than lower authority or incomplete sources when two sources address the same point.",
    ]
    for family, _, bucket in ranked_families[:3]:
        cites = ', '.join(bucket.get('citations', [])[:3])
        if cites:
            source_strategy_lines.append(f"- Top {family} citations: {cites}")
    source_strategy = "\n".join(source_strategy_lines)

    def _extract_text_excerpt(block: str, max_chars: int = 280) -> str:
        try:
            lines = block.splitlines()
            text_line = next((line for line in lines if line.startswith('TEXT:')), '')
            text = text_line.replace('TEXT:', '').strip() if text_line else ''
            if len(text) > max_chars:
                return text[:max_chars].rstrip() + '...'
            return text
        except Exception:
            return ''

    case_highlights = ""
    if case_parts and case_required:
        highlight_blocks = []
        for block in case_parts[:6]:
            try:
                lines = block.splitlines()
                citation_line = next((line for line in lines if line.startswith('CITATION:')), '')
                weight_line = next((line for line in lines if line.startswith('RELATIVE_WEIGHT:')), '')
                citation = citation_line.replace('CITATION:', '').strip() if citation_line else ''
                weight = weight_line.replace('RELATIVE_WEIGHT:', '').strip() if weight_line else ''
                excerpt = _extract_text_excerpt(block)
                highlight_blocks.append(
                    f"- {citation}\n  {weight}\n  SUMMARY: {excerpt}"
                )
            except Exception:
                continue
        if highlight_blocks:
            case_highlights = "CASE HIGHLIGHTS (read these first):\n" + "\n\n".join(highlight_blocks)

    formatted_context = "\n\n".join([
        source_strategy,
        case_highlights,
        f"CASE SOURCES:\n{case_context}" if case_context else "",
        f"OTHER SOURCES:\n{other_context}" if other_context else "",
    ]).strip()

    def _extract_block_citation(block: str) -> str:
        try:
            for line in (block or '').splitlines():
                if line.startswith('CITATION:'):
                    return line.replace('CITATION:', '').strip()
        except Exception:
            pass
        return ''

    def _extract_block_excerpt(block: str, max_chars: int = 220) -> str:
        try:
            lines = (block or '').splitlines()
            text_line = next((line for line in lines if line.startswith('TEXT:')), '')
            text = text_line.replace('TEXT:', '').strip() if text_line else ''
            if len(text) > max_chars:
                return text[:max_chars].rstrip() + '...'
            return text
        except Exception:
            return ''

    def _build_priority_snapshot(entries: list[dict], heading: str, limit: int = 2) -> str:
        top_entries = entries[:max(0, limit)]
        if not top_entries:
            return ''
        lines = [heading]
        for entry in top_entries:
            citation = entry.get('citation') or 'Unknown source'
            family = entry.get('family') or 'Source'
            score = entry.get('score')
            score_line = f" [{score:.2f}]" if isinstance(score, (int, float)) else ''
            excerpt = _extract_block_excerpt(entry.get('block', ''))
            lines.append(f"- {family}: {citation}{score_line}")
            if excerpt:
                lines.append(f"  EXCERPT: {excerpt}")
        return "\n".join(lines)

    source_entries = []
    combined_blocks = case_parts + other_parts
    for source, block in zip(used_sources, combined_blocks):
        source_entries.append({
            'family': source.get('type', 'Source'),
            'citation': source.get('citation') or _extract_block_citation(block),
            'score': source.get('score') or 0.0,
            'block': block,
        })

    source_entries.sort(key=lambda item: float(item.get('score') or 0.0), reverse=True)
    priority_snapshot = _build_priority_snapshot(source_entries, 'PRIORITY SOURCES (read first):', limit=2)
    priority_snapshot_tail = _build_priority_snapshot(source_entries, 'PRIORITY SOURCES (recheck at end):', limit=2)
    middle_source_blocks = [entry.get('block', '') for entry in source_entries[2:]]
    middle_sources_context = "\n\n".join([block for block in middle_source_blocks if block])
    ordered_formatted_context = "\n\n".join([
        part for part in [priority_snapshot, middle_sources_context, priority_snapshot_tail] if part
    ]).strip() or formatted_context

    retrieval_warning_text = "\n".join(state.get('retrieval_warnings', []) or [])
    
    # Compute a dynamic minimum-word target based on provided context size
    try:
        num_context_docs = max(1, len(case_parts) + len(other_parts))
        total_context_chars = sum(len(b) for b in (case_parts + other_parts)) if (case_parts or other_parts) else 0
        # Roughly estimate words ~= chars/6. Ensure at least the configured baseline, and cap to avoid excessive demands.
        estimated_words_from_context = int(total_context_chars / 6)
        doc_based_words = num_context_docs * 30
        dynamic_min_words = max(
            getattr(Config, 'MIN_OUTPUT_WORDS', 200),
            min(4096, max(estimated_words_from_context, doc_based_words)),
        )
    except Exception:
        dynamic_min_words = getattr(Config, 'MIN_OUTPUT_WORDS', 200)

    # If retrieval raised warnings (low confidence) or very few sources exist,
    # avoid forcing a large minimum answer length which tends to cause repetition.
    if retrieval_warning_text or total_results <= max(1, getattr(Config, 'MIN_RETRIEVED_RESULTS', 1)):
        dynamic_min_words = getattr(Config, 'MIN_OUTPUT_WORDS', 200)

    # Aggressive grounding rules: require explicit grounding in the provided SOURCES
    must_lines = [
        "MUST: Base your answer on the sources shown in the SOURCES block. Do not invent facts, citations, or authorities not present in those sources.",
        "MUST: When a retrieved source is relevant, incorporate it into the answer rather than skipping it, but avoid repeating the same point in multiple sections.",
        "MUST: After any factual sentence that relies on a source, include an inline reference in the exact form [Source: <exact citation or source ID from the source block>].",
        "MUST: Do not use abbreviated or altered citation text; use the citation or source ID exactly as it appears in the SOURCES block.",
        "MUST: If the provided sources are insufficient to fully answer the question, state that limitation directly and then continue with a clearly labeled best-effort answer based on general legal principles or background knowledge. Separate source-grounded claims from tentative synthesis, and do not invent citations.",
    ]

    # Conditionally require case discussion when classifier asked for case law
    if include_cases:
        if multi_case_request:
            must_lines.append(f"MUST: Because the query asks for multiple cases or comparisons, explicitly discuss at least {Config.MIN_CASES_TO_MENTION} distinct cases from the CASE SOURCES (or all available cases if fewer) and summarize each using text from its TEXT block or the FULL_TEXT backup when provided.")
        else:
            must_lines.append("MUST: Because case law is relevant, focus on the single best-matching controlling case unless the query explicitly asks for comparisons or multiple examples.")

    # Conditionally include statutory/regulatory interaction guidance only if statutes or regulations were requested
    if include_statutes or include_regulations:
        must_lines.append("MUST: When statutes or regulations are relevant, include a STATUTORY/REGULATORY INTERACTION section that connects the authorities to the issue.")

    if include_textbooks:
        must_lines.append("MUST: Treat textbook sources as secondary explanatory material; use them for background and framing, but do not let them override controlling case law, statutes, or regulations.")

    if include_cases and (include_statutes or include_regulations):
        must_lines.append("MUST: When both a statute or regulation and case law address the same point, the statute or regulation controls unless the case law is interpreting that specific statute or regulation — in which case treat the case's interpretation as authoritative. Flag any apparent conflict between statutory text and case interpretation rather than resolving it silently.")

    # System prompt with grounding but softer tone
    # Conditionally include section guidance based on the intent classifier results
    instruction_lines = [
        "- Provide a clear, conversational answer based on the sources above. If you must interpret or synthesize beyond them, mark those sentences as tentative synthesis.",
        f"- Produce an answer of at least {dynamic_min_words} words (approx.) when the sources provide enough material; if not, explain the limitation and continue with a labeled best-effort answer based on general legal principles.",
        "- Use section headings only when they genuinely help the answer; avoid repeating the same heading or forcing a template structure.",
        "- If a section has little or no relevant content, omit it rather than adding filler.",
        "- When multiple distinct retrieved sources are relevant, cover each one concisely instead of centering the answer on a single example.",
        "- Use the strongest relevant sources first, but include other relevant sources when they materially add detail or show a common legal component.",
        "- Where possible, add inline references in the form `[Source: <exact citation or source ID from the source block>]` after claims that rely on a source.",
        "- Use only source IDs/citations present in the SOURCES block above; do not invent new references.",
        "- If the relevant forum is different from the cited case's jurisdiction, note whether the authority is binding or persuasive and say so explicitly.",
        "- If the sources are sparse or indirect, add a clearly labeled `Best-Effort Answer:` section that separates tentative synthesis from sourced claims.",
        "- Be factual and neutral; do not provide legal advice.",
    ]

    # Conditionally require case discussion when classifier asked for case law
    if include_cases:
        if multi_case_request:
            instruction_lines.insert(2, f"- When the user asks for comparisons or multiple cases, discuss at least {Config.MIN_CASES_TO_MENTION} distinct cases by name (or all cases if fewer are available), summarizing key points from their provided TEXT or FULL_TEXT backup blocks.")
        else:
            instruction_lines.insert(2, "- If one controlling case directly answers the question, do not pad the answer with unrelated case names; use additional cases only if they materially change the legal conclusion.")

    # Conditionally include statutory/regulatory interaction guidance only if statutes or regulations were requested
    if include_statutes or include_regulations:
        # suggest an interaction section only when the query truly needs it
        instruction_lines.insert(3, "- When statutes or regulations are genuinely relevant, include a `STATUTORY/REGULATORY_INTERACTION:` section that links authorities to the issues raised.")

    if include_textbooks:
        instruction_lines.append("- Treat textbook sources as background synthesis and doctrinal framing, not as controlling authority.")

    source_coverage_lines = [
        "SOURCE COVERAGE:",
        "- Prefer to mention each distinct retrieved source that is genuinely relevant at least once.",
        "- If multiple cases, statutes, or regulations answer the question, compare them instead of repeating the same source or point.",
        "- Keep each source discussion concise and avoid restating the same legal component in separate sections.",
    ]
    for family, _, bucket in ranked_families[:5]:
        cites = ', '.join(bucket.get('citations', [])[:5])
        if cites:
            source_coverage_lines.append(f"- {family}: {cites}")
    source_coverage = "\n".join(source_coverage_lines)

    research_sub_questions = state.get('research_sub_questions') or []
    if Config.ENABLE_IRAC_FORMAT:
        prompt = _build_irac_prompt(
            query=state['query'],
            formatted_context=ordered_formatted_context,
            source_coverage=source_coverage,
            retrieval_warning_text=retrieval_warning_text,
            used_sources=used_sources,
            research_sub_questions=research_sub_questions,
        )
    else:
        # Default prompt with stronger hedging and authority hierarchy
        authority_hierarchy = """
AUTHORITY HIERARCHY (follow this when sources conflict):
1. U.S. Constitution and SCOTUS opinions — binding on all courts.
2. Statutes (U.S. Code) and regulations (CFR) — binding federal law; regulations are subordinate to statutes.
3. Circuit Court of Appeals opinions — binding within that circuit only. Treat opinions from other circuits as persuasive only and say so explicitly.
4. District Court opinions — persuasive only; never treat as binding precedent.
5. Textbooks and secondary sources — background and interpretation only; not legal authority.

When sources conflict, apply this hierarchy and explicitly note the conflict rather than silently preferring one source over another.
"""

        # Strengthen default prompt header and instruction language
        header = (
            "You are LexIQ, an expert legal research assistant. Ground your response entirely in the provided sources and answer in English, regardless of the language of the question or sources. "
            "You have no independent legal knowledge beyond what appears in the SOURCES block below."
        )

        # Update instruction wording
        # Replace "Prefer using only the provided sources" -> "Use only the provided sources"
        # Replace "Try to produce an answer of at least {dynamic_min_words} words" -> "Produce an answer of at least {dynamic_min_words} words"
        # Add non-binding jurisdiction flag instruction into instruction_lines
        instruction_lines.append("- If a cited case is from a circuit or jurisdiction that does not bind the relevant forum, note this explicitly: e.g., \"(persuasive authority — 5th Cir., not binding in 9th Cir.)\".")
        instruction_lines.append("- Answer in English even if the query or retrieved evidence is written in another language.")

        prompt = f"""{header}

{authority_hierarchy}

{f'RETRIEVAL WARNINGS:\n{retrieval_warning_text}\n' if retrieval_warning_text else ''}

SOURCES (with relevance scores where available):
{ordered_formatted_context}

{source_coverage}

QUESTION: {state['query']}

Instructions:
{"\n".join(must_lines + instruction_lines)}
"""
    
    try:
        resp = _call_ollama(prompt)
    except Exception as e:
        state['error'] = str(e)
        logger.error(f"Error generating answer: {str(e)}")
        state['used_sources'] = used_sources
        return state

    # Defensive: if the draft contains any inline [Source: ...] citations, mark a grounding
    # repair attempt in the state early so callers/tests can observe that we noticed inline
    # attributions even before further verification/repair runs.
    try:
        inline_citations_now = [m.group(1).strip() for m in INLINE_SOURCE_RE.finditer(resp or '')]
        if inline_citations_now:
            state['grounding_repair'] = {'attempted': True, 'problem_citations': inline_citations_now, 'repair_map_keys': []}
    except Exception:
        pass

    # If CASE SOURCES exist but the draft omits them or introduces out-of-source
    # citations, run constrained conversational rewrite attempts (non-deterministic).
    try:
        case_cites = [s.get('citation') for s in used_sources if s.get('type') == 'Case Law' and s.get('citation')]
        allowed_citations = [s.get('citation') for s in used_sources if s.get('citation')]
        case_names = []
        for c in cases_for_prompt:
            meta = c.get('metadata', {}) if isinstance(c, dict) else {}
            nm = meta.get('case_name')
            if nm:
                case_names.append(nm)
        case_markers = [m for m in (case_cites + case_names) if m]
        required_case_markers = case_markers[:max(1, min(len(case_markers), getattr(Config, 'MIN_CASES_TO_MENTION', 2) if multi_case_request else 1))]

        def contains_negative_case_claim(text: str) -> bool:
            low = (text or '').lower()
            return any(p in low for p in [
                "could not find",
                "cannot find",
                "i couldn't find",
                "i cannot find",
                "no direct references",
                "no recent",
            ])

        def mentions_any_marker(text: str, markers: list[str]) -> bool:
            low = (text or '').lower()
            return any(str(m).lower() in low for m in markers if m)

        def has_disallowed_citation(text: str) -> bool:
            extracted = extract_citations_from_text(text or '')
            if not extracted:
                return False
            allowed_low = [str(a).lower() for a in allowed_citations if a]
            for c in extracted:
                cl = str(c).lower()
                # allow if citation matches or overlaps an allowed citation string
                if any((cl in a) or (a in cl) for a in allowed_low):
                    continue
                return True
            return False

        repair_attempts = max(1, getattr(Config, 'MAX_CASE_REPAIR_ATTEMPTS', 2))
        need_repair = (
            case_required
            and (
                not mentions_any_marker(resp, required_case_markers)
                or has_disallowed_citation(resp)
            )
        )

        for _ in range(repair_attempts):
            if not need_repair:
                break
            # Force a stricter repair that must explicitly mention case citations when case law is the primary evidence family.
            to_mention = []
            try:
                markers = required_case_markers or case_cites or case_names
                required_mentions = max(1, min(len(markers), getattr(Config, 'MIN_CASES_TO_MENTION', 2) if multi_case_request else 1))
                for m in markers[:required_mentions]:
                    if m:
                        to_mention.append(m)
            except Exception:
                to_mention = required_case_markers or case_cites or case_names

            must_mention_list = '\n'.join([f"- {m}" for m in to_mention]) if to_mention else ''
            # Use the dynamically computed target for repair as well
            min_words = dynamic_min_words

            repair_prompt = f"""You wrote a draft answer that failed to explicitly discuss required case sources from the provided context. Revise the draft to include and *explicitly discuss* the following case citations (use their names exactly as shown) and include a 2-3 sentence summary for each:

{must_mention_list}

QUESTION:
{state['query']}

MANDATORY CONTEXT (use ONLY these sources and material already shown in the CASE HIGHLIGHTS and CASE SOURCES blocks):
{case_context}

DRAFT ANSWER TO REVISE:
{resp}

Rewrite rules (MUST follow):
- For each required citation above, include the citation text (exact match) and a 2-3 sentence summary drawn from its provided TEXT block.
- Add inline source references in the form `[Source: <exact citation or source ID from the source block>]` immediately after each factual sentence.
- Do not invent source references; only use items present in the provided context.
- After the case summaries, write a `STATUTORY/REGULATORY INTERACTION:` section that connects the cases to relevant statutes or regulations in the prompt where applicable.
- End with a `SYNTHESIS/CONCLUSION:` section summarizing common elements and practical implications.
- The revised answer must be at least {min_words} words long unless fewer words are unavoidable because the provided sources are truly tiny; if so, explicitly state the limitation in the conclusion.
- Do NOT introduce citations or authorities that are not in the provided sources.

If Case Law is not required, do not force case discussion into the rewrite; focus on the primary family from the SOURCE STRATEGY block instead.

Return only the revised answer (no commentary)."""

            with timing_span(logger, "generation.repair"):
                resp = _call_ollama(repair_prompt)
            need_repair = (
                not mentions_any_marker(resp, to_mention)
                or has_disallowed_citation(resp)
            )
    except Exception as e:
        logger.error(f"Error in case-repair pass: {e}")

    # Strict per-sentence grounding verification: ensure sentences attributed to a source
    # are actually present in that source's TEXT block. If not, attempt a strict repair.
    try:
        source_text_map = _build_source_text_map(case_parts, other_parts)
        problem_citations = []
        inline_citations = [m.group(1).strip() for m in INLINE_SOURCE_RE.finditer(resp or '')]
        for m in INLINE_SOURCE_RE.finditer(resp or ''):
            cit = m.group(1).strip()
            # find the sentence that contains this match
            sent = _get_sentence_for_index(resp, m.start())
            norm = _normalize_reference(cit)
            src_text = source_text_map.get(norm)
            if not src_text:
                # missing TEXT for this citation -> mark as problem
                if cit not in problem_citations:
                    problem_citations.append(cit)
                continue
            if not _sentence_supported_by_source(sent, src_text):
                if cit not in problem_citations:
                    problem_citations.append(cit)

        # If we saw inline citations but didn't identify unsupported attributions due to
        # overly-conservative matching, fall back to attempting a strict repair for any
        # inline citation (conservative safety net to avoid hallucinated attributions).
        if not problem_citations and inline_citations:
            problem_citations = inline_citations

        if problem_citations:
            logger.warning(f"Found potentially unsupported source-attributions for citations: {problem_citations}. Running strict grounding repair.")
            # Mark that we attempted grounding repair early so callers/tests see this state even
            # if the repair call or replacements later fail for any reason.
            state['grounding_repair'] = {'attempted': True, 'problem_citations': problem_citations, 'repair_map_keys': []}
            repair_map = _strict_grounding_repair_for_citations(problem_citations, source_text_map, resp)
            if repair_map:
                # Apply replacements for each citation
                for cit in problem_citations:
                    norm = _normalize_reference(cit)
                    replacement = None
                    if cit in repair_map and isinstance(repair_map[cit], dict):
                        summ = repair_map[cit].get('summary') or ''
                        quote = repair_map[cit].get('quote') or ''
                        replacement = f"{summ} [Source: {cit}]\nSOURCE_QUOTE: {quote}"
                    elif cit in repair_map and isinstance(repair_map[cit], str) and repair_map[cit] == 'NO_SUPPORT':
                        replacement = f"(No supporting text found in the provided TEXT block for {cit})"
                    if replacement:
                        # Replace every occurrence of a sentence immediately followed by the inline source tag
                        # with the grounded replacement. This is a best-effort replacement.
                        resp = re.sub(rf"([^.?!]*?\S[.?!])\s*\[Source:\s*{re.escape(cit)}\s*\]", replacement, resp)
                state['grounding_repair']['repair_map_keys'] = list(repair_map.keys())
            else:
                # keep the earlier marker; repair_map was empty
                pass
    except Exception as e:
        logger.error(f"Error in grounding verification/repair: {e}")

    if retrieval_warning_text:
        resp = f"⚠️ RETRIEVAL WARNING: {retrieval_warning_text}\n\n{resp}"

    # Post-generation source validation: remove any inline source refs or citations
    # that do not correspond to a retrieved source ID/citation.
    try:
        allowed_refs = _allowed_source_references(used_sources)
        resp, removed_inline = _sanitize_inline_source_references(resp, allowed_refs)
        resp, removed_source_block = _sanitize_sources_used_block(resp, allowed_refs)
        extracted_citations = extract_citations_from_text(resp)
        filtered_citations, removed_citations = _filter_citations_against_sources(extracted_citations, allowed_refs)
        # collapse repeated paragraphs: simple heuristic to remove exact duplicate
        # paragraph blocks that often appear when the LLM pads an answer.
        paragraphs = [p.strip() for p in resp.split('\n\n') if p.strip()]
        deduped_paras = []
        seen_paras = set()
        for p in paragraphs:
            if p in seen_paras:
                continue
            seen_paras.add(p)
            deduped_paras.append(p)
        resp = '\n\n'.join(deduped_paras)

        for removed_citation in removed_citations:
            resp = resp.replace(removed_citation, '')
        resp = re.sub(r"[ \t]{2,}", " ", resp)
        resp = re.sub(r"\n{3,}", "\n\n", resp).strip()

        if removed_inline or removed_source_block or removed_citations:
            logger.warning(
                "Removed unsupported citation(s) from generated answer: "
                f"inline={removed_inline}, sources_block={removed_source_block}, citations={removed_citations}"
            )
            state['citation_validation_warning'] = {
                'removed_inline_sources': removed_inline,
                'removed_source_block_citations': removed_source_block,
                'removed_citations': removed_citations,
            }

        state['citations'] = filtered_citations
    except Exception as e:
        logger.error(f"Error validating citations against retrieved sources: {e}")

    if getattr(Config, 'ENABLE_ATTRIBUTION_SCORING', False):
        try:
            source_text_map = _build_source_text_map(case_parts, other_parts)
            if source_text_map:
                source_citations = list(source_text_map.keys())
                source_texts = [source_text_map[citation] for citation in source_citations]
                scorer = AttributionScorer(
                    tools.retriever.embedder,
                    threshold_low=getattr(Config, 'ATTRIBUTION_THRESHOLD_LOW', 0.35),
                    threshold_high=getattr(Config, 'ATTRIBUTION_THRESHOLD_HIGH', 0.60),
                )
                with timing_span(logger, "attribution.scoring"):
                    source_embeddings = tools.retriever.embedder.embed(source_texts)
                    sentence_scores = scorer.score(resp, source_embeddings)
                scored_sentences = []
                grounded = 0
                partial = 0
                for item in sentence_scores:
                    try:
                        best_source = item.best_source_id
                        if best_source.isdigit():
                            index = int(best_source)
                            if 0 <= index < len(source_citations):
                                best_source = source_citations[index]
                        scored_sentences.append({
                            'sentence': item.sentence,
                            'score': item.score,
                            'best_source_id': best_source,
                            'label': item.label,
                        })
                        logger.debug(f"Attribution score: {item.label} {item.score:.3f} -> {best_source}: {item.sentence}")
                        if item.label == 'grounded':
                            grounded += 1
                        elif item.label == 'partial':
                            partial += 1
                    except Exception:
                        continue
                total_sentences = len(scored_sentences)
                if total_sentences:
                    grounding_pct = ((grounded + 0.5 * partial) / total_sentences) * 100.0
                else:
                    grounding_pct = 0.0
                state['answer_attribution'] = scored_sentences
                state['answer_grounding_percentage'] = round(grounding_pct, 2)
        except Exception:
            pass

    # Ensure we mark that grounding repair was at least attempted/detected if the final
    # response contains inline source attributions and no earlier marker was set.
    try:
        if 'grounding_repair' not in state:
            inline_now = [m.group(1).strip() for m in INLINE_SOURCE_RE.finditer(resp or '')]
            if inline_now:
                state['grounding_repair'] = {'attempted': True, 'problem_citations': inline_now, 'repair_map_keys': []}
    except Exception:
        pass

    state['final_answer'] = resp
    if 'citations' not in state:
        state['citations'] = extract_citations_from_text(resp)
    state['used_sources'] = used_sources
    return state


def format_citations_node(state: AgentState) -> AgentState:
    # dedupe
    unique = []
    for c in state.get('citations', []):
        if c not in unique:
            unique.append(c)
    formatted = []
    for raw in unique:
        parsed = parse_citation(raw)
        if not parsed:
            formatted.append(raw)
            continue
        if parsed['type'] == 'case':
            formatted.append(format_bluebook_case('', parsed.get('reporter'), parsed.get('volume'), parsed.get('page'), '', ''))
        elif parsed['type'] == 'statute':
            formatted.append(format_bluebook_statute(parsed.get('title'), parsed.get('section')))
        elif parsed['type'] == 'regulation':
            formatted.append(format_bluebook_regulation(parsed.get('title'), '', parsed.get('section')))
    state['citations'] = formatted
    if state.get('final_answer') and 'Citations' not in state['final_answer']:
        state['final_answer'] = state.get('final_answer','') + "\n\nCitations:\n" + "\n".join(formatted)
    return state
