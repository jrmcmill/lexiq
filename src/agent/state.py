from typing import TypedDict, List, Dict, Any

class AgentState(TypedDict):
    messages: List[Dict[str, Any]]
    query: str
    research_sub_questions: List[str]
    decomposition_fired: bool
    decomposition_latency_s: float | None
    retrieved_cases: List[Dict[str, Any]]
    retrieved_statutes: List[Dict[str, Any]]
    retrieved_regs: List[Dict[str, Any]]
    retrieved_textbooks: List[Dict[str, Any]]
    retrieved_session: List[Dict[str, Any]]
    final_answer: str
    citations: List[str]
    tool_calls: List[str]
    session_id: str
    court_filter: str | None
    date_after: str | None
    date_before: str | None
    error: str | None
    retrieval_warnings: List[str]
    retrieval_confidence: Dict[str, Any]
    jurisdiction_hint: Dict[str, Any]
    answer_attribution: List[Dict[str, Any]]
    answer_grounding_percentage: float | None
    total_latency_s: float | None
