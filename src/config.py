import os
from dataclasses import dataclass
from dotenv import load_dotenv
import torch
from src.observability.logger import get_logger

load_dotenv()
logger = get_logger(__name__)

@dataclass
class Config:
    COURTLISTENER_API_KEY: str = os.getenv("COURTLISTENER_API_KEY")
    CONGRESS_API_KEY: str = os.getenv("CONGRESS_API_KEY")
    GOVINFO_API_KEY: str = os.getenv("GOVINFO_API_KEY")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen3:14b-q4_K_M")
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    CHROMA_CASES_COLLECTION: str = os.getenv("CHROMA_CASES_COLLECTION", "lexiq_cases")
    CHROMA_STATUTES_COLLECTION: str = os.getenv("CHROMA_STATUTES_COLLECTION", "lexiq_statutes")
    CHROMA_REGULATIONS_COLLECTION: str = os.getenv("CHROMA_REGULATIONS_COLLECTION", "lexiq_regulations")
    CHROMA_TEXTBOOKS_COLLECTION: str = os.getenv("CHROMA_TEXTBOOKS_COLLECTION", "lexiq_textbooks")
    CHROMA_TITLES_COLLECTION: str = os.getenv("CHROMA_TITLES_COLLECTION", "lexiq_titles")
    CITATION_GRAPH_FILENAME: str = os.getenv("CITATION_GRAPH_FILENAME", "citation_graph.json")
    EVAL_DB_PATH: str = os.getenv("EVAL_DB_PATH", "logs/eval_store.db")
    EMBED_MODEL: str = os.getenv("EMBED_MODEL", "BAAI/bge-large-en-v1.5")
    RERANK_MODEL: str = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    MAX_DOCS_PER_TOOL: int = int(os.getenv("MAX_DOCS_PER_TOOL", "8"))
    MAX_NON_CASE_DOCS_PER_TOOL: int = int(os.getenv("MAX_NON_CASE_DOCS_PER_TOOL", "3"))
    MAX_CASE_REPAIR_ATTEMPTS: int = int(os.getenv("MAX_CASE_REPAIR_ATTEMPTS", "2"))
    RERANK_TOP_K: int = int(os.getenv("RERANK_TOP_K", "5"))
    COURTLISTENER_MAX_PAGES: int = int(os.getenv("COURTLISTENER_MAX_PAGES", "10"))
    COURTLISTENER_PAGE_SIZE: int = int(os.getenv("COURTLISTENER_PAGE_SIZE", "50"))
    
    # Hallucination reduction parameters
    # RETRIEVAL_MIN_DISTANCE: cosine distance threshold (0-2 scale, lower=stricter)
    # Typical range: 0.3 (very strict), 0.5 (moderate), 0.8 (permissive)
    RETRIEVAL_MIN_DISTANCE: float = float(os.getenv("RETRIEVAL_MIN_DISTANCE", "0.8"))
    # RERANK_MIN_SCORE: CrossEncoder relevance score (0-1 scale, higher=stricter)
    # Typical range: 0.1 (permissive), 0.3 (moderate), 0.7 (very strict)
    RERANK_MIN_SCORE: float = float(os.getenv("RERANK_MIN_SCORE", "0.1"))
    # LLM inference parameters (deterministic mode to reduce hallucination)
    OLLAMA_TEMPERATURE: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.1"))
    OLLAMA_TOP_P: float = float(os.getenv("OLLAMA_TOP_P", "0.15"))
    OLLAMA_TOP_K: int = int(os.getenv("OLLAMA_TOP_K", "20"))
    # Number of tokens (or prediction length) for Ollama generation. Increase for longer outputs.
    OLLAMA_NUM_PREDICT: int = int(os.getenv("OLLAMA_NUM_PREDICT", "4096"))
    # Qwen3-specific thinking mode toggle (controls Ollama `think` param)
    OLLAMA_THINKING_MODE: bool = os.getenv("OLLAMA_THINKING_MODE", "false").lower() == "true"
    # Minimum sources required before attempting answer
    MIN_RETRIEVED_RESULTS: int = int(os.getenv("MIN_RETRIEVED_RESULTS", "1"))
    REQUIRE_SOURCES: bool = os.getenv("REQUIRE_SOURCES", "true").lower() == "true"
    # Enable query expansion (topical synonyms). Set to false to disable.
    ENABLE_QUERY_EXPANSION: bool = os.getenv("ENABLE_QUERY_EXPANSION", "true").lower() == "true"
    # Enable HyDE-style hypothetical passage generation at query time.
    ENABLE_HYDE: bool = os.getenv("ENABLE_HYDE", "true").lower() == "true"
    # Maximum tokens to request from the local model when generating a HyDE passage.
    HYDE_MAX_TOKENS: int = int(os.getenv("HYDE_MAX_TOKENS", "200"))
    # Timeout for HyDE generation requests. Set to 0 for no timeout.
    HYDE_TIMEOUT_S: int = int(os.getenv("HYDE_TIMEOUT_S", "0"))
    # Enable IRAC-formatted generation.
    ENABLE_IRAC_FORMAT: bool = os.getenv("ENABLE_IRAC_FORMAT", "true").lower() == "true"
    # Enable multi-hop query decomposition for compound questions.
    ENABLE_QUERY_DECOMPOSITION: bool = os.getenv("ENABLE_QUERY_DECOMPOSITION", "false").lower() == "true"
    MAX_SUB_QUESTIONS: int = int(os.getenv("MAX_SUB_QUESTIONS", "4"))
    DECOMPOSE_TIMEOUT_S: int = int(os.getenv("DECOMPOSE_TIMEOUT_S", "10"))
    # Enable treatment-based citation graph scoring.
    ENABLE_TREATMENT_SIGNALS: bool = os.getenv("ENABLE_TREATMENT_SIGNALS", "true").lower() == "true"
    # Enable citation graph expansion on top of vector/BM25 retrieval.
    ENABLE_CITATION_GRAPH: bool = os.getenv("ENABLE_CITATION_GRAPH", "true").lower() == "true"
    CITATION_GRAPH_HOPS: int = int(os.getenv("CITATION_GRAPH_HOPS", "1"))
    CITATION_GRAPH_MAX_NODES: int = int(os.getenv("CITATION_GRAPH_MAX_NODES", "12"))
    # Enable jurisdiction-aware retrieval filtering.
    ENABLE_JURISDICTION_DETECTION: bool = os.getenv("ENABLE_JURISDICTION_DETECTION", "false").lower() == "true"
    # Enable freshness-based score adjustment.
    ENABLE_FRESHNESS_SCORING: bool = os.getenv("ENABLE_FRESHNESS_SCORING", "true").lower() == "true"
    FRESHNESS_ALPHA: float = float(os.getenv("FRESHNESS_ALPHA", "0.25"))
    # Enable answer attribution scoring.
    ENABLE_ATTRIBUTION_SCORING: bool = os.getenv("ENABLE_ATTRIBUTION_SCORING", "false").lower() == "true"
    ATTRIBUTION_THRESHOLD_LOW: float = float(os.getenv("ATTRIBUTION_THRESHOLD_LOW", "0.35"))
    ATTRIBUTION_THRESHOLD_HIGH: float = float(os.getenv("ATTRIBUTION_THRESHOLD_HIGH", "0.60"))
    JUDGE_DOUBLE_SCORE: bool = os.getenv("JUDGE_DOUBLE_SCORE", "true").lower() == "true"
    REGRESSION_THRESHOLD: float = float(os.getenv("REGRESSION_THRESHOLD", "0.3"))
    # When true, retrieval methods may return a debug trace along with results
    RETRIEVAL_DEBUG: bool = os.getenv("RETRIEVAL_DEBUG", "false").lower() == "true"
    # Confidence gate thresholds: if average retrieved relevance falls below these values,
    # the pipeline retries with broader query expansion before generating an answer.
    RETRIEVAL_CONFIDENCE_THRESHOLD_DEFAULT: float = float(os.getenv("RETRIEVAL_CONFIDENCE_THRESHOLD_DEFAULT", "0.30"))
    RETRIEVAL_CONFIDENCE_THRESHOLD_CASES: float = float(os.getenv("RETRIEVAL_CONFIDENCE_THRESHOLD_CASES", "0.30"))
    RETRIEVAL_CONFIDENCE_THRESHOLD_STATUTES: float = float(os.getenv("RETRIEVAL_CONFIDENCE_THRESHOLD_STATUTES", "0.30"))
    RETRIEVAL_CONFIDENCE_THRESHOLD_REGULATIONS: float = float(os.getenv("RETRIEVAL_CONFIDENCE_THRESHOLD_REGULATIONS", "0.30"))
    RETRIEVAL_CONFIDENCE_THRESHOLD_TEXTBOOKS: float = float(os.getenv("RETRIEVAL_CONFIDENCE_THRESHOLD_TEXTBOOKS", "0.30"))
    RETRIEVAL_CONFIDENCE_THRESHOLD_SESSION: float = float(os.getenv("RETRIEVAL_CONFIDENCE_THRESHOLD_SESSION", "0.30"))
    RETRIEVAL_CONFIDENCE_REWRITE_ENABLED: bool = os.getenv("RETRIEVAL_CONFIDENCE_REWRITE_ENABLED", "true").lower() == "true"
    # Minimum recommended length for LLM answers (words). Used to nudge output verbosity.
    MIN_OUTPUT_WORDS: int = int(os.getenv("MIN_OUTPUT_WORDS", "200"))
    # When case sources are present, attempt to mention at least this many distinct cases
    MIN_CASES_TO_MENTION: int = int(os.getenv("MIN_CASES_TO_MENTION", "2"))

def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info(f"Selected device: {device}")
    return device

# expose module-level constants
Config = Config()
get_device = get_device
