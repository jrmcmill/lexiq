import re
import time

import requests

from src.config import Config
from src.observability.logger import get_logger

logger = get_logger(__name__)

HYDE_SYSTEM_PROMPT = """You are a legal document generator. Write a short excerpt (120–180 words) from a 
court opinion, statute, or regulation that would directly answer the following legal 
question. Write in the authoritative style of an actual legal document — use precise 
legal language, cite a plausible statute or precedent inline, and do not include any 
conversational framing, preamble, or explanation. Output only the document excerpt."""

_PREAMBLE_RE = re.compile(
    r"^(?:here is(?:\s+a|\s+an|\s+the)?(?: hypothetical)?(?: legal)?(?: document)?(?: passage|excerpt)?|"
    r"a hypothetical(?: legal)?(?: document)?(?: passage|excerpt)?|"
    r"hypothetical(?: legal)?(?: document)?(?: passage|excerpt)?|excerpt|passage)\s*[:\-–—]?\s*",
    re.IGNORECASE,
)


def _strip_preamble(text: str) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    cleaned = _PREAMBLE_RE.sub("", cleaned)
    cleaned = re.sub(r'^"+|"+$', '', cleaned).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def hyde_prompt(query: str) -> str:
    """Generate a hypothetical legal excerpt for retrieval, falling back to the original query."""
    query_text = (query or "").strip()
    if not query_text:
        return ""

    timeout_s = getattr(Config, "HYDE_TIMEOUT_S", 0)
    request_timeout = None if timeout_s <= 0 else timeout_s
    if request_timeout is None:
        logger.info("HyDE running without a timeout")

    prompt = (
        f"{HYDE_SYSTEM_PROMPT}\n\n"
        f"Question: {query_text}\n"
    )
    payload = {
        "model": Config.OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "temperature": Config.OLLAMA_TEMPERATURE,
        "top_p": Config.OLLAMA_TOP_P,
        "top_k": Config.OLLAMA_TOP_K,
        "num_predict": getattr(Config, "HYDE_MAX_TOKENS", 200),
    }

    started = time.perf_counter()
    try:
        response = requests.post(
            f"{Config.OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=request_timeout,
        )
        response.raise_for_status()
        data = response.json()
        passage = _strip_preamble(data.get("response", ""))
        if not passage:
            logger.warning("HyDE generation returned an empty passage; falling back to the original query")
            return query_text
        elapsed = time.perf_counter() - started
        logger.info(f"HyDE generation completed in {elapsed:.2f}s")
        logger.debug(f"HyDE passage: {passage}")
        return passage
    except requests.exceptions.Timeout:
        elapsed = time.perf_counter() - started
        logger.warning(f"HyDE generation timed out after {elapsed:.2f}s; falling back to the original query")
    except requests.exceptions.RequestException as exc:
        elapsed = time.perf_counter() - started
        logger.warning(f"HyDE generation failed after {elapsed:.2f}s: {exc}; falling back to the original query")
    except Exception as exc:
        elapsed = time.perf_counter() - started
        logger.warning(f"HyDE generation encountered an unexpected error after {elapsed:.2f}s: {exc}; falling back to the original query")

    return query_text