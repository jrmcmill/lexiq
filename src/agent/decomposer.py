import re
import time

import requests

from src.config import Config
from src.observability.logger import get_logger

logger = get_logger(__name__)

DECOMPOSE_PROMPT = """You are a legal research analyst. Given the following legal research question, 
identify whether it contains multiple distinct sub-questions that each require 
separate retrieval of cases, statutes, or regulations. If yes, break it into 
2–4 numbered sub-questions, each of which is a complete, standalone legal question. 
If the question is already focused and single-step, output only: 1. [original question]

Output only the numbered list. No preamble, no explanation.

Question: {query}"""


def _call_ollama(prompt: str, timeout_s: int) -> str:
    payload = {
        "model": Config.OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "temperature": Config.OLLAMA_TEMPERATURE,
        "top_p": Config.OLLAMA_TOP_P,
        "top_k": Config.OLLAMA_TOP_K,
        "num_predict": getattr(Config, "OLLAMA_NUM_PREDICT", 4096),
    }
    response = requests.post(f"{Config.OLLAMA_BASE_URL}/api/generate", json=payload, timeout=None)
    response.raise_for_status()
    return response.json().get("response", "")


def _parse_numbered_list(text: str) -> list[str]:
    items: list[str] = []
    for line in (text or "").splitlines():
        match = re.match(r"^\s*(\d+)\s*[\.:\)]\s*(.+?)\s*$", line)
        if match:
            item = match.group(2).strip()
            if item:
                items.append(item)
    if not items and text:
        match = re.search(r"^\s*1\s*[\.:\)]\s*(.+?)\s*$", text.strip())
        if match:
            items.append(match.group(1).strip())
    return items


def decompose_query(query: str) -> list[str] | None:
    query_text = (query or "").strip()
    if not query_text or not Config.ENABLE_QUERY_DECOMPOSITION:
        return None

    prompt = DECOMPOSE_PROMPT.format(query=query_text)
    started = time.perf_counter()
    try:
        response_text = _call_ollama(prompt, getattr(Config, "DECOMPOSE_TIMEOUT_S", 10))
        elapsed = time.perf_counter() - started
        logger.info(f"Query decomposition completed in {elapsed:.2f}s")
        items = _parse_numbered_list(response_text)
        if len(items) <= 1:
            return None
        max_items = max(1, int(getattr(Config, "MAX_SUB_QUESTIONS", 4)))
        return items[:max_items]
    except requests.exceptions.Timeout:
        elapsed = time.perf_counter() - started
        logger.warning(f"Query decomposition timed out after {elapsed:.2f}s; falling back to direct retrieval")
    except requests.exceptions.RequestException as exc:
        elapsed = time.perf_counter() - started
        logger.warning(f"Query decomposition failed after {elapsed:.2f}s: {exc}; falling back to direct retrieval")
    except Exception as exc:
        elapsed = time.perf_counter() - started
        logger.warning(f"Query decomposition errored after {elapsed:.2f}s: {exc}; falling back to direct retrieval")
    return None