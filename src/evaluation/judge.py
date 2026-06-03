import requests
import json
from datetime import datetime
from src.config import Config
from src.observability.logger import get_logger

logger = get_logger(__name__)

class LLMJudge:
    def __init__(self):
        self.base = Config.OLLAMA_BASE_URL
        self.model = Config.OLLAMA_MODEL

    def _call_ollama(self, prompt: str) -> str:
        payload = {"model": self.model, "prompt": prompt, "stream": False, "temperature": 0, "top_p": 1}
        try:
            resp = requests.post(f"{self.base}/api/generate", json=payload, timeout=None)
            resp.raise_for_status()
            return resp.json().get("response", "")
        except requests.exceptions.RequestException as e:
            logger.error(str(e))
            raise RuntimeError("Ollama is not running. Start it with: ollama serve")

    def _parse_score(self, text: str) -> dict:
        cleaned = (text or "").strip()
        if cleaned.startswith('```'):
            parts = cleaned.split('\n')
            if parts and parts[0].startswith('```'):
                cleaned = '\n'.join(parts[1:])
                if cleaned.endswith('```'):
                    cleaned = '\n'.join(parts[1:-1])
        try:
            parsed = json.loads(cleaned)
        except Exception:
            try:
                parsed = eval(cleaned, {})
            except Exception:
                return {
                    "faithfulness": 0,
                    "relevance": 0,
                    "completeness": 0,
                    "citation_accuracy": 0,
                    "reasoning": "parse_failed",
                }

        if not isinstance(parsed, dict):
            return {
                "faithfulness": 0,
                "relevance": 0,
                "completeness": 0,
                "citation_accuracy": 0,
                "reasoning": "parse_failed",
            }

        parsed.setdefault("faithfulness", 0)
        parsed.setdefault("relevance", 0)
        parsed.setdefault("completeness", 0)
        parsed.setdefault("citation_accuracy", 0)
        parsed.setdefault("reasoning", "")
        return parsed

    def _score_once(self, question: str, context: str, answer: str) -> dict:
        prompt = f"You are an impartial evaluator for a legal research AI assistant.\nScore the answer below on four dimensions (each 1-5):\n\nFAITHFULNESS: Does the answer only make claims supported by the context?\nRELEVANCE: Does the answer directly address the question?\nCOMPLETENESS: Does the answer cover all key aspects of the question?\nCITATION_ACCURACY: Do the citations in the answer appear verbatim in the retrieved sources?\n\nQuestion: {question}\nContext (retrieved sources): {context[:2000]}\nAnswer: {answer}\n\nReturn ONLY valid JSON in this format, with no preamble:\n{{\"faithfulness\": <1-5>, \"relevance\": <1-5>,\n \"completeness\": <1-5>, \"citation_accuracy\": <1-5>, \"reasoning\": \"<one sentence>\"}}"
        try:
            resp = self._call_ollama(prompt)
        except Exception:
            return {"faithfulness": 0, "relevance": 0, "completeness": 0, "citation_accuracy": 0, "reasoning": "call_failed", "question_preview": question[:80], "answer_preview": answer[:80], "timestamp": datetime.utcnow().isoformat() + 'Z'}

        parsed = self._parse_score(resp)
        parsed.update({"question_preview": question[:80], "answer_preview": answer[:80], "timestamp": datetime.utcnow().isoformat() + 'Z'})
        return parsed

    def score(self, question: str, context: str, answer: str, case_id: str | None = None) -> dict:
        if getattr(Config, 'JUDGE_DOUBLE_SCORE', True):
            first = self._score_once(question, context, answer)
            second = self._score_once(question, context, answer)
            dimensions = ["faithfulness", "relevance", "completeness", "citation_accuracy"]

            disagreement = []
            for dimension in dimensions:
                first_value = float(first.get(dimension, 0) or 0)
                second_value = float(second.get(dimension, 0) or 0)
                if abs(first_value - second_value) > 1.5:
                    disagreement.append((dimension, first_value, second_value))

            if disagreement:
                logger.warning(
                    "Judge disagreement for %s: first=%s second=%s",
                    case_id or question[:80],
                    {dimension: first.get(dimension, 0) for dimension in dimensions},
                    {dimension: second.get(dimension, 0) for dimension in dimensions},
                )

            averaged = {dimension: (float(first.get(dimension, 0) or 0) + float(second.get(dimension, 0) or 0)) / 2.0 for dimension in dimensions}
            averaged.update({
                "reasoning": first.get("reasoning") or second.get("reasoning") or "",
                "question_preview": question[:80],
                "answer_preview": answer[:80],
                "timestamp": datetime.utcnow().isoformat() + 'Z',
            })
            return averaged

        return self._score_once(question, context, answer)

if __name__ == '__main__':
    j = LLMJudge()
    print(j.score('Q','ctx','A'))
