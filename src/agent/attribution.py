from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import numpy as np


@dataclass
class SentenceAttribution:
    sentence: str
    score: float
    best_source_id: str
    label: str


class AttributionScorer:
    def __init__(self, embedder, threshold_low: float = 0.35, threshold_high: float = 0.60):
        self.embedder = embedder
        self.threshold_low = threshold_low
        self.threshold_high = threshold_high

    def _split_sentences(self, text: str) -> list[str]:
        pieces = re.split(r"(?<=[.!?])\s+", (text or "").strip())
        return [piece.strip() for piece in pieces if piece and piece.strip()]

    def _to_vector(self, value: Any) -> np.ndarray:
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        return arr

    def _cosine_similarity(self, left: np.ndarray, right: np.ndarray) -> float:
        left_norm = np.linalg.norm(left)
        right_norm = np.linalg.norm(right)
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return float(np.dot(left, right) / (left_norm * right_norm))

    def score(self, answer_text: str, source_embeddings: list[np.ndarray]) -> list[SentenceAttribution]:
        sentences = self._split_sentences(answer_text)
        if not sentences or not source_embeddings:
            return []

        source_vectors = [self._to_vector(embedding) for embedding in source_embeddings]
        source_ids = [str(index) for index in range(len(source_vectors))]
        sent_embeddings = self.embedder.embed(sentences)
        results: list[SentenceAttribution] = []
        for sentence, sent_embedding in zip(sentences, sent_embeddings):
            sent_vector = self._to_vector(sent_embedding)
            best_score = -1.0
            best_source_id = ""
            for source_id, source_vector in zip(source_ids, source_vectors):
                score = self._cosine_similarity(sent_vector, source_vector)
                if score > best_score:
                    best_score = score
                    best_source_id = source_id
            label = "grounded" if best_score >= self.threshold_high else "partial" if best_score >= self.threshold_low else "unsupported"
            results.append(SentenceAttribution(sentence=sentence, score=float(max(0.0, min(1.0, best_score))), best_source_id=best_source_id, label=label))
        return results
