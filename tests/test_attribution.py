import numpy as np

from src.agent.attribution import AttributionScorer


class FakeEmbedder:
    def embed(self, texts):
        return [np.array([1.0, 0.0]) if 'rule' in text.lower() else np.array([0.0, 1.0]) for text in texts]


def test_attribution_scorer_labels_sentences():
    scorer = AttributionScorer(FakeEmbedder(), threshold_low=0.2, threshold_high=0.8)
    answer = 'The rule is clear. This is speculative.'
    sources = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]

    results = scorer.score(answer, sources)

    assert len(results) == 2
    assert results[0].label in {'grounded', 'partial'}
    assert results[1].label in {'grounded', 'partial', 'unsupported'}


def test_attribution_scorer_empty_sources_returns_empty():
    scorer = AttributionScorer(FakeEmbedder())

    assert scorer.score('A short answer.', []) == []