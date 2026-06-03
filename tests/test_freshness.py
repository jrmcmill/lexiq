from datetime import date

from src.rag.freshness import compute_freshness_score


def test_compute_freshness_score_recent_case():
    assert compute_freshness_score('2023-01-01', reference_date=date(2026, 1, 1)) == 1.0


def test_compute_freshness_score_old_case_penalized():
    score = compute_freshness_score('1990-01-01', reference_date=date(2026, 1, 1))

    assert score == 0.5


def test_compute_freshness_score_malformed_date():
    assert compute_freshness_score('not-a-date', reference_date=date(2026, 1, 1)) == 0.7