from __future__ import annotations

from datetime import date, datetime
import re


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except Exception:
            pass
    if re.fullmatch(r"\d{4}", text):
        try:
            return date(int(text), 1, 1)
        except Exception:
            return None
    try:
        return datetime.fromisoformat(text).date()
    except Exception:
        return None


def compute_freshness_score(decision_date: str | None, reference_date: date | None = None) -> float:
    reference = reference_date or date.today()
    parsed = _parse_date(decision_date)
    if parsed is None:
        return 0.7

    age_days = max(0, (reference - parsed).days)
    age_years = age_days / 365.25
    if age_years < 5:
        return 1.0
    if age_years < 15:
        return 1.0 - ((age_years - 5) / 10.0) * 0.2
    if age_years < 30:
        return 0.8 - ((age_years - 15) / 15.0) * 0.15
    return 0.5
