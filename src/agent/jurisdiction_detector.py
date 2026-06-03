from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass
class JurisdictionHint:
    level: str
    circuit: str | None = None
    state: str | None = None
    confidence: float = 0.0


_CIRCUIT_PATTERNS = {
    "1st": r"\b(1st|first) circuit\b|\b1st cir\.?\b|\bfirst cir\.?\b",
    "2nd": r"\b(2nd|second) circuit\b|\b2nd cir\.?\b|\bsecond cir\.?\b",
    "3rd": r"\b(3rd|third) circuit\b|\b3rd cir\.?\b|\bthird cir\.?\b",
    "4th": r"\b(4th|fourth) circuit\b|\b4th cir\.?\b|\bfourth cir\.?\b",
    "5th": r"\b(5th|fifth) circuit\b|\b5th cir\.?\b|\bfifth cir\.?\b",
    "6th": r"\b(6th|sixth) circuit\b|\b6th cir\.?\b|\bsixth cir\.?\b",
    "7th": r"\b(7th|seventh) circuit\b|\b7th cir\.?\b|\bseventh cir\.?\b",
    "8th": r"\b(8th|eighth) circuit\b|\b8th cir\.?\b|\beighth cir\.?\b",
    "9th": r"\b(9th|ninth) circuit\b|\b9th cir\.?\b|\bninth cir\.?\b",
    "10th": r"\b(10th|tenth) circuit\b|\b10th cir\.?\b|\btenth cir\.?\b",
    "11th": r"\b(11th|eleventh) circuit\b|\b11th cir\.?\b|\beleventh cir\.?\b",
    "DC": r"\b(dc|d\.c\.) circuit\b|\bdistrict of columbia circuit\b",
    "Fed": r"\bfederal circuit\b|\bfed\. cir\.?\b",
}

_STATE_PATTERNS = {
    "CA": r"\bcalifornia\b|\bca\b",
    "TX": r"\btexas\b|\btx\b",
    "NY": r"\bnew york\b|\bny\b",
    "FL": r"\bflorida\b|\bfl\b",
    "IL": r"\billinois\b|\bil\b",
    "PA": r"\bpennsylvania\b|\bpa\b",
    "NJ": r"\bnew jersey\b|\bnj\b",
    "MA": r"\bmassachusetts\b|\bma\b",
}


def detect_jurisdiction(query: str) -> JurisdictionHint:
    text = (query or "").lower()
    if not text.strip():
        return JurisdictionHint(level="unknown", confidence=0.0)

    if re.search(r"\b(scotus|supreme court|cert granted)\b", text):
        return JurisdictionHint(level="scotus", confidence=0.95)

    for circuit, pattern in _CIRCUIT_PATTERNS.items():
        if re.search(pattern, text, flags=re.IGNORECASE):
            return JurisdictionHint(level="circuit", circuit=circuit, confidence=0.9)

    for state, pattern in _STATE_PATTERNS.items():
        if re.search(pattern, text, flags=re.IGNORECASE):
            return JurisdictionHint(level="state", state=state, confidence=0.8)

    if re.search(r"\b(federal law|u\.s\. code|usc|cfr|federal)\b", text):
        return JurisdictionHint(level="federal", confidence=0.7)

    return JurisdictionHint(level="unknown", confidence=0.0)