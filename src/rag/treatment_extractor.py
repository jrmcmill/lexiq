from __future__ import annotations

from dataclasses import dataclass
import re


TREATMENT_PATTERNS = {
    "overruled": r"\b(overrul(e|ed|ing)|expressly overrul|we overrule)\b",
    "criticized": r"\b(criticiz(e|ed|ing)|disapprov(e|ed|ing)|questioned in|we question)\b",
    "distinguished": r"\b(distinguish(ed|ing|able)|inapplicable here|factually distinct|does not control)\b",
    "limited": r"\b(limit(ed|ing) to|narrow(ed|ing)|declin(e|ed|ing) to extend|confined to)\b",
    "followed": r"\b(follow(ed|ing)|reaffirm(ed|ing)|consistent with|we adopt|in accord)\b",
    "cited": r"",
}


@dataclass
class TreatmentSignal:
    cited_case: str
    treatment: str
    confidence: float
    excerpt: str


def extract_treatment_signal(opinion_text: str, citation_string: str) -> TreatmentSignal:
    text = opinion_text or ""
    target = citation_string or ""
    if not text or not target:
        return TreatmentSignal(cited_case=target, treatment="cited", confidence=0.3, excerpt="")

    target_lower = target.lower()
    locations = [match.start() for match in re.finditer(re.escape(target_lower), text.lower())]
    if not locations:
        return TreatmentSignal(cited_case=target, treatment="cited", confidence=0.3, excerpt="")

    for location in locations:
        start = max(0, location - 300)
        end = min(len(text), location + len(target) + 300)
        window = text[start:end]
        for treatment, pattern in TREATMENT_PATTERNS.items():
            if treatment == "cited":
                continue
            if re.search(pattern, window, flags=re.IGNORECASE):
                confidence = 1.0 if treatment in {"overruled", "followed"} else 0.8
                return TreatmentSignal(cited_case=target, treatment=treatment, confidence=confidence, excerpt=window.strip())

    return TreatmentSignal(cited_case=target, treatment="cited", confidence=0.3, excerpt=text[max(0, locations[0] - 300):min(len(text), locations[0] + len(target) + 300)].strip())