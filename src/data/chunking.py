import re


_PARAGRAPH_RE = re.compile(r"\n{2,}")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'“(A-Z0-9])")


def _word_count(text: str) -> int:
    return len((text or "").split())


def _split_sentences(paragraph: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", (paragraph or "")).strip()
    if not cleaned:
        return []
    pieces = [piece.strip() for piece in _SENTENCE_RE.split(cleaned) if piece.strip()]
    return pieces or [cleaned]


def _split_overlong_unit(unit: str, max_words: int, overlap_words: int) -> list[str]:
    words = (unit or "").split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]

    step = max(1, max_words - overlap_words)
    chunks: list[str] = []
    index = 0
    while index < len(words):
        piece = words[index:index + max_words]
        if not piece:
            break
        chunks.append(" ".join(piece))
        if index + max_words >= len(words):
            break
        index += step
    return chunks


def _extract_units(text: str, max_words: int, overlap_words: int) -> list[str]:
    normalized = re.sub(r"\s+", " ", (text or "")).strip()
    if not normalized:
        return []

    units: list[str] = []
    paragraphs = [paragraph.strip() for paragraph in _PARAGRAPH_RE.split(text) if paragraph.strip()]
    if not paragraphs:
        paragraphs = [normalized]

    for paragraph in paragraphs:
        if _word_count(paragraph) <= max_words:
            units.append(re.sub(r"\s+", " ", paragraph).strip())
            continue

        sentences = _split_sentences(paragraph)
        if len(sentences) <= 1:
            units.extend(_split_overlong_unit(paragraph, max_words, overlap_words))
        else:
            for sentence in sentences:
                if _word_count(sentence) <= max_words:
                    units.append(sentence)
                else:
                    units.extend(_split_overlong_unit(sentence, max_words, overlap_words))

    return [unit for unit in units if unit.strip()]


def context_aware_chunk_text(text: str, chunk_tokens: int = 512, overlap: int = 100) -> list[tuple[int, str]]:
    token_per_word = 0.75
    max_words = max(1, int(chunk_tokens * token_per_word))
    overlap_words = max(0, int(overlap * token_per_word))
    units = _extract_units(text, max_words, overlap_words)
    if not units:
        return []

    chunks: list[tuple[int, str]] = []
    current_units: list[str] = []
    current_words = 0
    chunk_index = 0

    def flush_current():
        nonlocal current_units, current_words, chunk_index
        if not current_units:
            return
        chunk_text = " ".join(current_units).strip()
        if chunk_text:
            chunks.append((chunk_index, chunk_text))
            chunk_index += 1
        if overlap_words > 0:
            overlap_units: list[str] = []
            overlap_count = 0
            for unit in reversed(current_units):
                overlap_units.insert(0, unit)
                overlap_count += _word_count(unit)
                if overlap_count >= overlap_words:
                    break
            current_units = overlap_units
            current_words = sum(_word_count(unit) for unit in current_units)
        else:
            current_units = []
            current_words = 0

    for unit in units:
        unit_words = _word_count(unit)
        if current_units and current_words + unit_words > max_words:
            flush_current()
        current_units.append(unit)
        current_words += unit_words

    flush_current()
    return chunks