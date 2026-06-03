from src.agent.jurisdiction_detector import detect_jurisdiction


def test_detect_jurisdiction_finds_ninth_circuit():
    hint = detect_jurisdiction('Does Ninth Circuit precedent govern remote work as a reasonable accommodation?')

    assert hint.level == 'circuit'
    assert hint.circuit == '9th'
    assert hint.confidence >= 0.6


def test_detect_jurisdiction_scotus():
    hint = detect_jurisdiction('What did SCOTUS hold about qualified immunity?')

    assert hint.level == 'scotus'
    assert hint.confidence >= 0.9


def test_detect_jurisdiction_unknown():
    hint = detect_jurisdiction('Explain the rule.')

    assert hint.level == 'unknown'
    assert hint.confidence == 0.0