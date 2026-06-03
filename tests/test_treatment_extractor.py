from src.rag.treatment_extractor import extract_treatment_signal


def test_extract_treatment_signal_finds_overruled():
    text = 'We overrule Smith v. Jones and hold that the earlier case no longer controls.'
    signal = extract_treatment_signal(text, 'Smith v. Jones')

    assert signal.treatment == 'overruled'
    assert signal.confidence == 1.0


def test_extract_treatment_signal_defaults_to_cited():
    text = 'The court cites Smith v. Jones in passing.'
    signal = extract_treatment_signal(text, 'Smith v. Jones')

    assert signal.treatment == 'cited'
    assert signal.confidence == 0.3


def test_extract_treatment_signal_handles_missing_target():
    signal = extract_treatment_signal('', 'Smith v. Jones')

    assert signal.treatment == 'cited'
    assert signal.excerpt == ''