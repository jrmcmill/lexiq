from src.data.chunking import context_aware_chunk_text


def test_context_aware_chunk_text_keeps_sentences_intact():
    text = 'First idea here. Second idea there.'

    chunks = context_aware_chunk_text(text, chunk_tokens=5, overlap=0)

    assert [chunk for _, chunk in chunks] == ['First idea here.', 'Second idea there.']