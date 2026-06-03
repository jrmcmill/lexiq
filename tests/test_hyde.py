from unittest.mock import MagicMock

import requests

from src.rag.hyde import hyde_prompt


def test_hyde_prompt_strips_preamble(monkeypatch):
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        'response': 'Here is a hypothetical passage: The court holds that the ADA requires reasonable accommodation when the employer can do so without undue hardship.'
    }

    monkeypatch.setattr('src.rag.hyde.requests.post', lambda *args, **kwargs: response)

    passage = hyde_prompt('Does the ADA require remote work?')

    assert passage.startswith('The court holds')
    assert 'Here is a hypothetical passage' not in passage


def test_hyde_prompt_timeout_falls_back(monkeypatch):
    def raise_timeout(*args, **kwargs):
        raise requests.exceptions.Timeout()

    monkeypatch.setattr('src.rag.hyde.requests.post', raise_timeout)

    query = 'What is the standard for probable cause?'
    passage = hyde_prompt(query)

    assert passage == query


def test_hyde_prompt_empty_response_falls_back(monkeypatch):
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {'response': '   '}

    monkeypatch.setattr('src.rag.hyde.requests.post', lambda *args, **kwargs: response)

    query = 'When does equitable tolling apply?'
    passage = hyde_prompt(query)

    assert passage == query