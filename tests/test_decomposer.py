from unittest.mock import MagicMock

import requests

from src.agent.decomposer import decompose_query


def test_decompose_query_splits_compound_question(monkeypatch):
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        'response': '1. Does the ADA require reasonable accommodation?\n2. Is remote work a reasonable accommodation?\n3. Does Ninth Circuit precedent support that result?'
    }

    monkeypatch.setattr('src.agent.decomposer.requests.post', lambda *args, **kwargs: response)
    monkeypatch.setattr('src.agent.decomposer.Config.ENABLE_QUERY_DECOMPOSITION', True)

    items = decompose_query('Does the ADA require remote work as a reasonable accommodation under Ninth Circuit precedent?')

    assert items == [
        'Does the ADA require reasonable accommodation?',
        'Is remote work a reasonable accommodation?',
        'Does Ninth Circuit precedent support that result?',
    ]


def test_decompose_query_timeout_returns_none(monkeypatch):
    def raise_timeout(*args, **kwargs):
        raise requests.exceptions.Timeout()

    monkeypatch.setattr('src.agent.decomposer.requests.post', raise_timeout)
    monkeypatch.setattr('src.agent.decomposer.Config.ENABLE_QUERY_DECOMPOSITION', True)

    assert decompose_query('What are the elements of negligence?') is None


def test_decompose_query_single_item_returns_none(monkeypatch):
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {'response': '1. What is the standard for probable cause?'}

    monkeypatch.setattr('src.agent.decomposer.requests.post', lambda *args, **kwargs: response)
    monkeypatch.setattr('src.agent.decomposer.Config.ENABLE_QUERY_DECOMPOSITION', True)

    assert decompose_query('What is the standard for probable cause?') is None