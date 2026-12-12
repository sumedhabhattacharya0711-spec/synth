"""Shared arXiv client: pacing, retries, and that every caller uses it (no network)."""

import types

import arxiv
import pytest
import requests

from synth import arxiv_client, librarian, orchestrator


class ScriptedClient:
    """Stands in for arxiv.Client: replays results or raises, records calls."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def results(self, search):
        self.calls.append(search.query)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return iter(item)


def paper(title):
    return types.SimpleNamespace(
        title=title, summary="abstract " * 10, pdf_url="https://arxiv.org/pdf/1",
        entry_id="http://arxiv.org/abs/2401.00001v1",
        published=types.SimpleNamespace(year=2024))


@pytest.fixture
def client(monkeypatch):
    sleeps = []
    monkeypatch.setattr(arxiv_client.time, "sleep", sleeps.append)
    orchestrator.ARXIV_CACHE.clear()

    def install(*script):
        fake = ScriptedClient(script)
        monkeypatch.setattr(arxiv_client, "_client", fake)
        fake.sleeps = sleeps
        return fake
    return install


def http_error(status):
    return arxiv.HTTPError("https://export.arxiv.org/api/query", 0, status)


def test_shared_client_is_paced_at_three_seconds():
    assert arxiv_client.ARXIV_MIN_INTERVAL == 3.0
    real = arxiv.Client(delay_seconds=arxiv_client.ARXIV_MIN_INTERVAL)
    assert real.delay_seconds == 3.0


def test_rate_limit_is_retried_until_success(client):
    fake = client(http_error(429), http_error(503), [paper("A")])
    assert [r.title for r in arxiv_client.arxiv_results("q")] == ["A"]
    assert fake.sleeps == [5, 10]


def test_network_error_is_retried(client):
    client(requests.ConnectionError("reset"), [paper("A")])
    assert len(arxiv_client.arxiv_results("q")) == 1


def test_gives_up_after_all_retries(client):
    fake = client(http_error(429), http_error(429), http_error(429))
    with pytest.raises(arxiv.HTTPError):
        arxiv_client.arxiv_results("q")
    assert len(fake.calls) == 3


def test_client_errors_are_not_retried(client):
    fake = client(http_error(400))
    with pytest.raises(arxiv.HTTPError):
        arxiv_client.arxiv_results("q")
    assert len(fake.calls) == 1


def test_orchestrator_uses_shared_client_and_does_not_cache_failures(client):
    fake = client(http_error(429), http_error(429), http_error(429), [paper("Dense retrieval")])
    assert orchestrator.arxiv_search_cached("dense retrieval") == ([], False)
    results, ok = orchestrator.arxiv_search_cached("dense retrieval")   # retried, not cached
    assert ok and results[0].title == "Dense retrieval"
    assert orchestrator.arxiv_search_cached("dense retrieval")[1]        # now from cache
    assert len(fake.calls) == 4


def test_librarian_uses_shared_client(client):
    fake = client([paper("Hybrid retrieval")])
    out = librarian.arxiv_search("hybrid retrieval", max_results=1)
    assert out[0]["title"] == "Hybrid retrieval"
    assert out[0]["arxiv_id"] == "2401.00001v1"
    assert fake.calls == ["hybrid retrieval"]


def test_librarian_returns_empty_list_when_arxiv_is_down(client):
    client(http_error(429), http_error(429), http_error(429))
    assert librarian.arxiv_search("anything") == []
