"""Semantic Scholar client: pacing, retries and what gets cached (no network)."""

import types

import pytest

from synth import librarian


def response(status, payload=None, headers=None):
    return types.SimpleNamespace(status_code=status, headers=headers or {},
                                 json=lambda: payload)


@pytest.fixture
def s2(monkeypatch, tmp_path):
    """Replays a scripted list of responses and records sleeps instead of waiting."""
    script, sleeps = [], []

    def fake_get(*args, **kwargs):
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(librarian, "S2_CACHE", tmp_path)
    monkeypatch.setattr(librarian.requests, "get", fake_get)
    monkeypatch.setattr(librarian.time, "sleep", sleeps.append)
    monkeypatch.setattr(librarian, "_last_call", 0)
    return types.SimpleNamespace(script=script, sleeps=sleeps, cache=tmp_path)


def test_success_is_cached_and_reused(s2):
    s2.script.append(response(200, {"data": [1]}))
    assert librarian.s2_get("/paper/search", {"query": "q"}) == {"data": [1]}
    assert librarian.s2_get("/paper/search", {"query": "q"}) == {"data": [1]}  # from cache
    assert s2.script == []


def test_rate_limit_is_retried_until_success(s2):
    s2.script += [response(429), response(429), response(200, {"ok": True})]
    assert librarian.s2_get("/paper/x") == {"ok": True}
    assert [w for w in s2.sleeps if w >= 3] == [3, 6]


def test_retry_after_header_is_honoured(s2):
    s2.script += [response(429, headers={"Retry-After": "9"}), response(200, {"ok": True})]
    librarian.s2_get("/paper/x")
    assert 9.0 in s2.sleeps


def test_persistent_rate_limit_is_not_cached(s2):
    s2.script += [response(429)] * 4
    assert librarian.s2_get("/paper/x") is None
    assert list(s2.cache.iterdir()) == []      # next run will ask again


def test_network_error_is_retried_and_not_cached(s2):
    s2.script += [ConnectionError("reset"), response(200, {"ok": True})]
    assert librarian.s2_get("/paper/x") == {"ok": True}


def test_not_found_is_cached_as_miss(s2):
    s2.script.append(response(404))
    assert librarian.s2_get("/paper/missing") is None
    assert librarian.s2_get("/paper/missing") is None   # from cache, no request
    assert s2.script == []


def test_requests_are_spaced_at_least_one_second(s2, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(librarian.time, "time", lambda: clock[0])
    librarian._last_call = 100.0
    librarian.rate_limit()
    assert s2.sleeps[-1] == pytest.approx(librarian.S2_MIN_INTERVAL)
