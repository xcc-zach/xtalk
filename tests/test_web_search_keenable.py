"""Tests for the optional Keenable backend of the built-in web_search tool."""

import sys
import types

import pytest

from xtalk.models.agents.tools import retrievers


class _FakeResponse:
    def __init__(self, payload, ok=True):
        self._payload = payload
        self.ok = ok

    def json(self):
        return self._payload


@pytest.fixture
def fake_requests(monkeypatch):
    calls = []
    responses = {}

    def post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "json": json})
        return responses[url]

    module = types.SimpleNamespace(post=post)
    monkeypatch.setitem(sys.modules, "requests", module)
    return calls, responses


def _clear_keys(monkeypatch):
    for name in (
        "SERPER_API_KEY",
        "GOOGLE_SERPER_API_KEY",
        "KEENABLE_API_KEY",
        "SEARCHAPI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_keenable_used_when_only_keenable_key_set(monkeypatch, fake_requests):
    calls, responses = fake_requests
    _clear_keys(monkeypatch)
    monkeypatch.setenv("KEENABLE_API_KEY", "k-test")
    responses[retrievers.KEENABLE_SEARCH_URL] = _FakeResponse(
        {"results": [{"title": "Go", "url": "https://go.dev", "snippet": "The Go language"}]}
    )

    tool = retrievers.build_web_search_tool()
    out = tool.invoke({"query": "golang", "max_results": 3, "region": "us", "lang": "en"})

    assert "1. Go — The Go language\nhttps://go.dev" in out
    assert calls[0]["url"] == retrievers.KEENABLE_SEARCH_URL
    assert calls[0]["headers"]["X-API-Key"] == "k-test"
    assert calls[0]["json"] == {"query": "golang", "max_results": 3}


def test_serper_stays_default_when_both_keys_set(monkeypatch, fake_requests):
    calls, responses = fake_requests
    _clear_keys(monkeypatch)
    monkeypatch.setenv("SERPER_API_KEY", "s-test")
    monkeypatch.setenv("KEENABLE_API_KEY", "k-test")
    responses["https://google.serper.dev/search"] = _FakeResponse(
        {"organic": [{"title": "Go", "link": "https://go.dev", "snippet": "The Go language"}]}
    )

    tool = retrievers.build_web_search_tool()
    out = tool.invoke({"query": "golang"})

    assert "https://go.dev" in out
    assert [c["url"] for c in calls] == ["https://google.serper.dev/search"]


def test_missing_keys_message_unchanged(monkeypatch, fake_requests):
    _clear_keys(monkeypatch)
    tool = retrievers.build_web_search_tool()
    assert tool.invoke({"query": "golang"}) == "Search service is unavailable: missing SERPER_API_KEY."


def test_keenable_empty_results(monkeypatch, fake_requests):
    _, responses = fake_requests
    _clear_keys(monkeypatch)
    monkeypatch.setenv("KEENABLE_API_KEY", "k-test")
    responses[retrievers.KEENABLE_SEARCH_URL] = _FakeResponse({"results": []})

    tool = retrievers.build_web_search_tool()
    assert tool.invoke({"query": "golang"}) == "No relevant results found."
