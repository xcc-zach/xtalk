"""Tests for the optional SearchApi backend of the built-in web_search tool."""

import sys
import types

import pytest

from xtalk.models.agents.tools import retrievers

EMPTY = "No relevant results found."
GOTO = "https://www.google.com/goto?url=abc"
ROW = {"title": "Go", "link": "https://go.dev", "snippet": "The Go language"}


def _answer(rows, status="Success", **extra):
    return {"search_metadata": {"status": status}, "organic_results": rows, **extra}


@pytest.fixture
def search(monkeypatch):
    """Return a function that runs web_search against one stubbed answer."""
    for name in ("SERPER_API_KEY", "GOOGLE_SERPER_API_KEY", "KEENABLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SEARCHAPI_API_KEY", "a-test")

    def run(payload, status_code=200, **args):
        calls = []

        def respond(method):
            def call(url, **kwargs):
                calls.append({"method": method, "url": url, **kwargs})
                return types.SimpleNamespace(
                    status_code=status_code,
                    ok=status_code < 400,
                    json=lambda: payload,
                )

            return call

        module = types.SimpleNamespace(get=respond("GET"), post=respond("POST"))
        monkeypatch.setitem(sys.modules, "requests", module)
        tool = retrievers.build_web_search_tool()
        return tool.invoke({"query": "golang", **args}), calls

    return run


def test_request_and_result_format(search):
    rows = [
        {"title": "No link"},
        {**ROW, "domain": "go.dev"},
        {**ROW, "link": "https://two.example"},
    ]
    out, calls = search(_answer(rows), max_results=1)

    assert out.endswith("]\n1. Go — The Go language\nhttps://go.dev")
    assert calls == [
        {
            "method": "GET",
            "url": retrievers.SEARCHAPI_SEARCH_URL,
            "headers": {"Authorization": "Bearer a-test"},
            "params": {"engine": "google", "q": "golang"},
            "timeout": 12,
        }
    ]


@pytest.mark.parametrize(
    "region, lang, expected",
    [
        ("US", "en-US", {"gl": "us", "hl": "en"}),
        ("cn", "zh", {"gl": "cn", "hl": "zh-cn"}),
        ("hk", "zh-HK", {"gl": "hk", "hl": "zh-tw"}),
        ("br", "pt-BR", {"gl": "br", "hl": "pt-br"}),
        ("il", "he", {"gl": "il", "hl": "iw"}),
        ("Shenzhen", None, {}),
        (" ", " ", {}),
    ],
)
def test_region_and_lang(search, region, lang, expected):
    args = {"region": region, "lang": lang}
    _, calls = search(_answer([ROW]), **{k: v for k, v in args.items() if v})

    assert calls[0]["params"] == {"engine": "google", "q": "golang", **expected}


@pytest.mark.parametrize(
    "site, title",
    [
        ({"domain": "www.go.dev", "source": "Go"}, "Go (go.dev)"),
        ({"source": "Medium"}, "Go (Medium)"),
        ({}, "Go"),
    ],
)
def test_google_redirect_links_name_the_site(search, site, title):
    out, _ = search(_answer([{**ROW, "link": GOTO, **site}]))

    assert out.endswith(f"1. {title} — The Go language\n{GOTO}")


@pytest.mark.parametrize(
    "payload",
    [
        _answer([]),
        _answer(None),
        _answer(None, error="Google didn't return any results."),
    ],
)
def test_empty_results(search, payload):
    assert search(payload)[0] == EMPTY


@pytest.mark.parametrize(
    "payload, status_code, message",
    [
        ({"error": "Invalid API key a-test"}, 401, "SearchApi returned HTTP 401"),
        (_answer([ROW], status="Processing"), 200, "did not finish the search"),
        ({"organic_results": []}, 200, "did not finish the search"),
        (_answer([], error="Upstream a-test"), 200, "reported an error"),
        (_answer([{"title": "No link"}]), 200, "results without links"),
    ],
)
def test_failures_are_not_empty_results(search, payload, status_code, message):
    out, _ = search(payload, status_code)

    assert out.startswith("Search error: ")
    assert message in out
    assert "a-test" not in out


def test_unusable_key_is_not_sent_or_shown(search, monkeypatch):
    monkeypatch.setenv("SEARCHAPI_API_KEY", "bad\nkey")
    out, calls = search(_answer([ROW]))

    assert out == "Search error: SEARCHAPI_API_KEY contains invalid characters"
    assert calls == []


@pytest.mark.parametrize(
    "name, url",
    [
        ("SERPER_API_KEY", "https://google.serper.dev/search"),
        ("KEENABLE_API_KEY", retrievers.KEENABLE_SEARCH_URL),
    ],
)
def test_existing_backends_win(search, monkeypatch, name, url):
    monkeypatch.setenv(name, "other")
    _, calls = search({"organic": [ROW], "results": [ROW]})

    assert [c["url"] for c in calls] == [url]
