"""Offline tests for the Tavily web search tool (requests is mocked)."""
import types

import pytest
import requests

import tools


def fake_response(payload):
    return types.SimpleNamespace(json=lambda: payload, raise_for_status=lambda: None)


def test_maps_tavily_results(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    seen = {}

    def fake_post(url, headers, json, timeout):
        seen.update(url=url, auth=headers["Authorization"], query=json["query"])
        return fake_response({"results": [{"title": "Silksong out now", "url": "https://x.test/a",
                                           "content": "Released on September 4, 2025.", "score": 0.9}]})

    monkeypatch.setattr(tools.requests, "post", fake_post)
    results = tools.search_web("Silksong release date")
    assert seen["url"] == "https://api.tavily.com/search" and seen["auth"] == "Bearer test-key"
    assert results == [{"name": "Silksong out now", "url": "https://x.test/a",
                        "text": "Released on September 4, 2025.", "origin": "web"}]


def test_timeout_returns_empty(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")

    def slow(*args, **kwargs):
        raise requests.Timeout("too slow")

    monkeypatch.setattr(tools.requests, "post", slow)
    assert tools.search_web("anything") == []


def test_missing_key_returns_empty_without_calling(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    def must_not_call(*args, **kwargs):
        raise AssertionError("no request without a key")

    monkeypatch.setattr(tools.requests, "post", must_not_call)
    assert tools.search_web("anything") == []


def test_search_web_can_pass_errors_to_the_caller(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")

    def slow(*args, **kwargs):
        raise requests.Timeout("too slow")

    monkeypatch.setattr(tools.requests, "post", slow)
    with pytest.raises(requests.Timeout):
        tools.search_web("anything", raise_errors=True)
