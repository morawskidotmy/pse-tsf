"""Tests for the PSE API client (paging, filters) — no network."""

from __future__ import annotations

import urllib.error
import urllib.parse

import pytest

from psetsf import api


def test_page_builds_odata_url(monkeypatch):
    captured = {}

    def fake_get(url, timeout=60.0):
        captured["url"] = url
        return {"value": []}

    monkeypatch.setattr(api, "_get_json", fake_get)
    api.page("kse-load", where="business_date eq '2026-01-01'", first=10)
    parsed = urllib.parse.urlparse(captured["url"])
    assert parsed.path == "/api/kse-load"
    query = urllib.parse.parse_qs(parsed.query)
    assert query["$first"] == ["10"]
    assert query["$orderby"] == ["dtime asc"]
    assert query["$filter"] == ["business_date eq '2026-01-01'"]


def test_fetch_follows_next_link(monkeypatch):
    pages = [
        {"value": [{"v": 1}, {"v": 2}], "nextLink": "https://api.raporty.pse.pl/api/kse-load?page=2"},
        {"value": [{"v": 3}]},
    ]
    calls = []

    def fake_get(url, timeout=60.0):
        calls.append(url)
        return pages[len(calls) - 1]

    monkeypatch.setattr(api, "_get_json", fake_get)
    rows = api.fetch("kse-load", first=2)
    assert [row["v"] for row in rows] == [1, 2, 3]
    assert len(calls) == 2


def test_fetch_respects_max_rows(monkeypatch):
    pages = [
        {"value": [{"v": 1}, {"v": 2}, {"v": 3}], "nextLink": "https://api.raporty.pse.pl/api/kse-load?page=2"},
        {"value": [{"v": 4}]},
    ]
    calls = []

    def fake_get(url, timeout=60.0):
        calls.append(url)
        return pages[len(calls) - 1]

    monkeypatch.setattr(api, "_get_json", fake_get)
    rows = api.fetch("kse-load", first=3, max_rows=2)
    assert [row["v"] for row in rows] == [1, 2]


def test_client_error_is_not_retried(monkeypatch):
    attempts = []

    def fake_open(*args, **kwargs):
        attempts.append(1)
        raise urllib.error.HTTPError("http://x", 400, "bad", {}, None)

    monkeypatch.setattr(api.urllib.request, "urlopen", fake_open)
    with pytest.raises(api.PSEApiError):
        api.page("kse-load", where="nonsense")
    assert len(attempts) == 1


import urllib.error  # noqa: E402  (used by the HTTPError test above)
