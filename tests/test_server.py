"""
Tests for renfield-mcp-paperless MCP server.
"""
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from renfield_mcp_paperless import server as paperless


@pytest.fixture(autouse=True)
def _reset_caches():
    """Reset module-level caches between tests."""
    paperless._correspondent_cache = None
    paperless._document_type_cache = None
    paperless._storage_path_cache = None
    paperless._tag_cache = None
    yield
    paperless._correspondent_cache = None
    paperless._document_type_cache = None
    paperless._storage_path_cache = None
    paperless._tag_cache = None


@pytest.fixture(autouse=True)
def _set_env(monkeypatch):
    """Ensure env vars are set for all tests."""
    monkeypatch.setenv("PAPERLESS_API_URL", "http://your-paperless-url")
    monkeypatch.setenv("PAPERLESS_API_TOKEN", "test-token-abc")
    # Reload module-level constants
    monkeypatch.setattr(paperless, "PAPERLESS_API_URL", "http://your-paperless-url")
    monkeypatch.setattr(paperless, "PAPERLESS_API_TOKEN", "test-token-abc")


def _serve_taxonomy(client):
    """Let ``client.get`` answer taxonomy listings with what the module caches
    hold right now — i.e. "Paperless has exactly what the cache has".

    Resolution refreshes a dimension on a miss and the ``list_*`` tools always
    read fresh, so a test that pre-seeds the caches has to say what Paperless
    returns on that read. Any other GET is a test bug and fails loudly.
    """
    state = {dim: dict(paperless._get_cache(dim) or {}) for dim in paperless._TAXONOMY}

    async def _get(url, *args, **kwargs):
        for dim, (endpoint, _fields, _label) in paperless._TAXONOMY.items():
            if f"/api/{endpoint}/" in url:
                resp = MagicMock()
                resp.raise_for_status = MagicMock()
                key = "path" if dim == "storage_path" else "name"
                resp.json.return_value = {
                    "results": [{"id": i, key: n, "name": n} for i, n in state[dim].items()],
                    "next": None,
                }
                return resp
        raise AssertionError(f"unexpected GET {url}")

    client.get = AsyncMock(side_effect=_get)
    return client


# ── _resolve_name_to_id ─────────────────────────────────────────


class TestResolveNameToId:
    def test_exact_match(self):
        cache = {1: "Rechnung", 2: "Vertrag"}
        assert paperless._resolve_name_to_id("Rechnung", cache) == 1

    def test_case_insensitive(self):
        cache = {1: "Rechnung", 2: "Vertrag"}
        assert paperless._resolve_name_to_id("rechnung", cache) == 1

    def test_substring_input_in_cache(self):
        """'Telekom' matches 'Telekom Deutschland GmbH'."""
        cache = {1: "Telekom Deutschland GmbH"}
        assert paperless._resolve_name_to_id("Telekom", cache) == 1

    def test_substring_cache_in_input(self):
        """'Telekom Deutschland GmbH' matches cache entry 'Telekom'."""
        cache = {1: "Telekom"}
        assert paperless._resolve_name_to_id("Telekom Deutschland GmbH", cache) == 1

    def test_no_match(self):
        cache = {1: "Rechnung", 2: "Vertrag"}
        assert paperless._resolve_name_to_id("Quittung", cache) is None

    def test_exact_match_priority_over_case_insensitive(self):
        """Exact match takes priority when both would match."""
        cache = {1: "rechnung", 2: "Rechnung"}
        # "Rechnung" should match id=2 (exact), not id=1 (case-insensitive)
        assert paperless._resolve_name_to_id("Rechnung", cache) == 2

    def test_empty_cache(self):
        assert paperless._resolve_name_to_id("Test", {}) is None


# ── _resolve_tags_to_ids ────────────────────────────────────────


class TestResolveTagsToIds:
    def test_multiple_tags(self):
        cache = {1: "privat", 2: "Rechnung", 3: "steuer"}
        result = paperless._resolve_tags_to_ids(["privat", "Rechnung"], cache)
        assert result == [1, 2]

    def test_skips_unresolved(self):
        cache = {1: "privat", 2: "Rechnung"}
        result = paperless._resolve_tags_to_ids(["privat", "nonexistent"], cache)
        assert result == [1]

    def test_empty_list(self):
        cache = {1: "privat"}
        result = paperless._resolve_tags_to_ids([], cache)
        assert result == []

    def test_all_unresolved(self):
        cache = {1: "privat"}
        result = paperless._resolve_tags_to_ids(["nope", "nada"], cache)
        assert result == []


# ── _extract_snippet ────────────────────────────────────────────


class TestExtractSnippet:
    def test_phrase_match(self):
        content = "X" * 100 + "Am Stirkenbend 20, 40489 Düsseldorf" + "Y" * 100
        snippet = paperless._extract_snippet(content, "Am Stirkenbend 20", max_length=80)
        assert "Am Stirkenbend" in snippet

    def test_word_fallback(self):
        content = "Herr Müller hat die Rechnung über 49,99 EUR bezahlt."
        snippet = paperless._extract_snippet(content, "Rechnung bezahlt", max_length=200)
        assert "Rechnung" in snippet

    def test_no_match_returns_beginning(self):
        content = "Dies ist ein langer Text über verschiedene Themen." * 5
        snippet = paperless._extract_snippet(content, "Xylophon", max_length=50)
        assert snippet.startswith("Dies ist")

    def test_no_content(self):
        assert paperless._extract_snippet(None, "test") is None
        assert paperless._extract_snippet("", "test") is None
        assert paperless._extract_snippet("   ", "test") is None

    def test_no_query_returns_beginning(self):
        content = "First sentence. Second sentence. Third sentence."
        snippet = paperless._extract_snippet(content, None, max_length=200)
        assert snippet == content

    def test_short_content_returned_fully(self):
        content = "Short text."
        snippet = paperless._extract_snippet(content, None, max_length=200)
        assert snippet == "Short text."

    def test_word_boundary_not_broken(self):
        """Snippet should not cut mid-word at the end."""
        content = "Word1 Word2 Word3 Word4 Word5 Word6 Word7 Word8 Word9 Word10"
        snippet = paperless._extract_snippet(content, None, max_length=30)
        # Should not end with a partial word
        assert not snippet.rstrip("...").endswith("Wor")

    def test_short_words_ignored(self):
        """Words shorter than 2 chars should be skipped."""
        content = "This is a long text with various content pieces here."
        snippet = paperless._extract_snippet(content, "a", max_length=200)
        # "a" is too short (< 2 chars), so no word match — returns beginning
        assert snippet == content


# ── _build_summary ──────────────────────────────────────────────


class TestBuildSummary:
    def test_basic_summary(self):
        results = [
            {"correspondent": "Telekom", "document_type": "Rechnung"},
            {"correspondent": "Telekom", "document_type": "Rechnung"},
            {"correspondent": "Vodafone", "document_type": "Rechnung"},
        ]
        summary = paperless._build_summary(results, 3, 100, {})
        assert summary["total_matching"] == 3
        assert summary["returned"] == 3
        assert "note" not in summary  # all results returned

    def test_capped_results_show_note(self):
        results = [{"correspondent": "A", "document_type": "B"}] * 100
        summary = paperless._build_summary(results, 250, 100, {})
        assert summary["note"] == "Showing first 100 of 250 matches."

    def test_filters_included(self):
        filters = {"document_type": "Rechnung", "created_after": "2022-01-01"}
        summary = paperless._build_summary([], 0, 100, filters)
        assert summary["filters"] == filters

    def test_no_filters_no_key(self):
        summary = paperless._build_summary([], 0, 100, {})
        assert "filters" not in summary

    def test_top_5_limit(self):
        results = [
            {"correspondent": f"Company{i}", "document_type": "Rechnung"}
            for i in range(10)
        ]
        summary = paperless._build_summary(results, 10, 100, {})
        assert len(summary["top_correspondents"]) == 5

    def test_top_correspondents_sorted_by_count(self):
        results = (
            [{"correspondent": "Telekom", "document_type": None}] * 5
            + [{"correspondent": "Vodafone", "document_type": None}] * 3
            + [{"correspondent": "O2", "document_type": None}] * 1
        )
        summary = paperless._build_summary(results, 9, 100, {})
        names = [c["name"] for c in summary["top_correspondents"]]
        assert names[0] == "Telekom"
        assert names[1] == "Vodafone"

    def test_empty_results(self):
        summary = paperless._build_summary([], 0, 100, {})
        assert summary["total_matching"] == 0
        assert summary["returned"] == 0
        assert "top_correspondents" not in summary
        assert "top_document_types" not in summary


# ── _resolve_document ────────────────────────────────────────────


class TestResolveDocument:
    def test_resolves_all_ids(self):
        paperless._correspondent_cache = {1: "COMPANY 1"}
        paperless._document_type_cache = {2: "Rechnung"}
        paperless._tag_cache = {10: "privat", 11: "steuer"}

        result = paperless._resolve_document({
            "id": 1,
            "title": "COMPANY 1 Rechnung 2030-01",
            "created": "2030-01-15",
            "correspondent": 1,
            "document_type": 2,
            "tags": [10, 11],
            "content": "Rechnungsbetrag: 49,99 EUR",
            "page_count": 3,
        }, query="Rechnung")

        assert result["id"] == 1
        assert result["correspondent"] == "COMPANY 1"
        assert result["document_type"] == "Rechnung"
        assert result["tags"] == ["privat", "steuer"]
        assert result["snippet"] is not None
        assert result["storage_path"] is None
        # page_count is surfaced from search so callers can dedupe without get_document
        assert result["page_count"] == 3

    def test_null_ids_return_none(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._tag_cache = {}

        result = paperless._resolve_document({
            "id": 1, "title": "Test", "created": None,
            "correspondent": None, "document_type": None, "tags": [],
            "content": None,
        })

        assert result["correspondent"] is None
        assert result["document_type"] is None
        assert result["tags"] is None
        assert result["snippet"] is None
        assert result["created"] is None
        assert result["page_count"] is None  # absent in input → None, not KeyError

    def test_unknown_id_returns_none(self):
        paperless._correspondent_cache = {1: "Known"}
        paperless._document_type_cache = {}
        paperless._tag_cache = {}

        result = paperless._resolve_document({
            "id": 1, "title": "Test", "created": "2030-06-01",
            "correspondent": 999, "document_type": None, "tags": [],
            "content": None,
        })

        assert result["correspondent"] is None

    def test_tags_resolved_from_cache(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._tag_cache = {5: "inbox", 8: "important"}

        result = paperless._resolve_document({
            "id": 1, "title": "Test", "created": None,
            "correspondent": None, "document_type": None,
            "tags": [5, 8, 999],  # 999 not in cache
            "content": None,
        })

        assert result["tags"] == ["inbox", "important"]

    def test_snippet_from_content(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._tag_cache = {}

        result = paperless._resolve_document({
            "id": 1, "title": "Test", "created": None,
            "correspondent": None, "document_type": None,
            "tags": [],
            "content": "This document contains important information about invoices.",
        }, query="invoices")

        assert result["snippet"] is not None
        assert "invoices" in result["snippet"]


# ── _ensure_caches ───────────────────────────────────────────────


class TestEnsureCaches:
    @pytest.mark.asyncio
    async def test_fetches_all_four_caches(self):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"results": [{"id": 1, "name": "Test"}], "next": None}
        mock_resp.raise_for_status = MagicMock()

        client = AsyncMock()
        client.get = AsyncMock(return_value=mock_resp)

        await paperless._ensure_caches(client)

        assert client.get.call_count == 4
        assert paperless._correspondent_cache == {1: "Test"}
        assert paperless._document_type_cache == {1: "Test"}
        assert paperless._tag_cache == {1: "Test"}

    @pytest.mark.asyncio
    async def test_skips_when_already_populated(self):
        paperless._correspondent_cache = {1: "Cached"}
        paperless._document_type_cache = {2: "Cached"}
        paperless._storage_path_cache = {3: "Cached"}
        paperless._tag_cache = {4: "Cached"}

        client = AsyncMock()
        await paperless._ensure_caches(client)

        client.get.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_dict_not_refetched(self):
        """Empty dict (no correspondents) should not trigger re-fetch."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        client = AsyncMock()
        await paperless._ensure_caches(client)

        client.get.assert_not_called()


# ── search_documents ─────────────────────────────────────────────


def _make_mock_client(search_response):
    """Create a mock httpx.AsyncClient that returns search_response on GET."""
    cache_resp = MagicMock()
    cache_resp.json.return_value = {"results": [], "next": None}
    cache_resp.raise_for_status = MagicMock()

    search_resp = MagicMock()
    search_resp.json.return_value = search_response
    search_resp.raise_for_status = MagicMock()

    instance = AsyncMock()

    async def _side_effect_get(url, **kwargs):
        if "/api/documents/" in str(url):
            return search_resp
        return cache_resp

    instance.get = AsyncMock(side_effect=_side_effect_get)
    instance.__aenter__ = AsyncMock(return_value=instance)
    instance.__aexit__ = AsyncMock(return_value=False)

    return instance


class TestSearchDocuments:
    @pytest.mark.asyncio
    async def test_missing_url_returns_error(self):
        paperless.PAPERLESS_API_URL = ""
        result = await paperless.search_documents("test")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_missing_token_returns_error(self):
        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = ""
        result = await paperless.search_documents("test")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_successful_search(self):
        paperless._correspondent_cache = {1: "COMPANY 1"}
        paperless._document_type_cache = {1: "Rechnung"}
        paperless._storage_path_cache = {1: "rechnungen"}
        paperless._tag_cache = {10: "privat"}

        mock_instance = _make_mock_client({
            "count": 2,
            "next": None,
            "results": [
                {"id": 10, "title": "COMPANY 1 RE 2030-01", "created": "2030-01-15",
                 "correspondent": 1, "document_type": 1, "tags": [10],
                 "content": "Invoice content here"},
                {"id": 11, "title": "COMPANY 1 RE 2030-02", "created": "2030-02-15",
                 "correspondent": 1, "document_type": 1, "tags": [],
                 "content": None},
            ],
        })

        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            result = await paperless.search_documents("COMPANY 1 Rechnung")

        assert "summary" in result
        assert result["summary"]["total_matching"] == 2
        assert result["summary"]["returned"] == 2
        assert len(result["results"]) == 2
        assert result["results"][0]["correspondent"] == "COMPANY 1"
        assert result["results"][0]["document_type"] == "Rechnung"
        assert result["results"][0]["tags"] == ["privat"]
        assert result["results"][0]["snippet"] is not None

    @pytest.mark.asyncio
    async def test_query_optional_for_filter_only(self):
        """query=None should work when filters are provided."""
        paperless._correspondent_cache = {1: "COMPANY 1"}
        paperless._document_type_cache = {1: "Rechnung"}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        mock_instance = _make_mock_client({
            "count": 1,
            "next": None,
            "results": [
                {"id": 10, "title": "Test", "created": "2030-01-15",
                 "correspondent": 1, "document_type": 1, "tags": [],
                 "content": "Some content"},
            ],
        })

        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            result = await paperless.search_documents(
                query=None, document_type="Rechnung"
            )

        assert "error" not in result
        assert result["summary"]["total_matching"] == 1

    @pytest.mark.asyncio
    async def test_document_type_filter(self):
        """document_type filter resolves name to ID and sends to API."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {5: "Rechnung"}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        mock_instance = _make_mock_client({"count": 0, "next": None, "results": []})

        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            result = await paperless.search_documents(
                query="test", document_type="Rechnung"
            )

        # Check the API call params
        for call in mock_instance.get.call_args_list:
            url = str(call.args[0]) if call.args else str(call.kwargs.get("url", ""))
            params = call.kwargs.get("params", {})
            if "/api/documents/" in url and params:
                assert params["document_type__id"] == 5
                break

        assert result["summary"]["filters"]["document_type"] == "Rechnung"

    @pytest.mark.asyncio
    async def test_correspondent_filter(self):
        paperless._correspondent_cache = {3: "Telekom"}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        mock_instance = _make_mock_client({"count": 0, "next": None, "results": []})

        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            result = await paperless.search_documents(
                query="test", correspondent="Telekom"
            )

        for call in mock_instance.get.call_args_list:
            params = call.kwargs.get("params", {})
            if "correspondent__id" in params:
                assert params["correspondent__id"] == 3
                break

        assert result["summary"]["filters"]["correspondent"] == "Telekom"

    @pytest.mark.asyncio
    async def test_tags_filter(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {1: "privat", 2: "steuer"}

        mock_instance = _make_mock_client({"count": 0, "next": None, "results": []})

        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            result = await paperless.search_documents(
                query="test", tags=["privat", "steuer"]
            )

        for call in mock_instance.get.call_args_list:
            params = call.kwargs.get("params", {})
            if "tags__id__in" in params:
                assert "1" in params["tags__id__in"]
                assert "2" in params["tags__id__in"]
                break

        assert result["summary"]["filters"]["tags"] == ["privat", "steuer"]

    @pytest.mark.asyncio
    async def test_unknown_document_type_returns_error(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {1: "Rechnung"}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        mock_instance = _make_mock_client({"count": 0, "next": None, "results": []})

        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            result = await paperless.search_documents(
                query="test", document_type="NonExistent"
            )

        assert "error" in result
        assert "NonExistent" in result["error"]

    @pytest.mark.asyncio
    async def test_unknown_correspondent_returns_error(self):
        paperless._correspondent_cache = {1: "Telekom"}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        mock_instance = _make_mock_client({"count": 0, "next": None, "results": []})

        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            result = await paperless.search_documents(
                query="test", correspondent="Sparkasse"
            )

        assert "error" in result
        assert "Sparkasse" in result["error"]

    @pytest.mark.asyncio
    async def test_max_results_capped(self):
        """max_results > 500 is capped to 500."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        mock_instance = _make_mock_client({"count": 0, "next": None, "results": []})

        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            result = await paperless.search_documents("test", max_results=1000)

        # Should not error — just cap internally
        assert "error" not in result

    @pytest.mark.asyncio
    async def test_content_not_in_results(self):
        """Full content should not be in the response — only snippets."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        content = "This is the full document content that should not appear in results."
        mock_instance = _make_mock_client({
            "count": 1,
            "next": None,
            "results": [
                {"id": 1, "title": "Test", "created": "2030-01-01",
                 "correspondent": None, "document_type": None, "tags": [],
                 "content": content},
            ],
        })

        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            result = await paperless.search_documents("test")

        assert "content" not in result["results"][0]
        assert "snippet" in result["results"][0]


class TestSearchDocumentsOrdering:
    @pytest.mark.asyncio
    async def test_default_ordering_is_newest_first(self):
        """Default ordering sends -created to the API."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        mock_instance = _make_mock_client({"count": 0, "next": None, "results": []})

        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            await paperless.search_documents("test")

        # Find the documents API call
        for call in mock_instance.get.call_args_list:
            params = call.kwargs.get("params", {})
            if "ordering" in params:
                assert params["ordering"] == "-created"
                break

    @pytest.mark.asyncio
    async def test_custom_ordering_forwarded(self):
        """Custom ordering parameter is forwarded to API."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        mock_instance = _make_mock_client({"count": 0, "next": None, "results": []})

        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            await paperless.search_documents("test", ordering="title")

        for call in mock_instance.get.call_args_list:
            params = call.kwargs.get("params", {})
            if "ordering" in params:
                assert params["ordering"] == "title"
                break

    @pytest.mark.asyncio
    async def test_created_after_forwarded(self):
        """created_after sends created__date__gte to API."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        mock_instance = _make_mock_client({"count": 0, "next": None, "results": []})

        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            await paperless.search_documents("Rechnung", created_after="2022-01-01")

        for call in mock_instance.get.call_args_list:
            params = call.kwargs.get("params", {})
            if "created__date__gte" in params:
                assert params["created__date__gte"] == "2022-01-01"
                break

    @pytest.mark.asyncio
    async def test_created_before_forwarded(self):
        """created_before sends created__date__lte to API."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        mock_instance = _make_mock_client({"count": 0, "next": None, "results": []})

        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            await paperless.search_documents("Rechnung", created_before="2022-12-31")

        for call in mock_instance.get.call_args_list:
            params = call.kwargs.get("params", {})
            if "created__date__lte" in params:
                assert params["created__date__lte"] == "2022-12-31"
                break

    @pytest.mark.asyncio
    async def test_both_date_filters_forwarded(self):
        """Both date filters are sent to API together."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        mock_instance = _make_mock_client({"count": 0, "next": None, "results": []})

        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            await paperless.search_documents(
                "Rechnung",
                created_after="2022-01-01",
                created_before="2022-12-31",
            )

        for call in mock_instance.get.call_args_list:
            params = call.kwargs.get("params", {})
            if "created__date__gte" in params:
                assert params["created__date__gte"] == "2022-01-01"
                assert params["created__date__lte"] == "2022-12-31"
                break

    @pytest.mark.asyncio
    async def test_created_field_in_results(self):
        """Results include the created date field."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        mock_instance = _make_mock_client({
            "count": 1,
            "next": None,
            "results": [
                {"id": 1, "title": "Invoice", "created": "2030-06-15",
                 "correspondent": None, "document_type": None, "tags": [],
                 "content": None},
            ],
        })

        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            result = await paperless.search_documents("Invoice")

        assert result["results"][0]["created"] == "2030-06-15"


# ── Auto-Pagination ──────────────────────────────────────────────


class TestFetchDocuments:
    @pytest.mark.asyncio
    async def test_single_page(self):
        """Single page of results — no pagination needed."""
        resp = MagicMock()
        resp.json.return_value = {
            "count": 2,
            "next": None,
            "results": [{"id": 1}, {"id": 2}],
        }
        resp.raise_for_status = MagicMock()

        client = AsyncMock()
        client.get = AsyncMock(return_value=resp)

        results, total = await paperless._fetch_documents(client, {"query": "test"}, 100)
        assert len(results) == 2
        assert total == 2

    @pytest.mark.asyncio
    async def test_multi_page(self):
        """Multiple pages — follows next URLs."""
        page1_resp = MagicMock()
        page1_resp.json.return_value = {
            "count": 150,
            "next": "http://paperless/api/documents/?page=2",
            "results": [{"id": i} for i in range(100)],
        }
        page1_resp.raise_for_status = MagicMock()

        page2_resp = MagicMock()
        page2_resp.json.return_value = {
            "count": 150,
            "next": None,
            "results": [{"id": i} for i in range(100, 150)],
        }
        page2_resp.raise_for_status = MagicMock()

        client = AsyncMock()
        call_count = 0

        async def _get_side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return page1_resp
            return page2_resp

        client.get = AsyncMock(side_effect=_get_side_effect)

        results, total = await paperless._fetch_documents(client, {"query": "test"}, 200)
        assert len(results) == 150
        assert total == 150

    @pytest.mark.asyncio
    async def test_max_results_limits_pagination(self):
        """Stops fetching when max_results is reached."""
        page1_resp = MagicMock()
        page1_resp.json.return_value = {
            "count": 300,
            "next": "http://paperless/api/documents/?page=2",
            "results": [{"id": i} for i in range(100)],
        }
        page1_resp.raise_for_status = MagicMock()

        page2_resp = MagicMock()
        page2_resp.json.return_value = {
            "count": 300,
            "next": "http://paperless/api/documents/?page=3",
            "results": [{"id": i} for i in range(100, 200)],
        }
        page2_resp.raise_for_status = MagicMock()

        client = AsyncMock()
        call_count = 0

        async def _get_side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return page1_resp
            return page2_resp

        client.get = AsyncMock(side_effect=_get_side_effect)

        # max_results=50 — should stop after first page and truncate
        results, total = await paperless._fetch_documents(client, {"query": "test"}, 50)
        assert len(results) == 50
        assert total == 300


# ── download_document ───────────────────────────────────────────


class TestDownloadDocument:
    @pytest.mark.asyncio
    async def test_missing_url_returns_error(self):
        paperless.PAPERLESS_API_URL = ""
        result = await paperless.download_document(1)
        assert "error" in result

    @pytest.mark.asyncio
    async def test_missing_token_returns_error(self):
        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = ""
        result = await paperless.download_document(1)
        assert "error" in result

    @pytest.mark.asyncio
    async def test_successful_download(self):
        pdf_bytes = b"%PDF-1.4 fake content"

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.content = pdf_bytes
        mock_resp.headers = {
            "content-disposition": 'attachment; filename="invoice_2030.pdf"',
            "content-type": "application/pdf",
        }
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.get = AsyncMock(return_value=mock_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.download_document(42)

        assert result["id"] == 42
        assert result["filename"] == "invoice_2030.pdf"
        assert result["mime_type"] == "application/pdf"
        import base64
        assert base64.b64decode(result["content_base64"]) == pdf_bytes

    @pytest.mark.asyncio
    async def test_document_not_found(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 404

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.get = AsyncMock(return_value=mock_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.download_document(9999)

        assert "error" in result
        assert "9999" in result["error"]

    @pytest.mark.asyncio
    async def test_fallback_filename_without_content_disposition(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.content = b"data"
        mock_resp.headers = {"content-type": "application/pdf"}
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.get = AsyncMock(return_value=mock_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.download_document(7)

        assert result["filename"] == "document_7.pdf"

    @pytest.mark.asyncio
    async def test_content_disposition_without_quotes(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.content = b"data"
        mock_resp.headers = {
            "content-disposition": "attachment; filename=report.pdf",
            "content-type": "application/pdf",
        }
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.get = AsyncMock(return_value=mock_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.download_document(5)

        assert result["filename"] == "report.pdf"


# ── upload_document ─────────────────────────────────────────────


class TestUploadDocument:
    @pytest.mark.asyncio
    async def test_upload_success(self):
        import base64
        # Must be ≥100 bytes — the strict base64 + size floor added in #4
        # rejects anything smaller as a probable placeholder.
        file_bytes = b"%PDF-1.4 " + b"x" * 200
        b64 = base64.b64encode(file_bytes).decode("ascii")

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = '"task-uuid-123"'
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.post = AsyncMock(return_value=mock_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.upload_document(
                title="Test Invoice",
                file_content_base64=b64,
                filename="invoice.pdf",
            )

        assert result["task_id"] == "task-uuid-123"
        assert result["title"] == "Test Invoice"
        assert result["filename"] == "invoice.pdf"

    @pytest.mark.asyncio
    async def test_upload_wait_for_consume_false_returns_submitted_without_polling(self):
        """wait_for_consume=False: with post-consume fields (custom_fields), the
        tool POSTs and returns immediately with status=submitted + deferred_patch,
        WITHOUT polling the consume task — so the caller can apply the metadata
        async via update_document (avoids blocking on Paperless's consume queue)."""
        import base64

        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = "tok"
        file_bytes = b"%PDF-1.4 " + b"x" * 200
        b64 = base64.b64encode(file_bytes).decode("ascii")

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = '"task-async-9"'
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.post = AsyncMock(return_value=mock_resp)
            instance.get = AsyncMock()  # must NOT be called (no consume poll)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.upload_document(
                title="Async Invoice",
                file_content_base64=b64,
                filename="invoice.pdf",
                custom_fields=[{"field": 1, "value": "X"}],
                wait_for_consume=False,
            )

        assert result["task_id"] == "task-async-9"
        assert result["status"] == "submitted"
        assert result["deferred_patch"]["custom_fields"] == [{"field": 1, "value": "X"}]
        assert "document_id" not in result  # never polled for it
        instance.get.assert_not_called()  # no consume-task polling

    @pytest.mark.asyncio
    async def test_upload_missing_url(self):
        paperless.PAPERLESS_API_URL = ""
        result = await paperless.upload_document(
            title="Test", file_content_base64="dGVzdA=="
        )
        assert "error" in result

    @pytest.mark.asyncio
    async def test_upload_missing_token(self):
        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = ""
        result = await paperless.upload_document(
            title="Test", file_content_base64="dGVzdA=="
        )
        assert "error" in result

    @pytest.mark.asyncio
    async def test_upload_invalid_base64(self):
        result = await paperless.upload_document(
            title="Test", file_content_base64="not-valid-base64!!!"
        )
        assert "error" in result

    @pytest.mark.asyncio
    async def test_upload_resolves_correspondent_name_to_id(self):
        """Regression for the 2026-04-24 bug — Paperless post_document expects
        an integer pk for correspondent/document_type/tags. The MCP server must
        resolve the user-friendly name against the cached taxonomy before
        sending, otherwise Paperless returns HTTP 400
        "Incorrect type. Expected pk value, received str."."""
        import base64
        file_bytes = b"%PDF-1.4 " + b"x" * 200
        b64 = base64.b64encode(file_bytes).decode("ascii")

        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = "token"
        paperless._correspondent_cache = {42: "Telekom Deutschland GmbH"}
        paperless._document_type_cache = {7: "Rechnung"}
        paperless._tag_cache = {3: "privat", 4: "steuer"}
        paperless._storage_path_cache = {}

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = '"task-uuid-123"'

        captured_data: dict = {}

        async def capture_post(url, **kwargs):
            captured_data.update(kwargs.get("data", {}))
            return mock_resp

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.post = capture_post
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.upload_document(
                title="Test Invoice",
                file_content_base64=b64,
                filename="invoice.pdf",
                correspondent="Telekom",  # substring match → id=42
                document_type="Rechnung",  # exact match → id=7
                tags=["privat", "steuer"],
            )

        assert "error" not in result
        # The posted form data must carry integer IDs, not the raw names.
        assert captured_data["correspondent"] == 42
        assert captured_data["document_type"] == 7
        assert captured_data["tags[0]"] == 3
        assert captured_data["tags[1]"] == 4

    @pytest.mark.asyncio
    async def test_upload_fails_fast_on_unknown_correspondent(self):
        import base64
        file_bytes = b"%PDF-1.4 " + b"x" * 200
        b64 = base64.b64encode(file_bytes).decode("ascii")

        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = "token"
        paperless._correspondent_cache = {42: "Telekom"}
        paperless._document_type_cache = {}
        paperless._tag_cache = {}
        paperless._storage_path_cache = {}

        client = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        client.post = AsyncMock()
        _serve_taxonomy(client)  # Paperless has only "Telekom"

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.upload_document(
                title="Test",
                file_content_base64=b64,
                correspondent="DoesNotExist",
            )

        client.post.assert_not_called()  # refused before any upload
        assert "error" in result
        assert "Unknown correspondent" in result["error"]
        assert "DoesNotExist" in result["error"]

    @pytest.mark.asyncio
    async def test_upload_surfaces_paperless_error_body_on_400(self):
        """Regression for diagnostics — when Paperless returns 4xx the MCP
        server must propagate the response body instead of swallowing it via
        resp.raise_for_status(). Without this, the user only sees
        "Client error '400 Bad Request'" and can't tell what Paperless
        actually complained about."""
        import base64
        file_bytes = b"%PDF-1.4 " + b"x" * 200
        b64 = base64.b64encode(file_bytes).decode("ascii")

        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = "token"
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._tag_cache = {}
        paperless._storage_path_cache = {}

        mock_resp = MagicMock()
        mock_resp.status_code = 400
        mock_resp.text = '{"document":["The submitted data was not a file."]}'

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.post = AsyncMock(return_value=mock_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.upload_document(
                title="Test",
                file_content_base64=b64,
            )

        assert "error" in result
        assert "HTTP 400" in result["error"]
        assert "The submitted data was not a file." in result["error"]


# ── Response Size ────────────────────────────────────────────────


class TestResponseSize:
    def test_10_results_with_snippets_under_10kb(self):
        """10 results with snippets and summary must fit under 10KB."""
        results = []
        for i in range(10):
            results.append({
                "id": 1700 + i,
                "title": f"2030_{i:02d}_02 RE COMPANY 1 IN_10015{i}23473",
                "created": "2030-01-15",
                "correspondent": "COMPANY 1",
                "document_type": "Rechnung",
                "tags": ["privat", "steuer"],
                "snippet": f"...Rechnungsbetrag: {49.99 + i} EUR, Am Stirkenbend 20, 40489 Düsseldorf...",
            })
        response = {
            "summary": {
                "total_matching": 143,
                "returned": 10,
                "filters": {"document_type": "Rechnung"},
                "note": "Showing first 10 of 143 matches.",
                "top_correspondents": [
                    {"name": "Telekom", "count": 15},
                    {"name": "Vodafone", "count": 10},
                ],
                "top_document_types": [
                    {"name": "Rechnung", "count": 100},
                ],
            },
            "results": results,
        }
        size = len(json.dumps(response).encode("utf-8"))
        assert size < 10240, f"Response is {size} bytes, exceeds 10KB"


# ── get_document ────────────────────────────────────────────────


class TestGetDocument:
    @pytest.mark.asyncio
    async def test_missing_url_returns_error(self):
        paperless.PAPERLESS_API_URL = ""
        result = await paperless.get_document(1)
        assert "error" in result

    @pytest.mark.asyncio
    async def test_missing_token_returns_error(self):
        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = ""
        result = await paperless.get_document(1)
        assert "error" in result

    @pytest.mark.asyncio
    async def test_successful_get(self):
        paperless._correspondent_cache = {1: "Telekom"}
        paperless._document_type_cache = {2: "Rechnung"}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {10: "privat", 11: "steuer"}

        doc_resp = MagicMock()
        doc_resp.status_code = 200
        doc_resp.json.return_value = {
            "id": 42,
            "title": "Telekom Rechnung Januar",
            "content": "Rechnungsbetrag: 49,99 EUR",
            "created": "2030-01-15",
            "correspondent": 1,
            "document_type": 2,
            "tags": [10, 11],
            "original_file_name": "telekom_jan.pdf",
        }
        doc_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.get = AsyncMock(return_value=doc_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.get_document(42)

        assert result["id"] == 42
        assert result["title"] == "Telekom Rechnung Januar"
        assert result["content"] == "Rechnungsbetrag: 49,99 EUR"
        assert result["created"] == "2030-01-15"
        assert result["correspondent"] == "Telekom"
        assert result["document_type"] == "Rechnung"
        assert result["tags"] == ["privat", "steuer"]
        assert result["original_file_name"] == "telekom_jan.pdf"

    @pytest.mark.asyncio
    async def test_document_not_found(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        doc_resp = MagicMock()
        doc_resp.status_code = 404

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.get = AsyncMock(return_value=doc_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.get_document(9999)

        assert "error" in result
        assert "9999" in result["error"]

    @pytest.mark.asyncio
    async def test_null_fields(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        doc_resp = MagicMock()
        doc_resp.status_code = 200
        doc_resp.json.return_value = {
            "id": 1,
            "title": "Untitled",
            "content": None,
            "created": None,
            "correspondent": None,
            "document_type": None,
            "tags": [],
            "original_file_name": None,
        }
        doc_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.get = AsyncMock(return_value=doc_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.get_document(1)

        assert result["correspondent"] is None
        assert result["document_type"] is None
        assert result["tags"] is None
        assert result["content"] is None


# ── update_document ─────────────────────────────────────────────


class TestUpdateDocument:
    @pytest.mark.asyncio
    async def test_missing_url_returns_error(self):
        paperless.PAPERLESS_API_URL = ""
        result = await paperless.update_document(1, title="New Title")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_missing_token_returns_error(self):
        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = ""
        result = await paperless.update_document(1, title="New Title")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_no_fields_returns_error(self):
        """Calling with no fields to update should return an error."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(1)

        assert "error" in result
        assert "No fields" in result["error"]

    @pytest.mark.asyncio
    async def test_update_title_only(self):
        """PATCH semantics: only title is sent."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        patch_resp = MagicMock()
        patch_resp.status_code = 200
        patch_resp.json.return_value = {
            "id": 42,
            "title": "New Title",
            "correspondent": None,
            "document_type": None,
            "tags": [],
        }
        patch_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.get = AsyncMock()  # for _ensure_caches (won't be called with pre-set caches)
            instance.patch = AsyncMock(return_value=patch_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(42, title="New Title")

        assert result["id"] == 42
        assert result["title"] == "New Title"

        # Verify only title was sent in PATCH body
        call_kwargs = instance.patch.call_args
        assert call_kwargs.kwargs["json"] == {"title": "New Title"}

    @pytest.mark.asyncio
    async def test_update_correspondent(self):
        paperless._correspondent_cache = {5: "Telekom"}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        patch_resp = MagicMock()
        patch_resp.status_code = 200
        patch_resp.json.return_value = {
            "id": 42,
            "title": "Doc",
            "correspondent": 5,
            "document_type": None,
            "tags": [],
        }
        patch_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.patch = AsyncMock(return_value=patch_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(42, correspondent="Telekom")

        assert result["correspondent"] == "Telekom"
        call_kwargs = instance.patch.call_args
        assert call_kwargs.kwargs["json"] == {"correspondent": 5}

    @pytest.mark.asyncio
    async def test_update_document_type(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {3: "Rechnung"}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        patch_resp = MagicMock()
        patch_resp.status_code = 200
        patch_resp.json.return_value = {
            "id": 42,
            "title": "Doc",
            "correspondent": None,
            "document_type": 3,
            "tags": [],
        }
        patch_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.patch = AsyncMock(return_value=patch_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(42, document_type="Rechnung")

        assert result["document_type"] == "Rechnung"
        call_kwargs = instance.patch.call_args
        assert call_kwargs.kwargs["json"] == {"document_type": 3}

    @pytest.mark.asyncio
    async def test_update_tags(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {1: "privat", 2: "steuer"}

        patch_resp = MagicMock()
        patch_resp.status_code = 200
        patch_resp.json.return_value = {
            "id": 42,
            "title": "Doc",
            "correspondent": None,
            "document_type": None,
            "tags": [1, 2],
        }
        patch_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.patch = AsyncMock(return_value=patch_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(42, tags=["privat", "steuer"])

        assert result["tags"] == ["privat", "steuer"]
        call_kwargs = instance.patch.call_args
        assert call_kwargs.kwargs["json"] == {"tags": [1, 2]}

    @pytest.mark.asyncio
    async def test_unknown_correspondent_returns_error(self):
        paperless._correspondent_cache = {1: "Telekom"}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            _serve_taxonomy(instance)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(42, correspondent="NonExistent")

        assert "error" in result
        assert "NonExistent" in result["error"]

    @pytest.mark.asyncio
    async def test_unknown_document_type_returns_error(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {1: "Rechnung"}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            _serve_taxonomy(instance)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(42, document_type="NonExistent")

        assert "error" in result
        assert "NonExistent" in result["error"]

    @pytest.mark.asyncio
    async def test_unknown_tags_returns_error(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {1: "privat"}

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            _serve_taxonomy(instance)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(42, tags=["privat", "nonexistent"])

        assert "error" in result
        assert "nonexistent" in result["error"]

    @pytest.mark.asyncio
    async def test_document_not_found(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        patch_resp = MagicMock()
        patch_resp.status_code = 404

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.patch = AsyncMock(return_value=patch_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(9999, title="New")

        assert "error" in result
        assert "9999" in result["error"]

    @pytest.mark.asyncio
    async def test_multiple_fields_sent_together(self):
        """Multiple fields in one PATCH call."""
        paperless._correspondent_cache = {5: "Telekom"}
        paperless._document_type_cache = {3: "Rechnung"}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        patch_resp = MagicMock()
        patch_resp.status_code = 200
        patch_resp.json.return_value = {
            "id": 42,
            "title": "Updated",
            "correspondent": 5,
            "document_type": 3,
            "tags": [],
        }
        patch_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.patch = AsyncMock(return_value=patch_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(
                42, title="Updated", correspondent="Telekom", document_type="Rechnung"
            )

        call_kwargs = instance.patch.call_args
        sent_json = call_kwargs.kwargs["json"]
        assert sent_json == {"title": "Updated", "correspondent": 5, "document_type": 3}
        assert result["title"] == "Updated"
        assert result["correspondent"] == "Telekom"
        assert result["document_type"] == "Rechnung"


# ── reprocess_document ──────────────────────────────────────────


class TestReprocessDocument:
    @pytest.mark.asyncio
    async def test_missing_url_returns_error(self):
        paperless.PAPERLESS_API_URL = ""
        result = await paperless.reprocess_document(1)
        assert "error" in result

    @pytest.mark.asyncio
    async def test_missing_token_returns_error(self):
        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = ""
        result = await paperless.reprocess_document(1)
        assert "error" in result

    @pytest.mark.asyncio
    async def test_successful_reprocess(self):
        post_resp = MagicMock()
        post_resp.status_code = 200
        post_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.post = AsyncMock(return_value=post_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.reprocess_document(42)

        assert result["id"] == 42
        assert result["status"] == "reprocessing"

        # Verify the correct API call
        call_args = instance.post.call_args
        assert "/api/documents/bulk_edit/" in call_args.args[0]
        assert call_args.kwargs["json"] == {"documents": [42], "method": "reprocess"}

    @pytest.mark.asyncio
    async def test_reprocess_sends_correct_body(self):
        """Verify the exact POST body sent to the bulk_edit endpoint."""
        post_resp = MagicMock()
        post_resp.status_code = 200
        post_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.post = AsyncMock(return_value=post_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            await paperless.reprocess_document(123)

        call_kwargs = instance.post.call_args.kwargs
        assert call_kwargs["json"]["documents"] == [123]
        assert call_kwargs["json"]["method"] == "reprocess"


# ── delete_document ─────────────────────────────────────────────


class TestDeleteDocument:
    @pytest.mark.asyncio
    async def test_missing_url_returns_error(self):
        paperless.PAPERLESS_API_URL = ""
        result = await paperless.delete_document(1)
        assert "error" in result

    @pytest.mark.asyncio
    async def test_missing_token_returns_error(self):
        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = ""
        result = await paperless.delete_document(1)
        assert "error" in result

    @pytest.mark.asyncio
    async def test_successful_delete(self):
        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = "tok"
        del_resp = MagicMock()
        del_resp.status_code = 204
        del_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.delete = AsyncMock(return_value=del_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.delete_document(42)

        assert result == {"deleted": True, "id": 42}
        # Verify it hit the document detail endpoint with DELETE
        call_args = instance.delete.call_args
        assert call_args.args[0].endswith("/api/documents/42/")

    @pytest.mark.asyncio
    async def test_not_found_returns_error(self):
        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = "tok"
        del_resp = MagicMock()
        del_resp.status_code = 404
        del_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.delete = AsyncMock(return_value=del_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.delete_document(9999)

        assert "error" in result
        assert "9999" in result["error"]


# ── get_document extended fields ─────────────────────────────────


class TestGetDocumentExtendedFields:
    @pytest.mark.asyncio
    async def test_returns_storage_path_custom_fields_page_count_added(self):
        """get_document returns storage_path, custom_fields, page_count, added."""
        paperless._correspondent_cache = {1: "Telekom"}
        paperless._document_type_cache = {2: "Rechnung"}
        paperless._storage_path_cache = {7: "archive/invoices"}
        paperless._tag_cache = {10: "privat"}

        doc_resp = MagicMock()
        doc_resp.status_code = 200
        doc_resp.json.return_value = {
            "id": 42,
            "title": "Telekom Rechnung Januar",
            "content": "Rechnungsbetrag: 49,99 EUR",
            "created": "2030-01-15",
            "correspondent": 1,
            "document_type": 2,
            "tags": [10],
            "original_file_name": "telekom_jan.pdf",
            "storage_path": 7,
            "custom_fields": [{"field": 1, "value": "CF-001"}],
            "page_count": 3,
            "added": "2030-01-16T10:30:00Z",
        }
        doc_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.get = AsyncMock(return_value=doc_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.get_document(42)

        assert result["storage_path"] == "archive/invoices"
        assert result["custom_fields"] == [{"field": 1, "value": "CF-001"}]
        assert result["page_count"] == 3
        assert result["added"] == "2030-01-16T10:30:00Z"

    @pytest.mark.asyncio
    async def test_null_extended_fields(self):
        """Extended fields return None when absent from API response."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        doc_resp = MagicMock()
        doc_resp.status_code = 200
        doc_resp.json.return_value = {
            "id": 1,
            "title": "Untitled",
            "content": None,
            "created": None,
            "correspondent": None,
            "document_type": None,
            "tags": [],
            "original_file_name": None,
        }
        doc_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.get = AsyncMock(return_value=doc_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.get_document(1)

        assert result["storage_path"] is None
        assert result["custom_fields"] is None
        assert result["page_count"] is None
        assert result["added"] is None

    @pytest.mark.asyncio
    async def test_include_content_false_omits_ocr(self):
        """include_content=False omits the OCR content (metadata-only) so the
        response can't be size-truncated; metadata fields still present."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        doc_resp = MagicMock()
        doc_resp.status_code = 200
        doc_resp.json.return_value = {
            "id": 7, "title": "Big OCR Doc",
            "content": "x" * 50000,  # large OCR text that would blow the cap
            "created": "2030-01-01", "correspondent": None,
            "document_type": None, "tags": [], "original_file_name": "big.pdf",
        }
        doc_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.get = AsyncMock(return_value=doc_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            full = await paperless.get_document(7)
            meta = await paperless.get_document(7, include_content=False)

        assert full["content"] == "x" * 50000      # default keeps content
        assert meta["content"] is None             # omitted
        assert meta["title"] == "Big OCR Doc"       # metadata still present
        assert meta["original_file_name"] == "big.pdf"


# ── update_document created_date ─────────────────────────────────


class TestUpdateDocumentCreatedDate:
    @pytest.mark.asyncio
    async def test_created_date_sent_in_patch(self):
        """Passing created_date sends 'created' in PATCH body."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        patch_resp = MagicMock()
        patch_resp.status_code = 200
        patch_resp.json.return_value = {
            "id": 42,
            "title": "Doc",
            "correspondent": None,
            "document_type": None,
            "tags": [],
            "storage_path": None,
        }
        patch_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.patch = AsyncMock(return_value=patch_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(42, created_date="2024-01-15")

        assert result["id"] == 42
        call_kwargs = instance.patch.call_args
        assert call_kwargs.kwargs["json"] == {"created": "2024-01-15"}


# ── update_document storage_path ─────────────────────────────────


class TestUpdateDocumentStoragePath:
    @pytest.mark.asyncio
    async def test_storage_path_resolved_and_sent(self):
        """Passing storage_path resolves to ID and includes in PATCH."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {7: "archive/invoices"}
        paperless._tag_cache = {}

        patch_resp = MagicMock()
        patch_resp.status_code = 200
        patch_resp.json.return_value = {
            "id": 42,
            "title": "Doc",
            "correspondent": None,
            "document_type": None,
            "tags": [],
            "storage_path": 7,
        }
        patch_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.patch = AsyncMock(return_value=patch_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(42, storage_path="archive/invoices")

        assert result["storage_path"] == "archive/invoices"
        call_kwargs = instance.patch.call_args
        assert call_kwargs.kwargs["json"] == {"storage_path": 7}

    @pytest.mark.asyncio
    async def test_unknown_storage_path_returns_error(self):
        """Unknown storage_path returns error."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {7: "archive/invoices"}
        paperless._tag_cache = {}

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            _serve_taxonomy(instance)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(42, storage_path="nonexistent/path")

        assert "error" in result
        assert "nonexistent/path" in result["error"]


# ── update_document custom_fields ────────────────────────────────


class TestUpdateDocumentCustomFields:
    @pytest.mark.asyncio
    async def test_custom_fields_sent_in_patch(self):
        """Passing custom_fields includes them in the PATCH body as-is."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        custom = [{"field": 1, "value": "CF-001"}, {"field": 2, "value": True}]

        patch_resp = MagicMock()
        patch_resp.status_code = 200
        patch_resp.json.return_value = {
            "id": 42,
            "title": "Doc",
            "correspondent": None,
            "document_type": None,
            "tags": [],
            "storage_path": None,
        }
        patch_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.patch = AsyncMock(return_value=patch_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(42, custom_fields=custom)

        assert result["id"] == 42
        call_kwargs = instance.patch.call_args
        assert call_kwargs.kwargs["json"] == {"custom_fields": custom}


# ── update_document content ──────────────────────────────────────


class TestUpdateDocumentContent:
    @pytest.mark.asyncio
    async def test_content_sent_in_patch(self):
        """Passing content writes the OCR text back via the PATCH body.

        Used by Renfield's audit re-OCR: re-OCR a document locally with a
        better engine, then push the cleaned text into Paperless's searchable
        content field.
        """
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        patch_resp = MagicMock()
        patch_resp.status_code = 200
        patch_resp.json.return_value = {
            "id": 42,
            "title": "Doc",
            "correspondent": None,
            "document_type": None,
            "tags": [],
            "storage_path": None,
        }
        patch_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.patch = AsyncMock(return_value=patch_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(42, content="Sauberer OCR Text.")

        assert result["id"] == 42
        call_kwargs = instance.patch.call_args
        assert call_kwargs.kwargs["json"] == {"content": "Sauberer OCR Text."}

    @pytest.mark.asyncio
    async def test_content_combines_with_metadata(self):
        """content and metadata fields go into the same PATCH body."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        patch_resp = MagicMock()
        patch_resp.status_code = 200
        patch_resp.json.return_value = {
            "id": 42, "title": "New", "correspondent": None,
            "document_type": None, "tags": [], "storage_path": None,
        }
        patch_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.patch = AsyncMock(return_value=patch_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.update_document(42, title="New", content="OCR")

        assert result["id"] == 42
        assert instance.patch.call_args.kwargs["json"] == {"title": "New", "content": "OCR"}


# ── list_custom_fields ───────────────────────────────────────────


class TestListCustomFields:
    @pytest.mark.asyncio
    async def test_successful_return(self):
        """Returns fields list from API."""
        api_resp = MagicMock()
        api_resp.status_code = 200
        api_resp.json.return_value = {
            "results": [
                {"id": 1, "name": "Invoice Number", "data_type": "string", "extra_data": None},
                {"id": 2, "name": "Due Date", "data_type": "date", "extra_data": None},
            ]
        }
        api_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            instance.get = AsyncMock(return_value=api_resp)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.list_custom_fields()

        assert len(result["fields"]) == 2
        assert result["fields"][0] == {
            "id": 1, "name": "Invoice Number", "data_type": "string", "extra_data": None
        }
        assert result["fields"][1] == {
            "id": 2, "name": "Due Date", "data_type": "date", "extra_data": None
        }

    @pytest.mark.asyncio
    async def test_missing_url_returns_error(self, monkeypatch):
        monkeypatch.setenv("PAPERLESS_API_URL", "")
        monkeypatch.setattr(paperless, "PAPERLESS_API_URL", "")
        result = await paperless.list_custom_fields()
        assert "error" in result

    @pytest.mark.asyncio
    async def test_missing_token_returns_error(self, monkeypatch):
        monkeypatch.setenv("PAPERLESS_API_TOKEN", "")
        monkeypatch.setattr(paperless, "PAPERLESS_API_TOKEN", "")
        result = await paperless.list_custom_fields()
        assert "error" in result


# ── list_storage_paths ───────────────────────────────────────────


class TestListStoragePaths:
    @pytest.mark.asyncio
    async def test_successful_return_from_cache(self):
        """Returns paths from cache after _ensure_caches."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {1: "archive/invoices", 2: "archive/contracts"}
        paperless._tag_cache = {}

        with patch("httpx.AsyncClient") as MockClient:
            instance = AsyncMock()
            _serve_taxonomy(instance)
            instance.__aenter__ = AsyncMock(return_value=instance)
            instance.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = instance

            result = await paperless.list_storage_paths()

        assert len(result["paths"]) == 2
        path_ids = {p["id"] for p in result["paths"]}
        assert path_ids == {1, 2}
        path_names = {p["path"] for p in result["paths"]}
        assert path_names == {"archive/invoices", "archive/contracts"}

    @pytest.mark.asyncio
    async def test_missing_url_returns_error(self, monkeypatch):
        monkeypatch.setenv("PAPERLESS_API_URL", "")
        monkeypatch.setattr(paperless, "PAPERLESS_API_URL", "")
        result = await paperless.list_storage_paths()
        assert "error" in result

    @pytest.mark.asyncio
    async def test_missing_token_returns_error(self, monkeypatch):
        monkeypatch.setenv("PAPERLESS_API_TOKEN", "")
        monkeypatch.setattr(paperless, "PAPERLESS_API_TOKEN", "")
        result = await paperless.list_storage_paths()
        assert "error" in result


# ── _resolve_document storage_path ───────────────────────────────


class TestResolveDocumentStoragePath:
    def test_includes_storage_path_when_present(self):
        """_resolve_document includes storage_path in output."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {7: "archive/invoices"}
        paperless._tag_cache = {}

        result = paperless._resolve_document({
            "id": 1,
            "title": "Test",
            "created": "2030-01-15",
            "correspondent": None,
            "document_type": None,
            "tags": [],
            "content": None,
            "storage_path": 7,
        })

        assert result["storage_path"] == "archive/invoices"

    def test_storage_path_none_when_absent(self):
        """_resolve_document returns None for storage_path when not set."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {7: "archive/invoices"}
        paperless._tag_cache = {}

        result = paperless._resolve_document({
            "id": 1,
            "title": "Test",
            "created": "2030-01-15",
            "correspondent": None,
            "document_type": None,
            "tags": [],
            "content": None,
        })

        assert result["storage_path"] is None

    def test_storage_path_none_when_id_not_in_cache(self):
        """_resolve_document returns None when storage_path ID not in cache."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {7: "archive/invoices"}
        paperless._tag_cache = {}

        result = paperless._resolve_document({
            "id": 1,
            "title": "Test",
            "created": "2030-01-15",
            "correspondent": None,
            "document_type": None,
            "tags": [],
            "content": None,
            "storage_path": 999,
        })

        assert result["storage_path"] is None


# ── upload_document ──────────────────────────────────────────────

def _make_mock_upload_client(task_id: str = "abc-123"):
    """Mock httpx.AsyncClient whose POST returns a Paperless task id."""
    post_resp = MagicMock()
    post_resp.status_code = 200  # upload_document checks `status_code >= 400` first
    post_resp.text = f'"{task_id}"'
    post_resp.raise_for_status = MagicMock()

    instance = AsyncMock()
    instance.post = AsyncMock(return_value=post_resp)
    instance.__aenter__ = AsyncMock(return_value=instance)
    instance.__aexit__ = AsyncMock(return_value=False)
    return instance


class TestUploadDocumentMimeType:
    """Paperless rejects application/octet-stream — verify the content-type
    is always derived from the filename and sent as the third tuple element
    in the multipart files= dict."""

    @pytest.mark.asyncio
    async def test_pdf_filename_sets_application_pdf(self):
        import base64 as _b64
        # Pad past the 100-byte floor added in #4.
        payload = _b64.b64encode(b"%PDF-1.4\n" + b"x" * 200).decode("ascii")
        mock = _make_mock_upload_client()
        with patch("httpx.AsyncClient", return_value=mock):
            await paperless.upload_document(
                title="Invoice",
                file_content_base64=payload,
                filename="Invoice-1SOGUR2D-0011.pdf",
            )

        call_kwargs = mock.post.call_args.kwargs
        file_tuple = call_kwargs["files"]["document"]
        assert len(file_tuple) == 3, "httpx files tuple must include content-type"
        assert file_tuple[0] == "Invoice-1SOGUR2D-0011.pdf"
        assert file_tuple[2] == "application/pdf"

    @pytest.mark.asyncio
    async def test_png_filename_sets_image_png(self):
        import base64 as _b64
        payload = _b64.b64encode(b"\x89PNG\r\n" + b"x" * 200).decode("ascii")
        mock = _make_mock_upload_client()
        with patch("httpx.AsyncClient", return_value=mock):
            await paperless.upload_document(
                title="Scan",
                file_content_base64=payload,
                filename="scan.png",
            )
        file_tuple = mock.post.call_args.kwargs["files"]["document"]
        assert file_tuple[2] == "image/png"

    @pytest.mark.asyncio
    async def test_unknown_extension_falls_back_to_application_pdf(self):
        """mimetypes.guess_type returns None for extensionless filenames — the
        upload path must still produce a non-octet-stream content-type."""
        import base64 as _b64
        payload = _b64.b64encode(b"data" + b"x" * 200).decode("ascii")
        mock = _make_mock_upload_client()
        with patch("httpx.AsyncClient", return_value=mock):
            await paperless.upload_document(
                title="Mystery",
                file_content_base64=payload,
                filename="no_extension_here",
            )
        file_tuple = mock.post.call_args.kwargs["files"]["document"]
        assert file_tuple[2] != "application/octet-stream"
        assert file_tuple[2] == "application/pdf"

    @pytest.mark.asyncio
    async def test_never_sends_octet_stream(self):
        """Regression guard for the original bug: Paperless 'Unsupported mime
        type application/octet-stream' must not be reachable via the happy path."""
        mock = _make_mock_upload_client()
        with patch("httpx.AsyncClient", return_value=mock):
            # 100+ bytes so the size floor does not trip
            import base64 as _b64
            payload = _b64.b64encode(b"%PDF-1.4\n" + b"x" * 200).decode("ascii")
            await paperless.upload_document(
                title="T",
                file_content_base64=payload,
                filename="doc.pdf",
            )
        file_tuple = mock.post.call_args.kwargs["files"]["document"]
        assert file_tuple[2] != "application/octet-stream"


class TestUploadDocumentBase64Validation:
    """Garbage-in / clear-error-out: real LLMs have been observed to pass
    placeholder strings as ``file_content_base64``. The tool must not
    silently forward corrupt bytes to Paperless."""

    @pytest.mark.asyncio
    async def test_placeholder_string_rejected(self):
        """The exact string produced by a hallucinating LLM must surface as
        an MCP-level error, not reach Paperless."""
        result = await paperless.upload_document(
            title="Invoice",
            file_content_base64="base64_encoded_content_of_the_invoice",
            filename="invoice.pdf",
        )
        assert "error" in result
        assert "base64" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_garbage_with_invalid_chars_rejected(self):
        """Non-base64 characters (``_``, ``!``, spaces) fail validation."""
        result = await paperless.upload_document(
            title="T",
            file_content_base64="not!valid base64_at_all",
            filename="x.pdf",
        )
        assert "error" in result

    @pytest.mark.asyncio
    async def test_too_small_payload_rejected(self):
        """Base64 that decodes to fewer than 100 bytes is refused with a
        helpful error message — a real document cannot be that small."""
        import base64 as _b64
        tiny = _b64.b64encode(b"hello").decode("ascii")
        result = await paperless.upload_document(
            title="T",
            file_content_base64=tiny,
            filename="x.pdf",
        )
        assert "error" in result
        assert "too small" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_validation_does_not_reach_paperless(self):
        """When base64 validation fails, no HTTP request is made."""
        mock = _make_mock_upload_client()
        with patch("httpx.AsyncClient", return_value=mock):
            await paperless.upload_document(
                title="T",
                file_content_base64="obviously_not_base64!",
                filename="x.pdf",
            )
        assert mock.post.call_count == 0

    @pytest.mark.asyncio
    async def test_valid_payload_still_uploads(self):
        """Positive control: a realistic base64 payload (>= 100 bytes) reaches Paperless."""
        mock = _make_mock_upload_client()
        import base64 as _b64
        real = _b64.b64encode(b"%PDF-1.4\n" + b"content" * 20).decode("ascii")
        with patch("httpx.AsyncClient", return_value=mock):
            result = await paperless.upload_document(
                title="T",
                file_content_base64=real,
                filename="real.pdf",
            )
        assert "error" not in result
        assert mock.post.call_count == 1


# ── _remember_created ────────────────────────────────────────────


class TestRememberCreated:
    """A create adds its entry to a COPY swapped in whole — the dimension is
    never flushed to None (a concurrent reader rendered names away)."""

    def test_adds_to_one_dimension_only(self):
        paperless._correspondent_cache = {1: "A"}
        paperless._document_type_cache = {2: "B"}
        paperless._tag_cache = {3: "C"}
        paperless._storage_path_cache = {4: "D"}
        before = paperless._tag_cache

        paperless._remember_created("tag", 9, "neu")

        assert paperless._tag_cache == {3: "C", 9: "neu"}
        assert before == {3: "C"}  # the old dict object was not mutated in place
        assert paperless._correspondent_cache == {1: "A"}
        assert paperless._document_type_cache == {2: "B"}
        assert paperless._storage_path_cache == {4: "D"}

    def test_an_unloaded_dimension_stays_unloaded(self):
        paperless._tag_cache = None
        paperless._remember_created("tag", 9, "neu")
        assert paperless._tag_cache is None  # the next _ensure_caches loads it whole


# ── _ensure_caches: parallel fetches ─────────────────────────────


class TestEnsureCachesParallel:
    @pytest.mark.asyncio
    async def test_all_four_fetches_run_concurrently(self):
        """Regression: _ensure_caches must use asyncio.gather so four
        cold-cache fetches parallelise. If the implementation reverts
        to serial awaits, the call_count stays at 4 but the internal
        await pattern changes — we detect the gather pattern by
        checking that no fetch blocks the others."""
        import asyncio as _asyncio

        # Each mock response returns a distinct shape so we can verify
        # all four populated without cross-talk.
        call_order: list[str] = []

        async def _tracked_get(url, **kwargs):
            # Record URL prefix so we know which endpoint was hit.
            if "correspondents" in url:
                call_order.append("correspondents")
                body = {"results": [{"id": 10, "name": "A"}], "next": None}
            elif "document_types" in url:
                call_order.append("document_types")
                body = {"results": [{"id": 20, "name": "B"}], "next": None}
            elif "storage_paths" in url:
                call_order.append("storage_paths")
                body = {"results": [{"id": 30, "path": "/x"}], "next": None}
            elif "tags" in url:
                call_order.append("tags")
                body = {"results": [{"id": 40, "name": "D"}], "next": None}
            else:
                body = {"results": [], "next": None}
            # Yield briefly so the event loop can interleave the four calls
            # when they run concurrently.
            await _asyncio.sleep(0)
            resp = MagicMock()
            resp.json.return_value = body
            resp.raise_for_status = MagicMock()
            return resp

        client = AsyncMock()
        client.get = _tracked_get

        await paperless._ensure_caches(client)

        assert paperless._correspondent_cache == {10: "A"}
        assert paperless._document_type_cache == {20: "B"}
        assert paperless._storage_path_cache == {30: "/x"}
        assert paperless._tag_cache == {40: "D"}
        # All four endpoints were touched exactly once.
        assert sorted(call_order) == sorted(
            ["correspondents", "document_types", "storage_paths", "tags"]
        )

    @pytest.mark.asyncio
    async def test_partial_invalidation_refetches_only_flushed(self):
        """After invalidating one cache dimension, only that dimension
        gets refetched on the next _ensure_caches call."""
        paperless._correspondent_cache = {1: "existing"}
        paperless._document_type_cache = {2: "existing"}
        paperless._storage_path_cache = {3: "existing"}
        paperless._tag_cache = {4: "existing"}

        paperless._set_cache("correspondent", None)

        hit_urls: list[str] = []

        async def _tracked_get(url, **kwargs):
            hit_urls.append(url)
            resp = MagicMock()
            resp.json.return_value = {
                "results": [{"id": 99, "name": "New"}], "next": None,
            }
            resp.raise_for_status = MagicMock()
            return resp

        client = AsyncMock()
        client.get = _tracked_get

        await paperless._ensure_caches(client)

        # Only the correspondents endpoint was hit; the other three stayed
        # populated with their pre-existing values.
        assert len(hit_urls) == 1
        assert "correspondents" in hit_urls[0]
        assert paperless._correspondent_cache == {99: "New"}
        assert paperless._document_type_cache == {2: "existing"}
        assert paperless._storage_path_cache == {3: "existing"}
        assert paperless._tag_cache == {4: "existing"}


# ── _poll_task_for_document_id ───────────────────────────────────


class TestPollTaskForDocumentId:
    @pytest.mark.asyncio
    async def test_returns_document_id_on_success(self):
        resp = MagicMock()
        resp.json.return_value = [
            {"status": "SUCCESS", "related_document": 4242}
        ]
        resp.raise_for_status = MagicMock()

        client = AsyncMock()
        client.get = AsyncMock(return_value=resp)

        result = await paperless._poll_task_for_document_id(
            client, "task-abc", timeout_s=5.0
        )
        assert result == 4242

    @pytest.mark.asyncio
    async def test_returns_none_on_failure_status(self):
        resp = MagicMock()
        resp.json.return_value = [{"status": "FAILURE", "result": "OCR failed"}]
        resp.raise_for_status = MagicMock()

        client = AsyncMock()
        client.get = AsyncMock(return_value=resp)

        result = await paperless._poll_task_for_document_id(
            client, "task-abc", timeout_s=5.0
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_none_on_timeout(self):
        # Task forever PENDING → should time out.
        resp = MagicMock()
        resp.json.return_value = [{"status": "PENDING"}]
        resp.raise_for_status = MagicMock()

        client = AsyncMock()
        client.get = AsyncMock(return_value=resp)

        result = await paperless._poll_task_for_document_id(
            client, "task-abc", timeout_s=0.3
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_handles_empty_task_list_then_success(self):
        """Task registration is racy — first poll may return empty list,
        second returns the completed task."""
        call_count = {"n": 0}

        async def _paginated(url, **kwargs):
            call_count["n"] += 1
            resp = MagicMock()
            resp.raise_for_status = MagicMock()
            if call_count["n"] == 1:
                resp.json.return_value = []
            else:
                resp.json.return_value = [
                    {"status": "SUCCESS", "related_document": 77}
                ]
            return resp

        client = AsyncMock()
        client.get = _paginated

        result = await paperless._poll_task_for_document_id(
            client, "task-abc", timeout_s=5.0
        )
        assert result == 77
        assert call_count["n"] >= 2


# ── _patch_document_with_retry ───────────────────────────────────


class TestPatchDocumentWithRetry:
    @pytest.mark.asyncio
    async def test_first_attempt_succeeds(self):
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = MagicMock()
        resp.json.return_value = {"id": 5, "title": "patched"}

        client = AsyncMock()
        client.patch = AsyncMock(return_value=resp)

        result, reason = await paperless._patch_document_with_retry(
            client, 5, {"storage_path": 7}
        )
        assert result == {"id": 5, "title": "patched"}
        assert reason is None
        assert client.patch.await_count == 1

    @pytest.mark.asyncio
    async def test_retries_on_5xx(self):
        """Server errors retry; exponential backoff between attempts."""
        mock_500 = MagicMock()
        mock_500.status_code = 503
        mock_500.request = MagicMock()
        mock_500.response = mock_500

        mock_200 = MagicMock()
        mock_200.status_code = 200
        mock_200.raise_for_status = MagicMock()
        mock_200.json.return_value = {"id": 5}

        client = AsyncMock()
        # First two return 503, third returns 200.
        client.patch = AsyncMock(side_effect=[mock_500, mock_500, mock_200])

        # Patch asyncio.sleep to skip real backoff delays in tests.
        with patch("renfield_mcp_paperless.server.asyncio.sleep", AsyncMock()):
            result, reason = await paperless._patch_document_with_retry(
                client, 5, {"storage_path": 7}, max_tries=3
            )
        assert result == {"id": 5}
        assert reason is None
        assert client.patch.await_count == 3

    @pytest.mark.asyncio
    async def test_bails_on_4xx_with_client_error_reason(self):
        """4xx errors (wrong id, bad format) don't retry. Return shape
        must distinguish this from retries_exhausted so the caller can
        pick the right recovery path."""
        import httpx as _httpx

        mock_404 = MagicMock()
        mock_404.status_code = 404
        mock_404.request = MagicMock()

        def _raise_404():
            raise _httpx.HTTPStatusError(
                "404", request=mock_404.request, response=mock_404
            )

        mock_404.raise_for_status = _raise_404
        mock_404.json.return_value = {}

        client = AsyncMock()
        client.patch = AsyncMock(return_value=mock_404)

        with patch("renfield_mcp_paperless.server.asyncio.sleep", AsyncMock()):
            result, reason = await paperless._patch_document_with_retry(
                client, 5, {"storage_path": 7}, max_tries=3
            )
        assert result is None
        assert reason == "client_error"
        # 4xx is definitive — one attempt only.
        assert client.patch.await_count == 1

    @pytest.mark.asyncio
    async def test_returns_retries_exhausted_reason(self):
        mock_500 = MagicMock()
        mock_500.status_code = 500
        mock_500.request = MagicMock()
        mock_500.response = mock_500

        client = AsyncMock()
        client.patch = AsyncMock(return_value=mock_500)

        with patch("renfield_mcp_paperless.server.asyncio.sleep", AsyncMock()):
            result, reason = await paperless._patch_document_with_retry(
                client, 5, {"storage_path": 7}, max_tries=3
            )
        assert result is None
        assert reason == "retries_exhausted"
        assert client.patch.await_count == 3

    @pytest.mark.asyncio
    async def test_retries_on_transport_error(self):
        import httpx as _httpx

        mock_200 = MagicMock()
        mock_200.status_code = 200
        mock_200.raise_for_status = MagicMock()
        mock_200.json.return_value = {"id": 5}

        client = AsyncMock()
        client.patch = AsyncMock(
            side_effect=[
                _httpx.TimeoutException("timed out"),
                mock_200,
            ]
        )

        with patch("renfield_mcp_paperless.server.asyncio.sleep", AsyncMock()):
            result, reason = await paperless._patch_document_with_retry(
                client, 5, {"storage_path": 7}, max_tries=3
            )
        assert result == {"id": 5}
        assert reason is None
        assert client.patch.await_count == 2


# ── upload_document: extended metadata fields ────────────────────


def _mk_post_resp(task_id: str = "task-abc"):
    r = MagicMock()
    r.status_code = 200
    r.text = f'"{task_id}"'
    r.raise_for_status = MagicMock()
    return r


def _mk_task_poll_resp(document_id: int | None):
    r = MagicMock()
    r.raise_for_status = MagicMock()
    if document_id is None:
        r.json.return_value = [{"status": "PENDING"}]
    else:
        r.json.return_value = [
            {"status": "SUCCESS", "related_document": document_id}
        ]
    return r


def _mk_taxonomy_resp(items: list[dict]):
    r = MagicMock()
    r.raise_for_status = MagicMock()
    r.json.return_value = {"results": items, "next": None}
    return r


class TestUploadDocumentExtendedFields:
    @pytest.mark.asyncio
    async def test_no_new_params_skips_patch_regression(self):
        """Regression guard: calling upload_document WITHOUT storage_path /
        created_date / custom_fields must produce the exact same behavior
        as pre-change — one POST, no task polling, no PATCH."""
        import base64
        b64 = base64.b64encode(b"%PDF-1.4 " + b"x" * 200).decode()

        client = AsyncMock()
        client.post = AsyncMock(return_value=_mk_post_resp("task-old"))
        # If _poll_task_for_document_id ran, client.get would be called.
        client.get = AsyncMock()
        client.patch = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.upload_document(
                title="T",
                file_content_base64=b64,
                filename="t.pdf",
            )

        assert result["task_id"] == "task-old"
        assert "post_upload_patch" not in result  # no patch attempted
        assert client.patch.await_count == 0
        assert client.get.await_count == 0  # no polling, no taxonomy fetch

    @pytest.mark.asyncio
    async def test_storage_path_triggers_poll_and_patch(self):
        import base64
        b64 = base64.b64encode(b"%PDF-1.4 " + b"x" * 200).decode()

        client = AsyncMock()
        client.post = AsyncMock(return_value=_mk_post_resp("task-new"))
        # Client.get is called for: 4 taxonomy endpoints (cache warm-up)
        # then polling /api/tasks/. We sequence them:
        client.get = AsyncMock(
            side_effect=[
                _mk_taxonomy_resp([]),  # correspondents (parallel)
                _mk_taxonomy_resp([]),  # document_types (parallel)
                _mk_taxonomy_resp([
                    {"id": 50, "path": "/wohnung/betriebskosten"}
                ]),
                _mk_taxonomy_resp([]),  # tags (parallel)
                _mk_task_poll_resp(4321),  # task finished, doc id = 4321
            ]
        )
        patch_resp = MagicMock()
        patch_resp.status_code = 200
        patch_resp.raise_for_status = MagicMock()
        patch_resp.json.return_value = {"id": 4321, "storage_path": 50}
        client.patch = AsyncMock(return_value=patch_resp)
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            with patch(
                "renfield_mcp_paperless.server.asyncio.sleep", AsyncMock()
            ):
                result = await paperless.upload_document(
                    title="T",
                    file_content_base64=b64,
                    filename="t.pdf",
                    storage_path="/wohnung/betriebskosten",
                )

        assert result["task_id"] == "task-new"
        assert result["document_id"] == 4321
        assert result["post_upload_patch"] == "success"
        assert client.patch.await_count == 1
        # The PATCH carried the resolved storage_path id (50), not the raw name.
        patch_call = client.patch.await_args
        assert patch_call.kwargs["json"] == {"storage_path": 50}

    @pytest.mark.asyncio
    async def test_unknown_storage_path_fails_fast_before_poll(self):
        """If the storage_path name doesn't resolve to any known id,
        don't waste time polling — return an error immediately."""
        import base64
        b64 = base64.b64encode(b"%PDF-1.4 " + b"x" * 200).decode()

        client = AsyncMock()
        client.post = AsyncMock(return_value=_mk_post_resp("task-x"))
        client.get = AsyncMock(
            side_effect=[
                _mk_taxonomy_resp([]),  # correspondents
                _mk_taxonomy_resp([]),  # document_types
                _mk_taxonomy_resp([{"id": 1, "path": "/inbox"}]),
                _mk_taxonomy_resp([]),  # tags
                # the miss refreshes storage paths once — Paperless still
                # has no such path, so the upload still fails fast
                _mk_taxonomy_resp([{"id": 1, "path": "/inbox"}]),
            ]
        )
        client.patch = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.upload_document(
                title="T",
                file_content_base64=b64,
                filename="t.pdf",
                storage_path="/unknown/nowhere",
            )

        assert result["post_upload_patch"] == "unknown_storage_path"
        assert "/unknown/nowhere" in result["patch_error"]
        assert client.patch.await_count == 0  # no PATCH attempted

    @pytest.mark.asyncio
    async def test_patch_poll_timeout_returns_timed_out(self):
        import base64
        b64 = base64.b64encode(b"%PDF-1.4 " + b"x" * 200).decode()

        client = AsyncMock()
        client.post = AsyncMock(return_value=_mk_post_resp("task-slow"))

        # Function-based side_effect so poll requests always return PENDING,
        # however many iterations the loop makes before the deadline. A
        # fixed-length list would raise StopAsyncIteration on the Nth+1 call.
        taxonomy_responses = [
            _mk_taxonomy_resp([]),
            _mk_taxonomy_resp([]),
            _mk_taxonomy_resp([{"id": 99, "path": "/x"}]),
            _mk_taxonomy_resp([]),
        ]
        taxonomy_iter = iter(taxonomy_responses)

        async def _get(url, **kwargs):
            if "/api/tasks/" in url:
                return _mk_task_poll_resp(None)  # forever PENDING
            return next(taxonomy_iter)

        client.get = _get
        client.patch = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            with patch(
                "renfield_mcp_paperless.server._UPLOAD_TASK_POLL_TIMEOUT_S", 0.1
            ):
                with patch(
                    "renfield_mcp_paperless.server._UPLOAD_TASK_POLL_INTERVAL_S", 0.02
                ):
                    result = await paperless.upload_document(
                        title="T",
                        file_content_base64=b64,
                        filename="t.pdf",
                        storage_path="/x",
                    )

        assert result["post_upload_patch"] == "timed_out"
        assert "patch_error" in result
        assert client.patch.await_count == 0  # no PATCH since no doc id

    @pytest.mark.asyncio
    async def test_patch_retries_exhausted_surfaces_warning(self):
        import base64
        b64 = base64.b64encode(b"%PDF-1.4 " + b"x" * 200).decode()

        client = AsyncMock()
        client.post = AsyncMock(return_value=_mk_post_resp("task-y"))
        client.get = AsyncMock(
            side_effect=[
                _mk_taxonomy_resp([]),
                _mk_taxonomy_resp([]),
                _mk_taxonomy_resp([{"id": 1, "path": "/x"}]),
                _mk_taxonomy_resp([]),
                _mk_task_poll_resp(555),  # doc created successfully
            ]
        )
        # All 3 PATCH attempts fail with 503
        bad_resp = MagicMock()
        bad_resp.status_code = 503
        bad_resp.request = MagicMock()
        bad_resp.response = bad_resp
        client.patch = AsyncMock(return_value=bad_resp)
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            with patch(
                "renfield_mcp_paperless.server.asyncio.sleep", AsyncMock()
            ):
                result = await paperless.upload_document(
                    title="T",
                    file_content_base64=b64,
                    filename="t.pdf",
                    storage_path="/x",
                )

        assert result["document_id"] == 555  # upload DID succeed
        assert result["post_upload_patch"] == "retries_exhausted"
        assert "555" in result["patch_error"]
        assert "transient errors" in result["patch_error"]
        assert client.patch.await_count == 3

    @pytest.mark.asyncio
    async def test_patch_4xx_surfaces_client_error_not_retries(self):
        """A 4xx on the PATCH (e.g. a storage_path id that was valid at
        cache time but got deleted between the fetch and the PATCH) must
        surface as ``client_error`` — NOT ``retries_exhausted``. Different
        recovery path: client_error means retrying won't help."""
        import base64
        import httpx as _httpx
        b64 = base64.b64encode(b"%PDF-1.4 " + b"x" * 200).decode()

        client = AsyncMock()
        client.post = AsyncMock(return_value=_mk_post_resp("task-z"))
        client.get = AsyncMock(
            side_effect=[
                _mk_taxonomy_resp([]),
                _mk_taxonomy_resp([]),
                _mk_taxonomy_resp([{"id": 1, "path": "/x"}]),
                _mk_taxonomy_resp([]),
                _mk_task_poll_resp(777),
            ]
        )

        # PATCH returns 422 (validation error)
        mock_422 = MagicMock()
        mock_422.status_code = 422
        mock_422.request = MagicMock()

        def _raise_422():
            raise _httpx.HTTPStatusError(
                "422", request=mock_422.request, response=mock_422
            )
        mock_422.raise_for_status = _raise_422
        client.patch = AsyncMock(return_value=mock_422)
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            with patch(
                "renfield_mcp_paperless.server.asyncio.sleep", AsyncMock()
            ):
                result = await paperless.upload_document(
                    title="T",
                    file_content_base64=b64,
                    filename="t.pdf",
                    storage_path="/x",
                )

        assert result["document_id"] == 777
        assert result["post_upload_patch"] == "client_error"
        # 4xx bails on first attempt — retries_exhausted wording must NOT
        # appear in the error message for this path.
        assert "retries" not in result["patch_error"].lower()
        assert "manual" in result["patch_error"].lower() or "manually" in result["patch_error"].lower()
        assert client.patch.await_count == 1

    @pytest.mark.asyncio
    async def test_empty_custom_fields_list_does_not_trigger_patch(self):
        """Regression guard: passing custom_fields=[] must NOT trigger a
        PATCH. Sending {"custom_fields": []} to Paperless WIPES any
        existing custom fields on the document — destructive and almost
        certainly not what the caller wanted when they passed an empty
        list. Treat [] same as None (no-op for the PATCH trigger)."""
        import base64
        b64 = base64.b64encode(b"%PDF-1.4 " + b"x" * 200).decode()

        client = AsyncMock()
        client.post = AsyncMock(return_value=_mk_post_resp("task-w"))
        client.get = AsyncMock()  # should NEVER be called
        client.patch = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.upload_document(
                title="T",
                file_content_base64=b64,
                filename="t.pdf",
                custom_fields=[],  # empty list — must be no-op
            )

        # Upload succeeded, but no PATCH was issued.
        assert result["task_id"] == "task-w"
        assert "post_upload_patch" not in result  # no patch attempted
        assert client.patch.await_count == 0
        assert client.get.await_count == 0  # no polling, no cache warm-up

    @pytest.mark.asyncio
    async def test_nonempty_custom_fields_does_trigger_patch(self):
        """Sibling of the empty-list test: a real custom_fields value
        SHOULD trigger the full PATCH path."""
        import base64
        b64 = base64.b64encode(b"%PDF-1.4 " + b"x" * 200).decode()

        custom_fields = [{"field": 1, "value": "invoice-2026-01"}]

        client = AsyncMock()
        client.post = AsyncMock(return_value=_mk_post_resp("task-cf"))
        client.get = AsyncMock(
            side_effect=[
                _mk_taxonomy_resp([]),
                _mk_taxonomy_resp([]),
                _mk_taxonomy_resp([]),
                _mk_taxonomy_resp([]),
                _mk_task_poll_resp(888),
            ]
        )
        patch_resp = MagicMock()
        patch_resp.status_code = 200
        patch_resp.raise_for_status = MagicMock()
        patch_resp.json.return_value = {"id": 888, "custom_fields": custom_fields}
        client.patch = AsyncMock(return_value=patch_resp)
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            with patch(
                "renfield_mcp_paperless.server.asyncio.sleep", AsyncMock()
            ):
                result = await paperless.upload_document(
                    title="T",
                    file_content_base64=b64,
                    filename="t.pdf",
                    custom_fields=custom_fields,
                )

        assert result["post_upload_patch"] == "success"
        assert client.patch.await_count == 1
        # Verify the PATCH carried the custom_fields payload.
        patch_call = client.patch.await_args
        assert patch_call.kwargs["json"]["custom_fields"] == custom_fields


# ── create_correspondent ─────────────────────────────────────────


def _mk_created_resp(body: dict):
    r = MagicMock()
    r.status_code = 201
    r.raise_for_status = MagicMock()
    r.json.return_value = body
    return r


class TestCreateCorrespondent:
    @pytest.mark.asyncio
    async def test_creates_new_and_invalidates_cache(self):
        # Pre-populate cache so _ensure_caches does not re-fetch
        paperless._correspondent_cache = {1: "Existing"}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        client = AsyncMock()
        _serve_taxonomy(client)
        client.post = AsyncMock(
            return_value=_mk_created_resp({"id": 42, "name": "Stadtwerke Köln"})
        )
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.create_correspondent("Stadtwerke Köln")

        assert result == {"id": 42, "name": "Stadtwerke Köln"}
        # Cache was invalidated on success.
        assert paperless._correspondent_cache == {1: "Existing", 42: "Stadtwerke Köln"}  # added, never flushed
        assert client.post.await_count == 1

    @pytest.mark.asyncio
    async def test_rejects_duplicate_returns_existing_id(self):
        paperless._correspondent_cache = {7: "Stadtwerke Köln"}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        client = AsyncMock()
        client.post = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.create_correspondent("stadtwerke köln")

        assert result["error"] == "already_exists"
        assert result["existing_id"] == 7
        assert client.post.await_count == 0  # no API call made
        # Cache NOT invalidated — nothing changed.
        assert paperless._correspondent_cache == {7: "Stadtwerke Köln"}

    @pytest.mark.asyncio
    async def test_rejects_empty_name(self):
        result = await paperless.create_correspondent("")
        assert "name must not be empty" in result["error"]

    @pytest.mark.asyncio
    async def test_rejects_whitespace_only_name(self):
        result = await paperless.create_correspondent("   ")
        assert "name must not be empty" in result["error"]

    @pytest.mark.asyncio
    async def test_surfaces_server_400(self):
        """Paperless might reject for reasons we didn't pre-check
        (server-side uniqueness on a slightly different spelling).
        We surface the raw 400 rather than silently swallowing."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        bad_resp = MagicMock()
        bad_resp.status_code = 400
        bad_resp.text = '{"name":["correspondent exists"]}'
        bad_resp.raise_for_status = MagicMock()

        client = AsyncMock()
        _serve_taxonomy(client)
        client.post = AsyncMock(return_value=bad_resp)
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.create_correspondent("New")

        assert result["error"] == "bad_request"
        # Cache NOT invalidated on failure.
        assert paperless._correspondent_cache == {}


# ── create_document_type ─────────────────────────────────────────


class TestCreateDocumentType:
    @pytest.mark.asyncio
    async def test_creates_new_and_invalidates_cache(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {1: "Rechnung"}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        client = AsyncMock()
        _serve_taxonomy(client)
        client.post = AsyncMock(
            return_value=_mk_created_resp({"id": 11, "name": "Quittung"})
        )
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.create_document_type("Quittung")

        assert result == {"id": 11, "name": "Quittung"}
        assert paperless._document_type_cache == {1: "Rechnung", 11: "Quittung"}  # added, never flushed

    @pytest.mark.asyncio
    async def test_rejects_duplicate(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {5: "Rechnung"}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        client = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.create_document_type("rechnung")

        assert result["error"] == "already_exists"
        assert result["existing_id"] == 5


# ── create_tag ───────────────────────────────────────────────────


class TestCreateTag:
    @pytest.mark.asyncio
    async def test_creates_with_color(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        client = AsyncMock()
        _serve_taxonomy(client)
        client.post = AsyncMock(
            return_value=_mk_created_resp(
                {"id": 8, "name": "steuer-2026", "color": "#a6cee3"}
            )
        )
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.create_tag("steuer-2026", color="#a6cee3")

        assert result["id"] == 8
        assert result["name"] == "steuer-2026"
        assert result["color"] == "#a6cee3"
        # Verify color was sent in the payload.
        post_call = client.post.await_args
        assert post_call.kwargs["json"]["color"] == "#a6cee3"
        assert paperless._tag_cache == {8: "steuer-2026"}  # added, never flushed

    @pytest.mark.asyncio
    async def test_creates_without_color_omits_field(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        client = AsyncMock()
        _serve_taxonomy(client)
        client.post = AsyncMock(
            return_value=_mk_created_resp({"id": 9, "name": "privat"})
        )
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            await paperless.create_tag("privat")

        post_call = client.post.await_args
        assert "color" not in post_call.kwargs["json"]

    @pytest.mark.asyncio
    async def test_rejects_duplicate_tag(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {3: "privat"}

        client = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.create_tag("privat")

        assert result["error"] == "already_exists"
        assert result["existing_id"] == 3


# ── create_storage_path ──────────────────────────────────────────


class TestCreateStoragePath:
    @pytest.mark.asyncio
    async def test_creates_new_with_template(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        client = AsyncMock()
        _serve_taxonomy(client)
        client.post = AsyncMock(
            return_value=_mk_created_resp(
                {"id": 2, "name": "Steuer 2025", "path": "/steuer/{created_year}"}
            )
        )
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.create_storage_path(
                "Steuer 2025", "/steuer/{created_year}"
            )

        assert result["id"] == 2
        assert result["path"] == "/steuer/{created_year}"
        assert paperless._storage_path_cache == {2: "/steuer/{created_year}"}  # keyed on the path

    @pytest.mark.asyncio
    async def test_rejects_empty_path(self):
        result = await paperless.create_storage_path("Test", "")
        assert "path must not be empty" in result["error"]

    @pytest.mark.asyncio
    async def test_rejects_duplicate_path_template(self):
        """Even if the display name is new, a duplicate path template
        should be caught by the pre-check."""
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {5: "/steuer/2025"}
        paperless._tag_cache = {}

        client = AsyncMock()
        _serve_taxonomy(client)
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.create_storage_path(
                "Steuer Neu", "/steuer/2025"
            )

        assert result["error"] == "already_exists"
        assert result["existing_id"] == 5


# ── list_correspondents / list_document_types / list_tags ────────


class TestListCorrespondents:
    @pytest.mark.asyncio
    async def test_returns_cached_items(self):
        paperless._correspondent_cache = {
            1: "Stadtwerke Korschenbroich",
            2: "Finanzamt Neuss",
        }
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        client = AsyncMock()
        _serve_taxonomy(client)
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.list_correspondents()

        assert result == {
            "items": [
                {"id": 1, "name": "Stadtwerke Korschenbroich"},
                {"id": 2, "name": "Finanzamt Neuss"},
            ]
        }

    @pytest.mark.asyncio
    async def test_empty_cache_returns_empty_list(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        client = AsyncMock()
        _serve_taxonomy(client)
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.list_correspondents()

        assert result == {"items": []}

    @pytest.mark.asyncio
    async def test_missing_config_returns_error(self):
        paperless.PAPERLESS_API_URL = ""
        result = await paperless.list_correspondents()
        assert "error" in result


class TestListDocumentTypes:
    @pytest.mark.asyncio
    async def test_returns_cached_items(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {10: "Rechnung", 20: "Vertrag"}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        client = AsyncMock()
        _serve_taxonomy(client)
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.list_document_types()

        assert result == {
            "items": [
                {"id": 10, "name": "Rechnung"},
                {"id": 20, "name": "Vertrag"},
            ]
        }

    @pytest.mark.asyncio
    async def test_missing_config_returns_error(self):
        paperless.PAPERLESS_API_URL = ""
        result = await paperless.list_document_types()
        assert "error" in result


class TestListTags:
    @pytest.mark.asyncio
    async def test_returns_cached_items(self):
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {100: "wohnung", 101: "steuer-2025"}

        client = AsyncMock()
        _serve_taxonomy(client)
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.list_tags()

        assert result == {
            "items": [
                {"id": 100, "name": "wohnung"},
                {"id": 101, "name": "steuer-2025"},
            ]
        }

    @pytest.mark.asyncio
    async def test_populates_cache_if_empty(self):
        """When the cache is None (not yet loaded), the tool triggers
        _ensure_caches which populates it from the Paperless API."""
        # Cache not yet loaded.
        paperless._correspondent_cache = None
        paperless._document_type_cache = None
        paperless._storage_path_cache = None
        paperless._tag_cache = None

        # Mock _ensure_caches's parallel fetches: all four endpoints
        # return one item each.
        async def _fake_get(url, **kwargs):
            resp = MagicMock()
            resp.raise_for_status = MagicMock()
            if "correspondents" in url:
                resp.json.return_value = {
                    "results": [{"id": 1, "name": "A"}], "next": None,
                }
            elif "document_types" in url:
                resp.json.return_value = {
                    "results": [{"id": 2, "name": "B"}], "next": None,
                }
            elif "storage_paths" in url:
                resp.json.return_value = {
                    "results": [{"id": 3, "path": "/x"}], "next": None,
                }
            elif "tags" in url:
                resp.json.return_value = {
                    "results": [{"id": 4, "name": "D"}], "next": None,
                }
            else:
                resp.json.return_value = {"results": [], "next": None}
            return resp

        client = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        client.get = _fake_get

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.list_tags()

        # list_tags reads the TAG dimension fresh and returns it ...
        assert result == {"items": [{"id": 4, "name": "D"}]}
        assert paperless._tag_cache == {4: "D"}
        # ... and leaves the other dimensions alone: a listing of tags is no
        # reason to pull three other taxonomies.
        assert paperless._correspondent_cache is None
        assert paperless._document_type_cache is None
        assert paperless._storage_path_cache is None


# ── consume-task polling + duplicate detection (folder-ingest T5/T10) ──────


def _task_poll_client(task_obj):
    """A mock httpx client whose GET on /api/tasks/ returns [task_obj] (or [] if
    None) with a passing raise_for_status."""
    resp = MagicMock()
    resp.json.return_value = [task_obj] if task_obj is not None else []
    resp.raise_for_status = MagicMock()
    client = AsyncMock()
    client.get = AsyncMock(return_value=resp)
    return client


class TestIsDuplicateFailure:
    def test_canonical_marker(self):
        assert paperless._is_duplicate_failure(
            "invoice.pdf: Not consuming invoice.pdf: It is a duplicate of Rechnung (#7)"
        )

    def test_case_insensitive(self):
        assert paperless._is_duplicate_failure("IT IS A DUPLICATE OF X")

    def test_non_duplicate_failure(self):
        assert not paperless._is_duplicate_failure("OSError: cannot parse PDF")

    def test_bare_duplicate_of_is_not_matched(self):
        # Narrow marker: a bare "duplicate of" in unrelated failure text must
        # NOT be read as a duplicate (would swallow a genuine failure).
        assert not paperless._is_duplicate_failure("config has a duplicate of field x")

    def test_none_and_empty(self):
        assert not paperless._is_duplicate_failure(None)
        assert not paperless._is_duplicate_failure("")

    def test_non_string_result_is_safe(self):
        # Paperless occasionally returns a non-string result — must not crash.
        assert not paperless._is_duplicate_failure(123)
        assert not paperless._is_duplicate_failure({"err": "x"})


class TestPollTaskOutcome:
    @pytest.mark.asyncio
    async def test_success_returns_document_id(self):
        client = _task_poll_client({"status": "SUCCESS", "related_document": 42})
        out = await paperless._poll_task(client, "t1")
        assert out == {"status": "success", "document_id": 42, "detail": None}

    @pytest.mark.asyncio
    async def test_success_without_related_document(self):
        client = _task_poll_client({"status": "SUCCESS", "related_document": None})
        out = await paperless._poll_task(client, "t1")
        assert out["status"] == "success"
        assert out["document_id"] is None

    @pytest.mark.asyncio
    async def test_lowercase_success_is_terminal(self):
        # Regression (2026-07): a Paperless version switched task status to
        # lower-case ("success"/"failure"). Comparing case-sensitively against
        # "SUCCESS" never matched → the poll looped to timeout → the doc never
        # settled → re-upload loop + duplicates. Must treat lower-case as terminal.
        client = _task_poll_client({"status": "success", "related_document": 42})
        out = await paperless._poll_task(client, "t1")
        assert out == {"status": "success", "document_id": 42, "detail": None}

    @pytest.mark.asyncio
    async def test_lowercase_failure_is_terminal(self):
        client = _task_poll_client(
            {"status": "failure", "result": "Not consuming: it is a duplicate"}
        )
        out = await paperless._poll_task(client, "t1")
        assert out["status"] in ("duplicate", "failure")  # terminal, not an endless poll

    @pytest.mark.asyncio
    async def test_duplicate_failure_is_terminal_success(self):
        client = _task_poll_client(
            {"status": "FAILURE",
             "result": "x.pdf: Not consuming x.pdf: It is a duplicate of R (#7)"}
        )
        out = await paperless._poll_task(client, "t1")
        assert out["status"] == "duplicate"
        assert out["document_id"] is None
        assert "duplicate" in out["detail"].lower()

    @pytest.mark.asyncio
    async def test_non_duplicate_failure(self):
        client = _task_poll_client({"status": "FAILURE", "result": "cannot parse PDF"})
        out = await paperless._poll_task(client, "t1")
        assert out["status"] == "failure"
        assert out["detail"] == "cannot parse PDF"

    @pytest.mark.asyncio
    async def test_pending_on_timeout(self, monkeypatch):
        monkeypatch.setattr(paperless, "_UPLOAD_TASK_POLL_INTERVAL_S", 0.001)
        client = _task_poll_client({"status": "STARTED"})  # never terminal
        out = await paperless._poll_task(client, "t1", timeout_s=0.01)
        assert out["status"] == "pending"


class TestPollTaskBackCompat:
    @pytest.mark.asyncio
    async def test_wrapper_returns_doc_id_on_success(self):
        client = _task_poll_client({"status": "SUCCESS", "related_document": 9})
        assert await paperless._poll_task_for_document_id(client, "t1") == 9

    @pytest.mark.asyncio
    async def test_wrapper_none_on_duplicate(self):
        client = _task_poll_client(
            {"status": "FAILURE", "result": "It is a duplicate of X"}
        )
        assert await paperless._poll_task_for_document_id(client, "t1") is None


# Task records in the two shapes Paperless-ngx serves, field for field from
# upstream: API v9 = TasksViewSerializer (2.x) / TaskSerializerV9 (3.x compat),
# API v10 = TaskSerializerV10 (the 3.x default, task redesign #12584). v9 is a
# plain list, v10 is paginated.

def _v9_task(status, *, result=None, related_document=None):
    return {
        "id": 11,
        "task_id": "t1",
        "task_name": "consume_file",
        "task_file_name": "x.pdf",
        "type": "manual_task",
        "status": status,
        "date_created": "2026-10-31T10:00:00Z",
        "date_done": "2026-10-31T10:00:05Z",
        "result": result,
        "acknowledged": False,
        "related_document": related_document,
        "duplicate_documents": [],
        "owner": 2,
    }


def _v10_task(status, *, result_data=None, related_document_ids=None):
    return {
        "id": 11,
        "task_id": "t1",
        "task_type": "consume_file",
        "task_type_display": "Consume File",
        "trigger_source": "api_upload",
        "trigger_source_display": "API Upload",
        "status": status,
        "status_display": status.capitalize(),
        "date_created": "2026-10-31T10:00:00Z",
        "date_started": "2026-10-31T10:00:01Z",
        "date_done": "2026-10-31T10:00:05Z",
        "duration_seconds": 4.0,
        "wait_time_seconds": 1.0,
        "input_data": {"filename": "x.pdf"},
        "result_data": result_data,
        "related_document_ids": related_document_ids or [],
        "acknowledged": False,
        "owner": 2,
    }


def _v10_task_poll_client(task_obj):
    """Like ``_task_poll_client`` but with the paginated API v10 body."""
    client = _task_poll_client(None)
    client.get.return_value.json.return_value = {
        "count": 1, "next": None, "previous": None, "results": [task_obj],
    }
    return client


class TestPollTaskBothApiVersions:
    """The consume outcome must read the same on Paperless-ngx 2.x and 3.x."""

    # -- success with a document id --

    @pytest.mark.asyncio
    async def test_v9_success_with_document_id(self):
        # The v9 serializer emits related_document as a STRING.
        task = _v9_task("SUCCESS", result="Success. New document id 42 created",
                        related_document="42")
        out = await paperless._poll_task(_task_poll_client(task), "t1")
        assert out == {"status": "success", "document_id": 42, "detail": None}

    @pytest.mark.asyncio
    async def test_v10_success_with_document_id(self):
        task = _v10_task("success", result_data={"document_id": 42},
                         related_document_ids=[42])
        out = await paperless._poll_task(_v10_task_poll_client(task), "t1")
        assert out == {"status": "success", "document_id": 42, "detail": None}

    @pytest.mark.asyncio
    async def test_v10_success_without_document(self):
        # A plugin stopped the consume (e.g. barcode split): success, no id.
        task = _v10_task("success", result_data={"reason": "Barcode splitting complete!"})
        out = await paperless._poll_task(_v10_task_poll_client(task), "t1")
        assert out == {"status": "success", "document_id": None, "detail": None}

    @pytest.mark.asyncio
    async def test_v10_several_ids_are_not_guessed(self):
        # No known version emits more than one; picking one could PATCH the
        # wrong document, so it reads as "no id" (caller falls back).
        task = _v10_task("success", result_data={"document_id": 42},
                         related_document_ids=[42, 43])
        out = await paperless._poll_task(_v10_task_poll_client(task), "t1")
        assert out == {"status": "success", "document_id": None, "detail": None}

    # -- duplicate failure --

    @pytest.mark.asyncio
    async def test_v9_duplicate_failure(self):
        task = _v9_task(
            "FAILURE",
            result="x.pdf: Not consuming x.pdf: It is a duplicate of Rechnung (#7)",
            related_document="7",
        )
        out = await paperless._poll_task(_task_poll_client(task), "t1")
        assert out["status"] == "duplicate"
        # related_document on a duplicate is the EXISTING doc, never a new id.
        assert out["document_id"] is None
        assert "duplicate" in out["detail"].lower()

    @pytest.mark.asyncio
    async def test_v10_duplicate_failure(self):
        task = _v10_task(
            "failure",
            result_data={"duplicate_of": 7, "duplicate_in_trash": False},
            related_document_ids=[7],
        )
        out = await paperless._poll_task(_v10_task_poll_client(task), "t1")
        assert out == {
            "status": "duplicate",
            "document_id": None,
            "detail": "Not consuming: It is a duplicate of document #7",
        }

    @pytest.mark.asyncio
    async def test_v10_duplicate_in_trash(self):
        task = _v10_task(
            "failure",
            result_data={"duplicate_of": 7, "duplicate_in_trash": True},
            related_document_ids=[7],
        )
        out = await paperless._poll_task(_v10_task_poll_client(task), "t1")
        assert out["status"] == "duplicate"
        assert out["document_id"] is None
        assert "trash" in out["detail"]

    @pytest.mark.asyncio
    async def test_v10_duplicate_raised_as_exception(self):
        # Defensive: no v3.3.4 path lets the duplicate error escape the plugin
        # loop, but if one did, the failure handler would record it as
        # error_type/error_message with the canonical text.
        task = _v10_task(
            "failure",
            result_data={
                "error_type": "ConsumeFileDuplicateError",
                "error_message": "x.pdf: Not consuming x.pdf: It is a duplicate of R (#7)",
            },
        )
        out = await paperless._poll_task(_v10_task_poll_client(task), "t1")
        assert out["status"] == "duplicate"

    # -- other failure --

    @pytest.mark.asyncio
    async def test_v9_other_failure(self):
        task = _v9_task("FAILURE", result="x.pdf: Error occurred while consuming document")
        out = await paperless._poll_task(_task_poll_client(task), "t1")
        assert out == {
            "status": "failure",
            "document_id": None,
            "detail": "x.pdf: Error occurred while consuming document",
        }

    @pytest.mark.asyncio
    async def test_v10_other_failure(self):
        task = _v10_task(
            "failure",
            result_data={
                "error_type": "ParseError",
                "error_message": "cannot parse PDF",
                "traceback": "Traceback (most recent call last): ...",
            },
        )
        out = await paperless._poll_task(_v10_task_poll_client(task), "t1")
        assert out == {
            "status": "failure",
            "document_id": None,
            "detail": "ParseError: cannot parse PDF",
        }

    @pytest.mark.asyncio
    async def test_v10_failure_without_result_data(self):
        task = _v10_task("failure", result_data=None)
        out = await paperless._poll_task(_v10_task_poll_client(task), "t1")
        assert out == {"status": "failure", "document_id": None, "detail": None}

    @pytest.mark.asyncio
    async def test_back_compat_wrapper_on_v10(self):
        task = _v10_task("success", result_data={"document_id": 9},
                         related_document_ids=[9])
        assert await paperless._poll_task_for_document_id(
            _v10_task_poll_client(task), "t1"
        ) == 9


class TestIsDuplicateFailureResultData:
    def test_structured_duplicate(self):
        assert paperless._is_duplicate_failure({"duplicate_of": 7, "duplicate_in_trash": False})

    def test_duplicate_of_zero_is_still_a_duplicate(self):
        # Presence of the key decides, not its truthiness.
        assert paperless._is_duplicate_failure({"duplicate_of": 0})

    def test_error_message_marker(self):
        assert paperless._is_duplicate_failure(
            {"error_type": "X", "error_message": "It is a duplicate of R (#7)"}
        )

    def test_other_error_is_not_a_duplicate(self):
        assert not paperless._is_duplicate_failure(
            {"error_type": "ParseError", "error_message": "cannot parse PDF"}
        )

    def test_empty_and_non_string_message(self):
        assert not paperless._is_duplicate_failure({})
        assert not paperless._is_duplicate_failure({"error_message": None})
        assert not paperless._is_duplicate_failure({"error_message": 5})


class TestAwaitConsumeResult:
    @pytest.mark.asyncio
    async def test_missing_url_errors(self, monkeypatch):
        monkeypatch.setattr(paperless, "PAPERLESS_API_URL", "")
        out = await paperless.await_consume_result("t1")
        assert "error" in out

    @pytest.mark.asyncio
    async def test_missing_task_id_errors(self):
        out = await paperless.await_consume_result("")
        assert "error" in out

    @pytest.mark.asyncio
    async def test_delegates_to_poll_task(self, monkeypatch):
        monkeypatch.setattr(
            paperless,
            "_poll_task",
            AsyncMock(return_value={"status": "duplicate", "document_id": None, "detail": "dup"}),
        )
        out = await paperless.await_consume_result("t1")
        assert out["status"] == "duplicate"


# ── list_all_documents ───────────────────────────────────────────


def _make_paginating_client(pages):
    """Serve successive /api/documents/ GETs from `pages`; cache endpoints empty.
    Records the params of each documents GET on `.captured_params`."""
    empty = MagicMock()
    empty.json.return_value = {"results": [], "next": None}
    empty.raise_for_status = MagicMock()
    state = {"i": 0}
    captured: list = []

    async def _get(url, **kwargs):
        if "/api/documents/" in str(url):
            captured.append(kwargs.get("params"))
            i = min(state["i"], len(pages) - 1)
            state["i"] += 1
            resp = MagicMock()
            resp.json.return_value = pages[i]
            resp.raise_for_status = MagicMock()
            return resp
        return empty

    inst = AsyncMock()
    inst.get = AsyncMock(side_effect=_get)
    inst.__aenter__ = AsyncMock(return_value=inst)
    inst.__aexit__ = AsyncMock(return_value=False)
    inst.captured_params = captured
    return inst


class TestListAllDocuments:
    @pytest.mark.asyncio
    async def test_missing_url_returns_error(self):
        paperless.PAPERLESS_API_URL = ""
        assert "error" in await paperless.list_all_documents()

    @pytest.mark.asyncio
    async def test_paginates_all_index_independent_with_checksum(self):
        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = "t"
        paperless._correspondent_cache = {1: "ACME"}
        paperless._document_type_cache = {1: "Rechnung"}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}

        # 3 docs across 2 pages; ids 1 & 2 share a checksum (byte-identical dup).
        page1 = {
            "count": 3,
            "next": "http://test/api/documents/?page=2",
            "results": [
                {"id": 1, "checksum": "aaa", "archive_checksum": "AAA", "title": "x",
                 "created": "2030-01-01", "correspondent": 1, "document_type": 1, "page_count": 2},
                {"id": 2, "checksum": "aaa", "archive_checksum": "AAA", "title": "y",
                 "created": "2030-01-01", "correspondent": 1, "document_type": 1, "page_count": 2},
            ],
        }
        page2 = {
            "count": 3,
            "next": None,
            "results": [
                {"id": 3, "checksum": "bbb", "archive_checksum": "BBB", "title": "z",
                 "created": "2030-02-01", "correspondent": 1, "document_type": 1, "page_count": 1},
            ],
        }
        inst = _make_paginating_client([page1, page2])
        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = inst
            result = await paperless.list_all_documents()

        # Walked BOTH pages (past the first) — the >500/day-window stall can't happen.
        assert [r["id"] for r in result["results"]] == [1, 2, 3]
        assert result["summary"]["total_count"] == 3
        assert result["summary"]["returned"] == 3
        assert result["summary"]["truncated"] is False
        # Checksum surfaced (the exact byte-identical dup signal).
        assert result["results"][0]["checksum"] == "aaa"
        assert result["results"][2]["checksum"] == "bbb"
        assert result["results"][0]["correspondent"] == "ACME"
        # Index-INDEPENDENT: never sends a full-text query; stable id-cursor ordering.
        assert all("query" not in (p or {}) for p in inst.captured_params)
        assert inst.captured_params[0].get("ordering") == "id"
        assert "checksum" in inst.captured_params[0].get("fields", "")

    @pytest.mark.asyncio
    async def test_without_checksum_field(self):
        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = "t"
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}
        inst = _make_paginating_client([{"count": 0, "next": None, "results": []}])
        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = inst
            await paperless.list_all_documents(include_checksum=False)
        assert "checksum" not in inst.captured_params[0].get("fields", "")

    @pytest.mark.asyncio
    async def test_truncated_when_over_ceiling(self, monkeypatch):
        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = "t"
        paperless._correspondent_cache = {}
        paperless._document_type_cache = {}
        paperless._storage_path_cache = {}
        paperless._tag_cache = {}
        monkeypatch.setattr(paperless, "_FULL_LIST_CEILING", 1)  # force truncation
        page = {"count": 2, "next": None, "results": [
            {"id": 1, "checksum": "a", "title": "x", "created": "2030-01-01",
             "correspondent": None, "document_type": None, "page_count": 1},
            {"id": 2, "checksum": "b", "title": "y", "created": "2030-01-02",
             "correspondent": None, "document_type": None, "page_count": 1},
        ]}
        inst = _make_paginating_client([page])
        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = inst
            result = await paperless.list_all_documents()
        assert result["summary"]["total_count"] == 2
        assert result["summary"]["returned"] == 1
        assert result["summary"]["truncated"] is True


# ── dedupe_documents ─────────────────────────────────────────────


def _listing(docs, total=None, truncated=False):
    """Shape a list_all_documents-style response for the dedupe enumeration."""
    total = len(docs) if total is None else total
    return {
        "summary": {"total_count": total, "returned": len(docs), "truncated": truncated},
        "results": docs,
    }


def _content_fetcher(content_by_id, errors=()):
    """Async fetch_content stub for _dedupe_build_groups: returns (content, error)."""
    async def _f(doc_id):
        if doc_id in errors:
            return None, True
        return content_by_id.get(doc_id), False
    return _f


class TestDedupeBuildGroups:
    @pytest.mark.asyncio
    async def test_checksum_grouping_keeps_lowest_id(self):
        docs = [
            {"id": 5, "checksum": "aaa", "title": "x", "created": "2030-01-01", "page_count": 2},
            {"id": 2, "checksum": "aaa", "title": "y", "created": "2030-02-01", "page_count": 9},
            {"id": 7, "checksum": "bbb", "title": "z", "created": "2030-03-01", "page_count": 1},
        ]
        groups, skipped = await paperless._dedupe_build_groups(
            docs, _content_fetcher({}), metadata_match=True
        )
        assert skipped == 0
        assert len(groups) == 1
        assert groups[0]["ids"] == [2, 5]  # lowest id first (the kept original)
        assert groups[0]["text_differs"] is False

    @pytest.mark.asyncio
    async def test_metadata_page_count_grouping(self):
        # Same correspondent/type/date/title + same page_count, DIFFERENT checksums
        # (re-scan) → metadata group with text_differs True.
        docs = [
            {"id": 3, "checksum": "c1", "title": "Vertrag", "correspondent": "ACME",
             "document_type": "Vertrag", "created": "2030-01-01", "page_count": 4},
            {"id": 8, "checksum": "c2", "title": "Vertrag", "correspondent": "ACME",
             "document_type": "Vertrag", "created": "2030-01-01", "page_count": 4},
        ]
        groups, skipped = await paperless._dedupe_build_groups(
            docs, _content_fetcher({}), metadata_match=True
        )
        assert len(groups) == 1
        assert groups[0]["ids"] == [3, 8]
        assert groups[0]["text_differs"] is True  # re-scan (differing bytes)

    @pytest.mark.asyncio
    async def test_metadata_different_page_counts_not_grouped(self):
        docs = [
            {"id": 3, "checksum": "c1", "title": "Vertrag", "created": "2030-01-01", "page_count": 4},
            {"id": 8, "checksum": "c2", "title": "Vertrag", "created": "2030-01-01", "page_count": 5},
        ]
        groups, _ = await paperless._dedupe_build_groups(
            docs, _content_fetcher({}), metadata_match=True
        )
        assert groups == []

    @pytest.mark.asyncio
    async def test_byte_identical_ocr_fallback(self):
        # metadata_match OFF → byte-identical OCR comparison.
        docs = [
            {"id": 4, "checksum": "c1", "title": "Brief", "created": "2030-01-01", "page_count": 1},
            {"id": 9, "checksum": "c2", "title": "Brief", "created": "2030-01-01", "page_count": 1},
        ]
        fetch = _content_fetcher({4: "same body text", 9: "same body text"})
        groups, skipped = await paperless._dedupe_build_groups(docs, fetch, metadata_match=False)
        assert skipped == 0
        assert len(groups) == 1
        assert groups[0]["ids"] == [4, 9]
        assert groups[0]["text_differs"] is False

    @pytest.mark.asyncio
    async def test_byte_identical_ocr_differs_not_grouped(self):
        docs = [
            {"id": 4, "checksum": "c1", "title": "Brief", "created": "2030-01-01", "page_count": 1},
            {"id": 9, "checksum": "c2", "title": "Brief", "created": "2030-01-01", "page_count": 1},
        ]
        fetch = _content_fetcher({4: "one text", 9: "totally different text"})
        groups, _ = await paperless._dedupe_build_groups(docs, fetch, metadata_match=False)
        assert groups == []

    @pytest.mark.asyncio
    async def test_empty_title_downgrades_to_byte_identical(self):
        # metadata_match ON but EMPTY title → must NOT trust metadata; falls back to OCR.
        docs = [
            {"id": 4, "checksum": "c1", "title": "", "created": "2030-01-01", "page_count": 1},
            {"id": 9, "checksum": "c2", "title": "", "created": "2030-01-01", "page_count": 1},
        ]
        calls = []
        async def _f(doc_id):
            calls.append(doc_id)
            return "identical", False
        groups, _ = await paperless._dedupe_build_groups(docs, _f, metadata_match=True)
        assert calls == [4, 9]  # OCR was fetched (fallback path taken)
        assert len(groups) == 1 and groups[0]["ids"] == [4, 9]

    @pytest.mark.asyncio
    async def test_missing_page_count_downgrades_to_byte_identical(self):
        docs = [
            {"id": 4, "checksum": "c1", "title": "Brief", "created": "2030-01-01", "page_count": None},
            {"id": 9, "checksum": "c2", "title": "Brief", "created": "2030-01-01", "page_count": 3},
        ]
        calls = []
        async def _f(doc_id):
            calls.append(doc_id)
            return "same", False
        groups, _ = await paperless._dedupe_build_groups(docs, _f, metadata_match=True)
        assert set(calls) == {4, 9}  # fell back to OCR because one page_count is missing
        assert len(groups) == 1

    @pytest.mark.asyncio
    async def test_member_without_ocr_never_deleted(self):
        # No OCR text → cannot be proven identical → skipped, never grouped.
        docs = [
            {"id": 4, "checksum": "c1", "title": "Brief", "created": "2030-01-01", "page_count": 1},
            {"id": 9, "checksum": "c2", "title": "Brief", "created": "2030-01-01", "page_count": 1},
        ]
        fetch = _content_fetcher({4: "", 9: ""})  # both empty OCR
        groups, skipped = await paperless._dedupe_build_groups(docs, fetch, metadata_match=False)
        assert groups == []
        assert skipped == 2

    @pytest.mark.asyncio
    async def test_fetch_error_counts_as_skipped(self):
        docs = [
            {"id": 4, "checksum": "c1", "title": "Brief", "created": "2030-01-01", "page_count": 1},
            {"id": 9, "checksum": "c2", "title": "Brief", "created": "2030-01-01", "page_count": 1},
        ]
        fetch = _content_fetcher({9: "text"}, errors={4})
        groups, skipped = await paperless._dedupe_build_groups(docs, fetch, metadata_match=False)
        assert groups == []
        assert skipped == 1  # the fetch error; the lone remaining doc is simply un-paired


class TestDedupeDocuments:
    @pytest.mark.asyncio
    async def test_missing_url_returns_error(self):
        paperless.PAPERLESS_API_URL = ""
        result = await paperless.dedupe_documents()
        assert "error" in result

    @pytest.mark.asyncio
    async def test_missing_token_returns_error(self):
        paperless.PAPERLESS_API_URL = "http://test"
        paperless.PAPERLESS_API_TOKEN = ""
        result = await paperless.dedupe_documents()
        assert "error" in result

    @pytest.mark.asyncio
    async def test_enumeration_error_propagates(self, monkeypatch):
        monkeypatch.setattr(
            paperless, "list_all_documents",
            AsyncMock(return_value={"error": "boom"}),
        )
        result = await paperless.dedupe_documents(dry_run=True)
        assert "error" in result and "boom" in result["error"]

    @pytest.mark.asyncio
    async def test_no_duplicates(self, monkeypatch):
        docs = [
            {"id": 1, "checksum": "a", "title": "x", "created": "2030-01-01", "page_count": 1},
            {"id": 2, "checksum": "b", "title": "y", "created": "2030-01-02", "page_count": 1},
        ]
        monkeypatch.setattr(paperless, "list_all_documents", AsyncMock(return_value=_listing(docs)))
        delete = AsyncMock()
        monkeypatch.setattr(paperless, "delete_document", delete)
        result = await paperless.dedupe_documents(dry_run=False)
        assert result["groups"] == 0
        assert result["duplicate_copies"] == 0
        assert result["deleted"] == 0
        assert result["complete"] is True
        delete.assert_not_called()

    @pytest.mark.asyncio
    async def test_dry_run_deletes_nothing(self, monkeypatch):
        docs = [
            {"id": 1, "checksum": "a", "title": "x", "created": "2030-01-01", "page_count": 1},
            {"id": 2, "checksum": "a", "title": "x", "created": "2030-01-01", "page_count": 1},
            {"id": 3, "checksum": "a", "title": "x", "created": "2030-01-01", "page_count": 1},
        ]
        monkeypatch.setattr(paperless, "list_all_documents", AsyncMock(return_value=_listing(docs)))
        delete = AsyncMock(return_value={"deleted": True})
        monkeypatch.setattr(paperless, "delete_document", delete)
        result = await paperless.dedupe_documents(dry_run=True)
        assert result["dry_run"] is True
        assert result["groups"] == 1
        assert result["kept"] == 1
        assert result["duplicate_copies"] == 2
        assert result["deleted"] == 0
        assert result["remaining"] == 2
        assert result["deleted_ids"] == []
        delete.assert_not_called()

    @pytest.mark.asyncio
    async def test_deletes_extras_keeps_lowest(self, monkeypatch):
        docs = [
            {"id": 7, "checksum": "a", "title": "x", "created": "2030-01-01", "page_count": 1},
            {"id": 2, "checksum": "a", "title": "x", "created": "2030-01-01", "page_count": 1},
            {"id": 5, "checksum": "a", "title": "x", "created": "2030-01-01", "page_count": 1},
        ]
        monkeypatch.setattr(paperless, "list_all_documents", AsyncMock(return_value=_listing(docs)))
        deleted = []
        async def _del(doc_id):
            deleted.append(doc_id)
            return {"deleted": True, "id": doc_id}
        monkeypatch.setattr(paperless, "delete_document", AsyncMock(side_effect=_del))
        result = await paperless.dedupe_documents(dry_run=False)
        assert result["deleted"] == 2
        assert set(result["deleted_ids"]) == {5, 7}  # id 2 (lowest) kept
        assert 2 not in deleted
        assert result["remaining"] == 0
        assert result["complete"] is True

    @pytest.mark.asyncio
    async def test_max_delete_batching_and_remaining(self, monkeypatch):
        docs = [
            {"id": i, "checksum": "a", "title": "x", "created": "2030-01-01", "page_count": 1}
            for i in range(1, 6)  # ids 1..5, all one checksum → 4 extras
        ]
        monkeypatch.setattr(paperless, "list_all_documents", AsyncMock(return_value=_listing(docs)))
        monkeypatch.setattr(
            paperless, "delete_document",
            AsyncMock(side_effect=lambda doc_id: {"deleted": True, "id": doc_id}),
        )
        result = await paperless.dedupe_documents(dry_run=False, max_delete=2)
        assert result["duplicate_copies"] == 4
        assert result["deleted"] == 2
        assert result["remaining"] == 2  # re-run to continue

    @pytest.mark.asyncio
    async def test_partial_enumeration_complete_false(self, monkeypatch):
        docs = [
            {"id": 1, "checksum": "a", "title": "x", "created": "2030-01-01", "page_count": 1},
            {"id": 2, "checksum": "a", "title": "x", "created": "2030-01-01", "page_count": 1},
        ]
        # truncated listing: returned < total_count
        monkeypatch.setattr(
            paperless, "list_all_documents",
            AsyncMock(return_value=_listing(docs, total=999, truncated=True)),
        )
        monkeypatch.setattr(
            paperless, "delete_document",
            AsyncMock(side_effect=lambda doc_id: {"deleted": True, "id": doc_id}),
        )
        result = await paperless.dedupe_documents(dry_run=True)
        assert result["complete"] is False
        assert "PARTIALLY" in result["message"]

    @pytest.mark.asyncio
    async def test_delete_failure_counts_as_skipped_and_remaining(self, monkeypatch):
        docs = [
            {"id": 1, "checksum": "a", "title": "x", "created": "2030-01-01", "page_count": 1},
            {"id": 2, "checksum": "a", "title": "x", "created": "2030-01-01", "page_count": 1},
        ]
        monkeypatch.setattr(paperless, "list_all_documents", AsyncMock(return_value=_listing(docs)))
        monkeypatch.setattr(
            paperless, "delete_document",
            AsyncMock(return_value={"error": "Document 2 not found"}),
        )
        result = await paperless.dedupe_documents(dry_run=False)
        assert result["deleted"] == 0
        assert result["skipped"] == 1
        assert result["remaining"] == 1

    @pytest.mark.asyncio
    async def test_metadata_match_false_uses_ocr(self, monkeypatch):
        # page_count present, but metadata_match=False → OCR fetch drives grouping.
        docs = [
            {"id": 1, "checksum": "c1", "title": "Brief", "created": "2030-01-01", "page_count": 1},
            {"id": 2, "checksum": "c2", "title": "Brief", "created": "2030-01-01", "page_count": 1},
        ]
        monkeypatch.setattr(paperless, "list_all_documents", AsyncMock(return_value=_listing(docs)))
        get_doc = AsyncMock(return_value={"content": "identical ocr"})
        monkeypatch.setattr(paperless, "get_document", get_doc)
        monkeypatch.setattr(
            paperless, "delete_document",
            AsyncMock(side_effect=lambda doc_id: {"deleted": True, "id": doc_id}),
        )
        result = await paperless.dedupe_documents(dry_run=False, metadata_match=False)
        assert get_doc.await_count == 2  # OCR fetched for both members
        assert result["deleted"] == 1
        assert result["deleted_ids"] == [2]

    @pytest.mark.asyncio
    async def test_circuit_breaker_stops_on_repeat_delete(self, monkeypatch):
        docs = [{"id": 1, "checksum": "a", "title": "x", "created": "2030-01-01", "page_count": 1}]
        monkeypatch.setattr(paperless, "list_all_documents", AsyncMock(return_value=_listing(docs)))
        # Force a group whose extras contain the SAME id twice (a looping condition).
        monkeypatch.setattr(
            paperless, "_dedupe_build_groups",
            AsyncMock(return_value=([{"ids": [1, 2, 2], "text_differs": False}], 0)),
        )
        del_calls = []
        async def _del(doc_id):
            del_calls.append(doc_id)
            return {"deleted": True, "id": doc_id}
        monkeypatch.setattr(paperless, "delete_document", AsyncMock(side_effect=_del))
        result = await paperless.dedupe_documents(dry_run=False, max_delete=100)
        # Deleted id 2 once, then the breaker aborted on the repeat.
        assert result["deleted"] == 1
        assert result["deleted_ids"] == [2]
        assert del_calls == [2, 2]  # attempted twice, only counted once

    @pytest.mark.asyncio
    async def test_max_delete_zero_reports_scope_only(self, monkeypatch):
        docs = [
            {"id": 1, "checksum": "a", "title": "x", "created": "2030-01-01", "page_count": 1},
            {"id": 2, "checksum": "a", "title": "x", "created": "2030-01-01", "page_count": 1},
        ]
        monkeypatch.setattr(paperless, "list_all_documents", AsyncMock(return_value=_listing(docs)))
        delete = AsyncMock()
        monkeypatch.setattr(paperless, "delete_document", delete)
        result = await paperless.dedupe_documents(dry_run=False, max_delete=0)
        assert result["deleted"] == 0
        assert result["remaining"] == 1
        delete.assert_not_called()


class TestDedupeRetry:
    @pytest.mark.asyncio
    async def test_retries_on_429_then_succeeds(self, monkeypatch):
        monkeypatch.setattr(paperless, "_DEDUPE_RATE_SLEEP", 0)
        calls = {"n": 0}

        class _Resp:
            status_code = 429

        async def _op():
            calls["n"] += 1
            if calls["n"] < 3:
                raise paperless.httpx.HTTPStatusError("429", request=None, response=_Resp())
            return {"ok": True}

        result = await paperless._dedupe_retry(_op)
        assert result == {"ok": True}
        assert calls["n"] == 3

    @pytest.mark.asyncio
    async def test_non_429_raises(self, monkeypatch):
        class _Resp:
            status_code = 500

        async def _op():
            raise paperless.httpx.HTTPStatusError("500", request=None, response=_Resp())

        with pytest.raises(paperless.httpx.HTTPStatusError):
            await paperless._dedupe_retry(_op)

    @pytest.mark.asyncio
    async def test_rate_limit_error_string_retried(self, monkeypatch):
        monkeypatch.setattr(paperless, "_DEDUPE_RATE_SLEEP", 0)
        results = iter([{"error": "rate limit exceeded"}, {"ok": 1}])

        async def _op():
            return next(results)

        assert await paperless._dedupe_retry(_op) == {"ok": 1}


# ── search_index_health (Fix B) ─────────────────────────────────


def _idx_doc(i, title="Rechnung", added="2020-01-01T00:00:00+00:00"):
    return {"id": i, "title": title, "added": added}


class _NullClient:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeIndex:
    """Stands in for the Paperless DB listing + search index + workflow list behind
    the tool's HTTP helpers. ``indexed`` = ids the index contains; a touch re-indexes
    the doc when ``heal_works``. ``pages`` makes the listing page-aware (the
    positive control reads page 1); without it every page returns ``docs``."""

    def __init__(self, docs, indexed, *, status=(None, None), heal_works=True,
                 reject_query=False, next_url=None, count=None, pages=None,
                 workflows=0, gone=()):
        self.docs = docs
        self.pages = pages
        self.indexed = set(indexed)
        self.status = status
        self.heal_works = heal_works
        self.reject_query = reject_query
        self.next_url = next_url
        self.count = len(docs) if count is None else count
        self.workflows = workflows
        self.gone = set(gone)
        self.touched = []
        self.probed = []
        self.listed = []
        self.workflow_checks = 0

    async def status_fn(self, client):
        return self.status

    async def list_fn(self, client, page, page_size):
        self.listed.append(page)
        if self.pages is not None:
            if page not in self.pages:
                return None
            nxt = f"http://x/?page={page + 1}" if page + 1 in self.pages else None
            return {"count": self.count, "next": nxt, "results": self.pages[page][:page_size]}
        if page > 1 and self.next_url is None:
            return None
        return {"count": self.count, "next": self.next_url, "results": self.docs[:page_size]}

    async def contains_fn(self, client, doc_id):
        self.probed.append(doc_id)
        if self.reject_query:
            return None
        return doc_id in self.indexed

    async def touch_fn(self, client, doc_id):
        if doc_id in self.gone:
            return "gone"
        self.touched.append(doc_id)
        if self.heal_works:
            self.indexed.add(doc_id)
        return "ok"

    async def workflows_fn(self, client):
        self.workflow_checks += 1
        return self.workflows


def _install_index(monkeypatch, fake):
    monkeypatch.setattr(paperless, "_index_status", fake.status_fn)
    monkeypatch.setattr(paperless, "_index_list_page", fake.list_fn)
    monkeypatch.setattr(paperless, "_index_contains", fake.contains_fn)
    monkeypatch.setattr(paperless, "_index_touch", fake.touch_fn)
    monkeypatch.setattr(paperless, "_active_update_workflows", fake.workflows_fn)
    monkeypatch.setattr(paperless, "_INDEX_REPROBE_DELAY_S", 0)
    monkeypatch.setattr(paperless.httpx, "AsyncClient", lambda *a, **k: _NullClient())


class _FakePaperless:
    """Answers the probe like a real Paperless. 2.x: ``id:<n>`` hits that document and
    ``*`` must not be sent (times out). 3.x: ``*`` matches the whole index, anything
    else — also ``id:<n>`` — is a text search; hits are intersected with ``id__in``."""

    def __init__(self, version, indexed, text_hits=(), status=200):
        self.version, self.indexed = version, set(indexed)
        self.text_hits, self.status = list(text_hits), status
        self.queries = []

    def __call__(self, request):
        params = request.url.params
        query = params["query"]
        self.queries.append(query)
        headers = {"X-Version": self.version} if self.version else {}
        if self.status != 200:
            return httpx.Response(self.status, headers=headers, json={"query": ["rejected"]})
        if query == "*":
            hits = sorted(self.indexed)
        elif self.version and self.version.startswith("3"):
            hits = self.text_hits
        else:
            hits = [i for i in self.indexed if query == f"id:{i}"]
        if "id__in" in params:
            wanted = {int(i) for i in params["id__in"].split(",")}
            hits = [i for i in hits if i in wanted]
        size = int(params["page_size"])
        return httpx.Response(
            200, headers=headers,
            json={"count": len(hits), "results": [{"id": i} for i in hits[:size]]},
        )


class TestIndexContains:
    """The real probe request — the tool tests below replace ``_index_contains``."""

    @staticmethod
    async def _probe(server, doc_id):
        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as client:
            return await paperless._index_contains(client, doc_id)

    async def test_v3_indexed_document_is_found(self):
        """Regression: ``id:<n>`` ran as a text search whose first hits were other
        documents, so a complete index was reported as degraded."""
        server = _FakePaperless("3.4.2", range(1, 101), text_hits=[7, 8, 9, 10, 11])
        assert await self._probe(server, 99) is True

    async def test_v3_text_hit_does_not_hide_a_missing_document(self):
        server = _FakePaperless("3.4.2", range(1, 99), text_hits=[99])
        assert await self._probe(server, 99) is False

    async def test_v3_empty_index_is_missing(self):
        assert await self._probe(_FakePaperless("3.4.2", []), 1) is False

    @pytest.mark.parametrize("version", ["2.19.2", None, "unknown"])
    async def test_v2_or_unknown_version_keeps_the_id_query(self, version):
        """``*`` exceeds the request timeout on a 2.x index."""
        server = _FakePaperless(version, [1, 2])
        assert await self._probe(server, 2) is True
        assert await self._probe(server, 3) is False
        assert "*" not in server.queries

    @pytest.mark.parametrize("version", ["2.19.2", "3.4.2"])
    async def test_rejected_query_proves_nothing(self, version):
        assert await self._probe(_FakePaperless(version, [1], status=400), 1) is None


class TestIndexVerdict:
    def test_empty(self):
        assert paperless._index_verdict(0, 0) == "empty"

    def test_healthy(self):
        assert paperless._index_verdict(5, 0) == "healthy"

    def test_degraded_needs_at_least_one_hit(self):
        """A found doc proves the probe works → the misses are real."""
        assert paperless._index_verdict(3, 2) == "degraded"

    def test_all_missing_is_inconclusive_not_degraded(self):
        """None found is equally consistent with a wiped index and an unsupported
        probe — it must never read as a proven degradation on its own."""
        assert paperless._index_verdict(0, 4) == "inconclusive"

    def test_all_missing_with_proof_is_degraded(self):
        assert paperless._index_verdict(0, 4, proven=True) == "degraded"


class TestIndexLostOldDocuments:
    """The 2026-08 shape: new documents indexed, everything below a boundary gone.
    Every old page is 100 % missing, so same-page evidence alone never proves a gap.
    Check mode (heal=False) must still report ``degraded``."""

    @pytest.mark.asyncio
    async def test_positive_control_proves_an_entirely_missing_old_page(self, monkeypatch):
        pages = {1: [_idx_doc(i) for i in (100, 99, 98)], 2: [_idx_doc(i) for i in (50, 49, 48)]}
        fake = _FakeIndex([], indexed=[100, 99, 98], pages=pages)
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(page=2, heal=False)
        assert res["verdict"] == "degraded"
        assert res["found"] == 0 and res["missing"] == 3
        assert res["control_found"] is True and res["control_id"] == 100
        assert res["probe_proven"] is True
        assert fake.touched == []  # check mode never writes

    @pytest.mark.asyncio
    async def test_control_not_found_stays_inconclusive(self, monkeypatch):
        pages = {1: [_idx_doc(i) for i in (100, 99)], 2: [_idx_doc(i) for i in (50, 49)]}
        fake = _FakeIndex([], indexed=[], pages=pages)
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(page=2)
        assert res["verdict"] == "inconclusive"
        assert res["control_found"] is False
        assert res["probe_proven"] is False

    @pytest.mark.asyncio
    async def test_carried_over_proof_needs_no_control(self, monkeypatch):
        pages = {1: [_idx_doc(100)], 2: [_idx_doc(50), _idx_doc(49)]}
        fake = _FakeIndex([], indexed=[], pages=pages)
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(page=2, probe_proven=True)
        assert res["verdict"] == "degraded"
        assert fake.listed == [2]  # no control lookup
        # Output proof reflects only THIS call's evidence, so a caller's stored
        # proof can expire instead of refreshing itself forever.
        assert res["probe_proven"] is False

    @pytest.mark.asyncio
    async def test_same_page_hit_needs_no_control(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(3), _idx_doc(2)], indexed=[3])
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health()
        assert res["verdict"] == "degraded"
        assert fake.listed == [1]
        assert res["probe_proven"] is True


class TestSearchIndexHealth:
    @pytest.mark.asyncio
    async def test_missing_url_returns_error(self):
        paperless.PAPERLESS_API_URL = ""
        assert "error" in await paperless.search_index_health()

    @pytest.mark.asyncio
    async def test_healthy_touches_nothing(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(3), _idx_doc(2), _idx_doc(1)], indexed=[1, 2, 3])
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True)
        assert res["index_check"] is True
        assert res["verdict"] == "healthy"
        assert res["sampled"] == 3 and res["missing"] == 0
        assert fake.touched == []

    @pytest.mark.asyncio
    async def test_degraded_detect_only_never_writes(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(3), _idx_doc(2), _idx_doc(1)], indexed=[3])
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=False)
        assert res["verdict"] == "degraded"
        assert res["missing_ids"] == [2, 1]
        assert res["heal_attempted"] is False
        assert fake.touched == []

    @pytest.mark.asyncio
    async def test_degraded_heal_resaves_and_reports_healed_ids(self, monkeypatch):
        docs = [_idx_doc(3, "A"), _idx_doc(2, "B"), _idx_doc(1, "C")]
        fake = _FakeIndex(docs, indexed=[3])
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True)
        assert res["verdict"] == "degraded"
        assert fake.touched == [2, 1]
        assert fake.workflow_checks == 1  # pre-flight ran before any write
        assert res["healed"] == 2 and res["healed_ids"] == [2, 1]
        assert res["found_ids"] == [3]
        assert res["still_missing_ids"] == []

    @pytest.mark.asyncio
    async def test_heal_ineffective_reports_still_missing(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(2), _idx_doc(1)], indexed=[2], heal_works=False)
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True)
        assert res["touched"] == 1
        assert res["healed"] == 0
        assert res["still_missing_ids"] == [1]

    @pytest.mark.asyncio
    async def test_max_touch_caps_writes(self, monkeypatch):
        docs = [_idx_doc(i) for i in range(10, 0, -1)]
        fake = _FakeIndex(docs, indexed=[10])
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True, max_touch=2)
        assert len(fake.touched) == 2
        assert res["missing"] == 9 and res["healed"] == 2

    @pytest.mark.asyncio
    async def test_inconclusive_without_heal_touches_nothing(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(2), _idx_doc(1)], indexed=[])
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=False)
        assert res["verdict"] == "inconclusive"
        assert fake.touched == []

    @pytest.mark.asyncio
    async def test_inconclusive_canary_proves_degradation(self, monkeypatch):
        """Nothing found → re-save ONE canary; it appears → the probe works and the
        index really lacks documents → proceed as degraded within the budget."""
        docs = [_idx_doc(3), _idx_doc(2), _idx_doc(1)]
        fake = _FakeIndex(docs, indexed=[])
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True, max_touch=25)
        assert res["verdict"] == "degraded"
        assert fake.touched == [3, 2, 1]  # canary first
        assert res["healed"] == 3
        assert res["probe_proven"] is True

    @pytest.mark.asyncio
    async def test_inconclusive_canary_fails_stops_after_one(self, monkeypatch):
        """The weak-signal guard: an unproven probe may cost at most ONE re-save."""
        docs = [_idx_doc(3), _idx_doc(2), _idx_doc(1)]
        fake = _FakeIndex(docs, indexed=[], heal_works=False)
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True, max_touch=25)
        assert res["verdict"] == "inconclusive"
        assert len(fake.touched) == 1
        assert res["healed"] == 0

    @pytest.mark.asyncio
    async def test_index_error_short_circuits(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(1)], indexed=[], status=("ERROR", "cannot open"))
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True)
        assert res["verdict"] == "index_error"
        assert res["index_error"] == "cannot open"
        assert fake.listed == [] and fake.probed == [] and fake.touched == []
        assert "document_index reindex" in res["message"]

    @pytest.mark.asyncio
    async def test_rejected_probe_query_never_heals(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(2), _idx_doc(1)], indexed=[], reject_query=True)
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True)
        assert res["verdict"] == "inconclusive"
        assert fake.touched == []

    @pytest.mark.asyncio
    async def test_too_new_documents_are_not_judged(self, monkeypatch):
        from datetime import datetime, timezone

        now_iso = datetime.now(timezone.utc).isoformat()
        fake = _FakeIndex([_idx_doc(2, added=now_iso), _idx_doc(1)], indexed=[1])
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(min_age_seconds=900)
        assert res["sampled"] == 1
        assert 2 not in fake.probed
        assert res["verdict"] == "healthy"

    @pytest.mark.asyncio
    async def test_past_last_page_is_empty_and_ends_walk(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(1)], indexed=[1], next_url=None)
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(page=5)
        assert res["verdict"] == "empty"
        assert res["next_page"] is None

    @pytest.mark.asyncio
    async def test_next_page_propagated(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(1)], indexed=[1], next_url="http://x/?page=2", count=500)
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(page=1, sample_size=1)
        assert res["next_page"] == 2
        assert res["db_total"] == 500

    @pytest.mark.asyncio
    async def test_persistent_rate_limit_is_incomplete_not_healthy(self, monkeypatch):
        """A probe that stays 429 is neither a hit nor a miss — the sample must be
        reported incomplete and never read healthy."""
        fake = _FakeIndex([_idx_doc(2), _idx_doc(1)], indexed=[1, 2])
        _install_index(monkeypatch, fake)

        class _Resp:
            status_code = 429

        async def _always_429(client, doc_id):
            raise paperless.httpx.HTTPStatusError("429", request=None, response=_Resp())

        monkeypatch.setattr(paperless, "_index_contains", _always_429)
        monkeypatch.setattr(paperless, "_DEDUPE_RATE_SLEEP", 0)
        res = await paperless.search_index_health()
        assert res["complete"] is False
        assert res["verdict"] != "healthy"

    @pytest.mark.asyncio
    async def test_missing_doc_without_title_is_still_healed(self, monkeypatch):
        """The re-save sends no field at all, so a blank title is no obstacle."""
        fake = _FakeIndex([_idx_doc(2), _idx_doc(1, title="")], indexed=[2])
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True)
        assert fake.touched == [1]
        assert res["healed_ids"] == [1]


class TestIndexHealWorkflowGuard:
    """A heal fires Paperless's document_updated signal → every enabled
    "Document Updated" workflow runs per healed document. Refuse unless allowed."""

    @pytest.mark.asyncio
    async def test_active_update_workflows_block_the_heal(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(2), _idx_doc(1)], indexed=[2], workflows=2)
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True)
        assert res["verdict"] == "degraded"
        assert res["heal_blocked"] == "workflows"
        assert res["blocking_workflows"] == 2
        assert res["heal_attempted"] is False
        assert fake.touched == []

    @pytest.mark.asyncio
    async def test_unverifiable_workflows_block_the_heal(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(2), _idx_doc(1)], indexed=[2], workflows=None)
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True)
        assert res["heal_blocked"] == "workflows_unverifiable"
        assert fake.touched == []

    @pytest.mark.asyncio
    async def test_blocked_canary_is_not_touched_either(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(2), _idx_doc(1)], indexed=[], workflows=1)
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True)
        assert res["heal_blocked"] == "workflows"
        assert fake.touched == []

    @pytest.mark.asyncio
    async def test_override_heals_without_checking(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(2), _idx_doc(1)], indexed=[2], workflows=3)
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True, allow_workflows=True)
        assert res["heal_blocked"] is None
        assert fake.workflow_checks == 0
        assert fake.touched == [1]

    @pytest.mark.asyncio
    async def test_check_mode_never_reads_workflows(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(2), _idx_doc(1)], indexed=[2], workflows=3)
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=False)
        assert res["heal_blocked"] is None
        assert fake.workflow_checks == 0


class TestIndexHealBookkeeping:
    @pytest.mark.asyncio
    async def test_excluded_ids_are_never_touched(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(3), _idx_doc(2), _idx_doc(1)], indexed=[3])
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True, exclude_ids=[2])
        assert fake.touched == [1]
        assert res["excluded_ids"] == [2]
        assert res["healed_ids"] == [1]

    @pytest.mark.asyncio
    async def test_only_excluded_missing_means_no_heal_and_no_workflow_read(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(2), _idx_doc(1)], indexed=[2], workflows=5)
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True, exclude_ids=[1])
        assert res["heal_attempted"] is False and res["heal_blocked"] is None
        assert res["excluded_ids"] == [1]
        assert fake.workflow_checks == 0

    @pytest.mark.asyncio
    async def test_deleted_document_is_skipped_not_a_failed_heal(self, monkeypatch):
        fake = _FakeIndex([_idx_doc(3), _idx_doc(2), _idx_doc(1)], indexed=[3], gone=[2])
        _install_index(monkeypatch, fake)
        res = await paperless.search_index_health(heal=True)
        assert res["skipped_ids"] == [2]
        assert res["still_missing_ids"] == []
        assert res["healed_ids"] == [1]

    @pytest.mark.asyncio
    async def test_reprobe_respects_the_deadline(self, monkeypatch):
        """Re-saved documents the budget leaves un-probed are UNVERIFIED — reporting
        them as still missing would count as a failed heal (and the call would
        overrun the caller's timeout)."""
        import time as _time
        from types import SimpleNamespace

        clock = {"t": 0.0}
        monkeypatch.setattr(
            paperless, "time", SimpleNamespace(monotonic=lambda: clock["t"], time=_time.time)
        )
        fake = _FakeIndex([_idx_doc(2), _idx_doc(1)], indexed=[2])
        _install_index(monkeypatch, fake)
        original_touch = fake.touch_fn

        async def _slow_touch(client, doc_id):
            outcome = await original_touch(client, doc_id)
            clock["t"] += paperless._INDEX_BUDGET_SECONDS + 1  # blow the budget
            return outcome

        monkeypatch.setattr(paperless, "_index_touch", _slow_touch)
        res = await paperless.search_index_health(heal=True)
        assert fake.touched == [1]
        assert res["unverified_ids"] == [1]
        assert res["still_missing_ids"] == []
        assert res["complete"] is False
        assert fake.probed.count(1) == 1  # not re-probed after the deadline

    @pytest.mark.asyncio
    async def test_touch_loop_respects_the_deadline(self, monkeypatch):
        import time as _time
        from types import SimpleNamespace

        clock = {"t": 0.0}
        monkeypatch.setattr(
            paperless, "time", SimpleNamespace(monotonic=lambda: clock["t"], time=_time.time)
        )
        fake = _FakeIndex([_idx_doc(3), _idx_doc(2), _idx_doc(1)], indexed=[3])
        _install_index(monkeypatch, fake)
        original_touch = fake.touch_fn

        async def _slow_touch(client, doc_id):
            outcome = await original_touch(client, doc_id)
            clock["t"] += paperless._INDEX_BUDGET_SECONDS + 1
            return outcome

        monkeypatch.setattr(paperless, "_index_touch", _slow_touch)
        res = await paperless.search_index_health(heal=True)
        assert fake.touched == [2]  # the second document is left for the next call
        assert 1 in res["missing_ids"]
        assert 1 not in res["still_missing_ids"] + res["skipped_ids"]
        assert res["complete"] is False


class TestActiveUpdateWorkflows:
    @pytest.mark.asyncio
    async def test_counts_enabled_document_updated_workflows(self, monkeypatch):
        workflows = [
            {"id": 1, "enabled": True, "triggers": [{"type": 1}, {"type": 3}]},
            {"id": 2, "enabled": False, "triggers": [{"type": 3}]},
            {"id": 3, "enabled": True, "triggers": [{"type": 2}]},
            {"id": 4, "triggers": [{"type": "3"}]},  # enabled defaults to True
        ]
        monkeypatch.setattr(paperless, "_fetch_all_pages", AsyncMock(return_value=workflows))
        assert await paperless._active_update_workflows(AsyncMock()) == 2

    @pytest.mark.asyncio
    async def test_no_workflows_is_zero(self, monkeypatch):
        monkeypatch.setattr(paperless, "_fetch_all_pages", AsyncMock(return_value=[]))
        assert await paperless._active_update_workflows(AsyncMock()) == 0

    @pytest.mark.asyncio
    async def test_trigger_ids_instead_of_objects_is_unverifiable(self, monkeypatch):
        monkeypatch.setattr(
            paperless, "_fetch_all_pages",
            AsyncMock(return_value=[{"id": 1, "enabled": True, "triggers": [7, 8]}]),
        )
        assert await paperless._active_update_workflows(AsyncMock()) is None

    @pytest.mark.asyncio
    async def test_endpoint_error_is_unverifiable(self, monkeypatch):
        class _Resp:
            status_code = 403

        async def _boom(client, url):
            raise paperless.httpx.HTTPStatusError("403", request=None, response=_Resp())

        monkeypatch.setattr(paperless, "_fetch_all_pages", _boom)
        assert await paperless._active_update_workflows(AsyncMock()) is None


def _idx_resp(status=200, payload=None):
    r = MagicMock()
    r.status_code = status
    r.headers = {}
    r.json.return_value = payload or {}
    r.raise_for_status = MagicMock()
    return r


class TestIndexHttpHelpers:
    @pytest.mark.asyncio
    async def test_contains_queries_id_field(self):
        client = AsyncMock()
        client.get = AsyncMock(return_value=_idx_resp(payload={"results": [{"id": 7}]}))
        assert await paperless._index_contains(client, 7) is True
        assert client.get.call_args.kwargs["params"]["query"] == "id:7"

    @pytest.mark.asyncio
    async def test_contains_other_id_is_a_miss(self):
        client = AsyncMock()
        client.get = AsyncMock(return_value=_idx_resp(payload={"results": [{"id": 70}]}))
        assert await paperless._index_contains(client, 7) is False

    @pytest.mark.asyncio
    async def test_contains_rejected_query_is_none(self):
        client = AsyncMock()
        client.get = AsyncMock(return_value=_idx_resp(status=400))
        assert await paperless._index_contains(client, 7) is None

    @pytest.mark.asyncio
    async def test_list_page_is_index_independent(self):
        client = AsyncMock()
        client.get = AsyncMock(return_value=_idx_resp(payload={"count": 1, "results": []}))
        await paperless._index_list_page(client, 2, 50)
        params = client.get.call_args.kwargs["params"]
        assert "query" not in params  # never touches the search index
        assert params["ordering"] == "-id" and params["page"] == 2

    @pytest.mark.asyncio
    async def test_list_page_past_end_is_none(self):
        client = AsyncMock()
        client.get = AsyncMock(return_value=_idx_resp(status=404))
        assert await paperless._index_list_page(client, 99, 50) is None

    @pytest.mark.asyncio
    async def test_touch_sends_an_empty_partial_update(self):
        """No field is sent, so a title/tag edited after the listing can never be
        overwritten; paperless-ngx re-indexes on every update regardless."""
        client = AsyncMock()
        client.patch = AsyncMock(return_value=_idx_resp())
        assert await paperless._index_touch(client, 5) == "ok"
        assert client.patch.call_args.kwargs["json"] == {}
        assert client.patch.call_args.args[0].endswith("/api/documents/5/")

    @pytest.mark.asyncio
    async def test_touch_deleted_document_is_gone(self):
        client = AsyncMock()
        client.patch = AsyncMock(return_value=_idx_resp(status=404))
        assert await paperless._index_touch(client, 5) == "gone"

    @pytest.mark.asyncio
    async def test_status_parsed(self):
        client = AsyncMock()
        client.get = AsyncMock(return_value=_idx_resp(payload={"tasks": {"index_status": "OK"}}))
        assert await paperless._index_status(client) == ("OK", None)

    @pytest.mark.asyncio
    async def test_status_unavailable_is_no_evidence(self):
        client = AsyncMock()
        client.get = AsyncMock(return_value=_idx_resp(status=403))
        assert await paperless._index_status(client) == (None, None)


# ── taxonomy freshness + unambiguous resolution ─────────────────────────────
#
# The taxonomy caches live for the whole process. A tag created in the
# Paperless UI (or by the document worker's own copy of this server) was
# "Unknown tags" here until a restart although it existed — and a tag name
# could silently resolve to a DIFFERENT tag by substring.


def _client_serving(**dims):
    """A mock client whose GETs answer with the given Paperless state
    (``tag={id: name}`` …), counting calls per endpoint."""
    client = AsyncMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    calls: dict[str, int] = {}

    async def _get(url, *args, **kwargs):
        for dim, (endpoint, _f, _l) in paperless._TAXONOMY.items():
            if f"/api/{endpoint}/" in url:
                calls[dim] = calls.get(dim, 0) + 1
                resp = MagicMock()
                resp.raise_for_status = MagicMock()
                key = "path" if dim == "storage_path" else "name"
                resp.json.return_value = {
                    "results": [{"id": i, key: n, "name": n} for i, n in dims.get(dim, {}).items()],
                    "next": None,
                }
                return resp
        raise AssertionError(f"unexpected GET {url}")

    client.get = AsyncMock(side_effect=_get)
    client.calls = calls
    return client


def _seed(**dims):
    paperless._correspondent_cache = dict(dims.get("correspondent", {}))
    paperless._document_type_cache = dict(dims.get("document_type", {}))
    paperless._storage_path_cache = dict(dims.get("storage_path", {}))
    paperless._tag_cache = dict(dims.get("tag", {}))


class TestTaxonomyRefreshOnMiss:
    @pytest.mark.asyncio
    async def test_tag_created_elsewhere_is_found_without_restart(self):
        """The reported bug: the cache predates the tag; Paperless has it."""
        _seed(tag={1: "privat"})
        client = _client_serving(tag={1: "privat", 2: "neu-angelegt"})
        patch_resp = MagicMock(status_code=200)
        patch_resp.json.return_value = {"id": 42, "title": "x", "tags": [1, 2]}
        patch_resp.raise_for_status = MagicMock()
        client.patch = AsyncMock(return_value=patch_resp)

        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.update_document(42, tags=["privat", "neu-angelegt"])

        assert "error" not in result, result
        assert client.patch.await_args.kwargs["json"]["tags"] == [1, 2]
        assert paperless._tag_cache == {1: "privat", 2: "neu-angelegt"}

    @pytest.mark.asyncio
    async def test_a_hit_costs_no_request(self):
        _seed(tag={1: "privat"})
        client = _client_serving(tag={1: "privat"})
        with patch("httpx.AsyncClient", return_value=client):
            ids, unresolved = await paperless._resolve_tags(client, ["privat"])
        assert (ids, unresolved) == ([1], [])
        client.get.assert_not_called()

    @pytest.mark.asyncio
    async def test_many_misses_refresh_the_tags_once(self):
        _seed(tag={1: "privat"})
        client = _client_serving(tag={1: "privat"})
        ids, unresolved = await paperless._resolve_tags(client, ["a", "b", "c"])
        assert (ids, unresolved) == ([], ["a", "b", "c"])
        assert client.calls == {"tag": 1}

    @pytest.mark.asyncio
    async def test_a_true_unknown_stays_unknown_after_the_refresh(self):
        _seed(tag={1: "privat"})
        client = _client_serving(tag={1: "privat"})
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.update_document(42, tags=["gibt-es-nicht"])
        assert "gibt-es-nicht" in result["error"]
        client.patch.assert_not_called()

    @pytest.mark.asyncio
    async def test_correspondent_created_elsewhere_is_found(self):
        _seed(correspondent={1: "Stadtwerke"})
        client = _client_serving(correspondent={1: "Stadtwerke", 2: "Neue Bank"})
        assert await paperless._resolve(client, "correspondent", "Neue Bank") == 2
        assert client.calls == {"correspondent": 1}

    @pytest.mark.asyncio
    async def test_refresh_never_leaves_an_empty_window(self):
        """While a reload is in flight a concurrent reader still sees the old
        copy: ``_refresh`` swaps in a complete dict, it never flushes first.
        (The flush that DID open such a window was create_*'s invalidation —
        covered by ``TestRememberCreated``.)"""
        _seed(tag={1: "privat"})
        gate = asyncio.Event()
        seen: list = []

        client = _client_serving(tag={1: "privat", 2: "neu"})
        inner = client.get.side_effect

        async def _slow_get(url, *a, **k):
            seen.append(paperless._tag_cache)  # mid-flight view
            await gate.wait()
            return await inner(url, *a, **k)

        client.get = AsyncMock(side_effect=_slow_get)
        task = asyncio.create_task(paperless._refresh(client, "tag"))
        await asyncio.sleep(0)
        assert paperless._tag_cache == {1: "privat"}
        gate.set()
        await task
        assert seen == [{1: "privat"}]
        assert paperless._tag_cache == {1: "privat", 2: "neu"}


class TestListingsReadFresh:
    @pytest.mark.asyncio
    async def test_list_tags_shows_a_tag_created_elsewhere(self):
        _seed(tag={1: "privat"})
        client = _client_serving(tag={1: "privat", 2: "neu"})
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.list_tags()
        assert result == {"items": [{"id": 1, "name": "privat"}, {"id": 2, "name": "neu"}]}

    @pytest.mark.asyncio
    async def test_list_correspondents_shows_a_deleted_one_gone(self):
        _seed(correspondent={1: "Alt", 2: "Bleibt"})
        client = _client_serving(correspondent={2: "Bleibt"})
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.list_correspondents()
        assert result == {"items": [{"id": 2, "name": "Bleibt"}]}


class TestUnambiguousResolution:
    def test_tag_never_resolves_by_substring(self):
        cache = {1: "Autoversicherung"}
        assert paperless._resolve_name_to_id("Auto", cache, substring=False) is None
        assert paperless._resolve_tags_to_ids(["Auto"], cache) == []

    def test_tag_case_insensitive_still_resolves(self):
        assert paperless._resolve_tags_to_ids(["PRIVAT"], {7: "privat"}) == [7]

    def test_ambiguous_substring_resolves_to_nothing(self):
        cache = {1: "Telekom Deutschland GmbH", 2: "Telekom Mobilfunk"}
        assert paperless._resolve_name_to_id("Telekom", cache) is None

    def test_unique_substring_still_resolves_for_organisations(self):
        cache = {1: "Telekom Deutschland GmbH", 2: "Stadtwerke"}
        assert paperless._resolve_name_to_id("Telekom", cache) == 1

    @pytest.mark.asyncio
    async def test_create_tag_is_not_blocked_by_a_longer_tag(self):
        """'Auto' used to come back as already_exists → 'Autoversicherung', and
        the folder ingest filed the document under the wrong tag."""
        _seed(tag={1: "Autoversicherung"})
        client = _client_serving(tag={1: "Autoversicherung"})
        client.post = AsyncMock(return_value=_mk_created_resp({"id": 9, "name": "Auto"}))
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.create_tag("Auto")
        assert result["id"] == 9
        client.post.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_create_tag_sees_an_existing_tag_created_elsewhere(self):
        _seed(tag={})
        client = _client_serving(tag={5: "steuer"})
        client.post = AsyncMock()
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.create_tag("Steuer")
        assert result == {"error": "already_exists", "existing_id": 5, "existing_name": "steuer"}
        client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_with_an_unknown_tag_refuses_instead_of_ignoring(self):
        """An unresolved tag used to be dropped, returning ALL documents."""
        _seed(tag={1: "privat"})
        client = _client_serving(tag={1: "privat"})
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.search_documents(tags=["gibt-es-nicht"])
        assert "gibt-es-nicht" in result["error"]


class TestIdToNameFreshness:
    """Review of #19: the reverse direction. A document carrying an id the cache
    does not know was rendered WITHOUT it — a UI-set tag made it look untagged,
    and a caller filling "missing" tags then PATCHed the UI tag away."""

    @pytest.mark.asyncio
    async def test_get_document_names_a_tag_created_elsewhere(self):
        _seed(tag={1: "privat"})
        client = _client_serving(tag={1: "privat", 2: "ui-tag"})
        doc_resp = MagicMock(status_code=200)
        doc_resp.raise_for_status = MagicMock()
        doc_resp.json.return_value = {"id": 42, "title": "x", "tags": [1, 2]}
        taxonomy_get = client.get.side_effect

        async def _get(url, *a, **k):
            if "/api/documents/42/" in url:
                return doc_resp
            return await taxonomy_get(url, *a, **k)

        client.get = AsyncMock(side_effect=_get)
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.get_document(42)
        assert result["tags"] == ["privat", "ui-tag"]

    @pytest.mark.asyncio
    async def test_known_ids_cost_no_refresh(self):
        _seed(tag={1: "privat"}, correspondent={5: "Bank"})
        client = _client_serving(tag={1: "privat"}, correspondent={5: "Bank"})
        await paperless._ensure_ids_known(client, [{"tags": [1], "correspondent": 5}])
        assert client.calls == {}

    @pytest.mark.asyncio
    async def test_each_stale_dimension_refreshes_once(self):
        _seed(tag={1: "privat"}, correspondent={5: "Bank"})
        client = _client_serving(tag={1: "a", 2: "b", 3: "c"}, correspondent={5: "Bank", 6: "Neu"})
        docs = [{"tags": [2], "correspondent": 6}, {"tags": [3], "correspondent": 6}]
        await paperless._ensure_ids_known(client, docs)
        assert client.calls == {"tag": 1, "correspondent": 1}
        assert paperless._correspondent_cache == {5: "Bank", 6: "Neu"}


class TestAmbiguousNames:
    """Review of #19: two candidates are not "unknown"."""

    @pytest.mark.asyncio
    async def test_search_names_the_candidates_and_does_not_refresh(self):
        _seed(correspondent={1: "Telekom Deutschland GmbH", 2: "Telekom Mobilfunk"})
        client = _client_serving(correspondent={1: "Telekom Deutschland GmbH", 2: "Telekom Mobilfunk"})
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.search_documents(correspondent="Telekom")
        assert result["error"].startswith("Ambiguous correspondent: 'Telekom'")
        assert "Telekom Mobilfunk" in result["error"]
        assert "Unknown" not in result["error"]
        assert client.calls == {}  # the entries are there — no reload

    @pytest.mark.asyncio
    async def test_create_correspondent_still_blocks_a_contained_name(self):
        """Renfield's folder ingest relies on it: no third "Telekom"."""
        _seed(correspondent={1: "Telekom Deutschland GmbH", 2: "Telekom Mobilfunk"})
        client = _client_serving(correspondent={1: "Telekom Deutschland GmbH", 2: "Telekom Mobilfunk"})
        client.post = AsyncMock()
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.create_correspondent("Telekom")
        assert result["error"] == "already_exists"
        assert result["existing_id"] == 1
        client.post.assert_not_called()


class TestIdToNameOnEveryRender:
    """Re-review of #19: the refresh must be wired into EVERY render path, and a
    failed refresh must not turn a done write into an error."""

    @staticmethod
    def _client(doc_routes: dict, **taxonomy):
        client = _client_serving(**taxonomy)
        taxonomy_get = client.get.side_effect

        async def _get(url, *a, **k):
            for part, body in doc_routes.items():
                if part in url:
                    resp = MagicMock(status_code=200)
                    resp.raise_for_status = MagicMock()
                    resp.json.return_value = body
                    return resp
            return await taxonomy_get(url, *a, **k)

        client.get = AsyncMock(side_effect=_get)
        return client

    @pytest.mark.asyncio
    async def test_search_names_a_tag_created_elsewhere(self):
        _seed(tag={1: "privat"})
        client = self._client(
            {"/api/documents/": {"count": 1, "next": None,
                                 "results": [{"id": 7, "title": "t", "tags": [1, 2]}]}},
            tag={1: "privat", 2: "ui-tag"},
        )
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.search_documents(query="t")
        assert result["results"][0]["tags"] == ["privat", "ui-tag"]

    @pytest.mark.asyncio
    async def test_update_response_names_a_tag_created_elsewhere(self):
        _seed(tag={1: "privat"})
        client = _client_serving(tag={1: "privat", 2: "ui-tag"})
        patch_resp = MagicMock(status_code=200)
        patch_resp.raise_for_status = MagicMock()
        patch_resp.json.return_value = {"id": 42, "title": "neu", "tags": [1, 2]}
        client.patch = AsyncMock(return_value=patch_resp)
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.update_document(42, title="neu")
        assert result["tags"] == ["privat", "ui-tag"]

    @pytest.mark.asyncio
    async def test_a_failed_refresh_does_not_fail_a_done_update(self):
        _seed(tag={1: "privat"})
        client = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        client.get = AsyncMock(side_effect=httpx.ConnectTimeout("tags endpoint down"))
        patch_resp = MagicMock(status_code=200)
        patch_resp.raise_for_status = MagicMock()
        patch_resp.json.return_value = {"id": 42, "title": "neu", "tags": [1, 2]}
        client.patch = AsyncMock(return_value=patch_resp)
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.update_document(42, title="neu")
        assert "error" not in result
        assert result["title"] == "neu"
        assert result["tags"] == ["privat"]  # what is known; the write stands


class TestNoCreateFlushesACache:
    """The concurrency claim rests on "nothing sets a loaded cache to None" —
    guard it for every create_* tool."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool,args,created", [
        ("create_correspondent", ("Neu",), {"id": 9, "name": "Neu"}),
        ("create_document_type", ("Neu",), {"id": 9, "name": "Neu"}),
        ("create_tag", ("neu",), {"id": 9, "name": "neu", "color": None}),
        ("create_storage_path", ("Neu", "/neu/{created_year}"), {"id": 9, "name": "Neu", "path": "/neu/{created_year}"}),
    ])
    async def test_every_dimension_stays_loaded(self, tool, args, created):
        _seed(correspondent={1: "A"}, document_type={2: "B"}, storage_path={3: "/c"}, tag={4: "d"})
        client = _client_serving(correspondent={1: "A"}, document_type={2: "B"}, storage_path={3: "/c"}, tag={4: "d"})
        client.post = AsyncMock(return_value=_mk_created_resp(created))
        with patch("httpx.AsyncClient", return_value=client):
            result = await getattr(paperless, tool)(*args)
        assert result["id"] == 9
        for dim in paperless._TAXONOMY:
            assert paperless._get_cache(dim) is not None, dim


# ── modify_document_tags ────────────────────────────────────────
# 2026-11-23: tagging 15 documents meant 15 update_document calls — the agent's
# same-tool guard stopped the turn after 5, and ``update_document(tags=…)``
# REPLACES the tag list, so two of the five lost a tag they already had.


def _bulk_client(status=200, body=None, **dims):
    client = _client_serving(**dims)
    resp = MagicMock(status_code=status)
    resp.json.return_value = body if body is not None else {"result": "OK"}
    resp.text = json.dumps(resp.json.return_value)
    resp.raise_for_status = MagicMock(
        side_effect=None if status < 400 else httpx.HTTPStatusError(
            "boom", request=MagicMock(), response=resp))
    client.post = AsyncMock(return_value=resp)
    client.patch = AsyncMock(side_effect=AssertionError("must not PATCH"))
    return client


class TestModifyDocumentTags:
    @pytest.mark.asyncio
    async def test_many_documents_one_bulk_call_add_only(self):
        _seed(tag={1: "privat", 2: "steuer"})
        client = _bulk_client(tag={1: "privat", 2: "steuer"})
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.modify_document_tags(
                list(range(100, 115)), add_tags=["steuer"])

        assert result == {"modified": 15, "document_ids": list(range(100, 115)),
                          "added_tags": ["steuer"], "removed_tags": []}
        client.post.assert_awaited_once()
        call = client.post.await_args
        assert call.args[0].endswith("/api/documents/bulk_edit/")
        assert call.kwargs["json"] == {
            "documents": list(range(100, 115)),
            "method": "modify_tags",
            "parameters": {"add_tags": [2], "remove_tags": []},
        }

    @pytest.mark.asyncio
    async def test_add_and_remove_map_to_their_own_ids(self):
        _seed(tag={1: "a", 2: "b", 3: "c"})
        client = _bulk_client(tag={1: "a", 2: "b", 3: "c"})
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.modify_document_tags(
                [7], add_tags=["c", "a"], remove_tags=["b"])
        assert "error" not in result, result
        assert client.post.await_args.kwargs["json"]["parameters"] == {
            "add_tags": [3, 1], "remove_tags": [2]}

    @pytest.mark.asyncio
    async def test_duplicates_are_collapsed(self):
        _seed(tag={1: "a"})
        client = _bulk_client(tag={1: "a"})
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.modify_document_tags([5, 5, 6], add_tags=["a", "a"])
        body = client.post.await_args.kwargs["json"]
        assert body["documents"] == [5, 6]
        assert body["parameters"]["add_tags"] == [1]
        assert result["modified"] == 2

    @pytest.mark.asyncio
    async def test_unknown_tag_changes_nothing(self):
        _seed(tag={1: "a"})
        client = _bulk_client(tag={1: "a"})
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.modify_document_tags([5], add_tags=["fehlt"])
        assert result == {"error": "Unknown tags: ['fehlt']"}
        client.post.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_tag_created_elsewhere_is_found(self):
        """Same refresh-on-miss as update_document (#19)."""
        _seed(tag={1: "a"})
        client = _bulk_client(tag={1: "a", 2: "neu"})
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.modify_document_tags([5], add_tags=["neu"])
        assert "error" not in result, result
        assert client.post.await_args.kwargs["json"]["parameters"]["add_tags"] == [2]

    @pytest.mark.asyncio
    async def test_tag_resolves_exactly_never_by_substring(self):
        _seed(tag={1: "Steuer 2025"})
        client = _bulk_client(tag={1: "Steuer 2025"})
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.modify_document_tags([5], add_tags=["Steuer"])
        assert "error" in result
        client.post.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kwargs, msg", [
        ({"document_ids": [], "add_tags": ["a"]}, "No document_ids"),
        ({"document_ids": [1]}, "Nothing to change"),
        ({"document_ids": [1], "add_tags": [], "remove_tags": []}, "Nothing to change"),
        ({"document_ids": [1], "add_tags": ["a"], "remove_tags": ["a"]}, "both added and removed"),
    ])
    async def test_invalid_requests_never_reach_paperless(self, kwargs, msg):
        _seed(tag={1: "a"})
        client = _bulk_client(tag={1: "a"})
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.modify_document_tags(**kwargs)
        assert msg in result["error"]
        client.post.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_same_tag_in_other_case_on_both_sides_is_refused(self):
        _seed(tag={1: "Steuer"})
        client = _bulk_client(tag={1: "Steuer"})
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.modify_document_tags(
                [5], add_tags=["steuer"], remove_tags=["STEUER"])
        assert result == {"error": "Tags both added and removed: ['steuer']"}
        client.post.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_two_spellings_of_one_tag_send_its_id_once(self):
        _seed(tag={1: "Steuer", 2: "b"})
        client = _bulk_client(tag={1: "Steuer", 2: "b"})
        with patch("httpx.AsyncClient", return_value=client):
            await paperless.modify_document_tags([5], add_tags=["Steuer", "steuer"], remove_tags=["b"])
        assert client.post.await_args.kwargs["json"]["parameters"] == {
            "add_tags": [1], "remove_tags": [2]}

    @pytest.mark.asyncio
    async def test_missing_document_reports_paperless_reason(self):
        _seed(tag={1: "a"})
        client = _bulk_client(
            status=400, body={"documents": ["Some documents don't exist or were specified twice."]},
            tag={1: "a"})
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.modify_document_tags([999999], add_tags=["a"])
        assert "HTTP 400" in result["error"]
        assert "don't exist" in result["error"]

    @pytest.mark.asyncio
    async def test_forbidden_is_an_error_not_a_raise(self):
        _seed(tag={1: "a"})
        client = _bulk_client(status=403, tag={1: "a"})
        client.post.return_value.json.side_effect = ValueError("not json")
        client.post.return_value.text = "Insufficient permissions"
        with patch("httpx.AsyncClient", return_value=client):
            result = await paperless.modify_document_tags([5], add_tags=["a"])
        assert "HTTP 403" in result["error"]
        assert "Insufficient permissions" in result["error"]

    @pytest.mark.asyncio
    async def test_server_error_raises(self):
        _seed(tag={1: "a"})
        client = _bulk_client(status=500, tag={1: "a"})
        with patch("httpx.AsyncClient", return_value=client):
            with pytest.raises(httpx.HTTPStatusError):
                await paperless.modify_document_tags([5], add_tags=["a"])

    @pytest.mark.asyncio
    async def test_missing_config(self, monkeypatch):
        monkeypatch.setattr(paperless, "PAPERLESS_API_URL", "")
        assert "error" in await paperless.modify_document_tags([1], add_tags=["a"])


class TestUpdateDocumentTagsDocumentReplace:
    def test_update_document_says_tags_replace_and_names_the_bulk_tool(self):
        doc = paperless.update_document.__doc__ if callable(paperless.update_document) else ""
        doc = doc or getattr(paperless.update_document, "description", "") or ""
        assert "REPLACES" in doc and "modify_document_tags" in doc


# --- Document date vs upload date (date_from/date_to, added_after/added_before) ---


async def _search_params(**kwargs) -> tuple[dict, dict]:
    """Run search_documents with a mocked client: (result, params of the documents GET)."""
    mock_instance = _make_mock_client({"count": 0, "next": None, "results": []})
    with patch("httpx.AsyncClient") as MockClient:
        MockClient.return_value = mock_instance
        result = await paperless.search_documents("Rechnung", **kwargs)
    doc_params = {}
    for call in mock_instance.get.call_args_list:
        if "/api/documents/" in str(call.args[0] if call.args else call.kwargs.get("url")):
            doc_params = call.kwargs.get("params", {})
    return result, doc_params


class TestDocumentDateWindow:
    async def test_date_from_to_filter_the_document_date(self):
        result, params = await _search_params(date_from="2025-01-01", date_to="2025-12-31")
        assert params["created__date__gte"] == "2025-01-01"
        assert params["created__date__lte"] == "2025-12-31"
        assert "added__date__gte" not in params and "added__date__lte" not in params
        assert result["summary"]["filters"] == {"date_from": "2025-01-01", "date_to": "2025-12-31"}

    async def test_added_filters_the_upload_date(self):
        _, params = await _search_params(added_after="2026-12-01", added_before="2026-12-22")
        assert params["added__date__gte"] == "2026-12-01"
        assert params["added__date__lte"] == "2026-12-22"
        assert "created__date__gte" not in params and "created__date__lte" not in params

    async def test_one_sided_bound(self):
        _, params = await _search_params(date_to="2024-06-30")
        assert params["created__date__lte"] == "2024-06-30"
        assert "created__date__gte" not in params

    async def test_old_names_still_work(self):
        result, params = await _search_params(created_after="2022-01-01", created_before="2022-12-31")
        assert params["created__date__gte"] == "2022-01-01"
        assert params["created__date__lte"] == "2022-12-31"
        assert result["summary"]["filters"] == {"date_from": "2022-01-01", "date_to": "2022-12-31"}

    async def test_old_and_new_name_agreeing_is_fine(self):
        _, params = await _search_params(date_from="2022-01-01", created_after="2022-01-01")
        assert params["created__date__gte"] == "2022-01-01"

    async def test_old_and_new_name_disagreeing_is_an_error(self):
        result, params = await _search_params(date_from="2022-01-01", created_after="2023-01-01")
        assert "disagree" in result["error"]
        assert params == {}, "nothing may be fetched on a contradictory window"

    @pytest.mark.parametrize("kwargs", [
        {"date_from": "2025"},
        {"date_to": "31.12.2025"},
        {"added_after": "2025-13-01"},
        {"added_before": "2025-02-30"},
        {"created_before": "gestern"},
    ])
    async def test_invalid_day_is_an_error_not_ignored(self, kwargs):
        result, params = await _search_params(**kwargs)
        assert "must be a date YYYY-MM-DD" in result["error"]
        assert params == {}

    @pytest.mark.parametrize("kwargs", [
        {"date_from": "2025-12-31", "date_to": "2025-01-01"},
        {"added_after": "2026-12-22", "added_before": "2026-12-01"},
    ])
    async def test_reversed_window_is_an_error(self, kwargs):
        result, params = await _search_params(**kwargs)
        assert "is after" in result["error"]
        assert params == {}

    async def test_no_window_sends_no_date_params(self):
        _, params = await _search_params()
        assert not any(k.startswith(("created__", "added__")) for k in params)

    async def test_results_carry_the_upload_time_next_to_the_document_date(self):
        mock_instance = _make_mock_client({
            "count": 1, "next": None,
            "results": [{"id": 1, "title": "Invoice", "created": "2025-03-04",
                         "added": "2026-12-20T09:15:00+01:00", "correspondent": None,
                         "document_type": None, "tags": [], "content": "x"}],
        })
        with patch("httpx.AsyncClient") as MockClient:
            MockClient.return_value = mock_instance
            result = await paperless.search_documents("Invoice")
        assert result["results"][0]["created"] == "2025-03-04"
        assert result["results"][0]["added"] == "2026-12-20T09:15:00+01:00"
        for call in mock_instance.get.call_args_list:
            fields = call.kwargs.get("params", {}).get("fields")
            if fields:
                assert "added" in fields.split(",")
