#!/usr/bin/env python3
"""
renfield-mcp-paperless — MCP server for Paperless-NGX document search.

Returns compact search results (id, title, correspondent, document_type,
tags, snippet) with IDs resolved to human-readable names.
Supports structured filters, auto-pagination, and content snippets.

Environment variables:
    PAPERLESS_API_URL    — Base URL (e.g. http://your-paperpess-url)
    PAPERLESS_API_TOKEN  — API authentication token
"""

import asyncio
import base64
import hashlib
import logging
import mimetypes
import os
import re
import sys
import time
from collections import Counter
from datetime import date
from typing import Literal, Optional

import httpx
from mcp.server.fastmcp import FastMCP

# MCP stdio servers must NEVER write to stdout — log to stderr only.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("renfield-mcp-paperless")

# --- Configuration from environment ---
PAPERLESS_API_URL = os.environ.get("PAPERLESS_API_URL", "").rstrip("/")
PAPERLESS_API_TOKEN = os.environ.get("PAPERLESS_API_TOKEN", "")

# --- ID-to-name caches (None = not yet loaded) ---
_correspondent_cache: Optional[dict[int, str]] = None
_document_type_cache: Optional[dict[int, str]] = None
_storage_path_cache: Optional[dict[int, str]] = None
_tag_cache: Optional[dict[int, str]] = None

# --- Constants ---
_MAX_RESULTS_CAP = 500
_PAGE_SIZE = 100
# Taxonomy listings in few round trips: a household archive has ~1.5k tags, and
# Paperless's default page of 25 made every cache (re)load ~60 requests.
_TAXONOMY_PAGE_SIZE = 1000
# Hard ceiling for the full-archive enumeration (list_all_documents). Far above any
# realistic corpus; a safety bound so a runaway pagination can't loop forever.
_FULL_LIST_CEILING = 100000


def _headers() -> dict[str, str]:
    return {"Authorization": f"Token {PAPERLESS_API_TOKEN}"}


async def _fetch_all_pages(client: httpx.AsyncClient, url: str) -> list[dict]:
    """Fetch all pages of a paginated Paperless endpoint."""
    results: list[dict] = []
    while url:
        resp = await client.get(url, headers=_headers())
        resp.raise_for_status()
        data = resp.json()
        results.extend(data.get("results", []))
        url = data.get("next")
    return results


_CacheDimension = Literal["correspondent", "document_type", "storage_path", "tag"]

# dimension → (endpoint, fields, log label). Storage paths are keyed on their
# path string (the name is the fallback), every other dimension on its name.
_TAXONOMY: dict[_CacheDimension, tuple[str, str, str]] = {
    "correspondent": ("correspondents", "id,name", "correspondents"),
    "document_type": ("document_types", "id,name", "document types"),
    "storage_path": ("storage_paths", "id,path,name", "storage paths"),
    "tag": ("tags", "id,name", "tags"),
}


def _set_cache(dimension: _CacheDimension, value: Optional[dict[int, str]]) -> None:
    global _correspondent_cache, _document_type_cache, _storage_path_cache, _tag_cache
    if dimension == "correspondent":
        _correspondent_cache = value
    elif dimension == "document_type":
        _document_type_cache = value
    elif dimension == "storage_path":
        _storage_path_cache = value
    elif dimension == "tag":
        _tag_cache = value


def _get_cache(dimension: _CacheDimension) -> Optional[dict[int, str]]:
    return {
        "correspondent": _correspondent_cache,
        "document_type": _document_type_cache,
        "storage_path": _storage_path_cache,
        "tag": _tag_cache,
    }[dimension]


async def _refresh(client: httpx.AsyncClient, dimension: _CacheDimension) -> dict[int, str]:
    """Load one dimension from Paperless and swap it in as a WHOLE.

    The old copy stays readable until the new one is complete: a concurrent
    tool call never sees an empty or half-filled taxonomy (an invalidate-then-
    reload left a ``None`` window across the network round trip).
    """
    endpoint, fields, label = _TAXONOMY[dimension]
    items = await _fetch_all_pages(
        client,
        f"{PAPERLESS_API_URL}/api/{endpoint}/?fields={fields}&page_size={_TAXONOMY_PAGE_SIZE}",
    )
    if dimension == "storage_path":
        fresh = {it["id"]: it.get("path", it.get("name", "")) for it in items}
    else:
        fresh = {it["id"]: it["name"] for it in items}
    _set_cache(dimension, fresh)
    logger.info("Cached %d %s", len(fresh), label)
    return fresh


async def _ensure_caches(client: httpx.AsyncClient) -> None:
    """Populate correspondent/document_type/storage_path/tag caches once.

    Fetches run in parallel via ``asyncio.gather`` — typical cold-cache
    cost drops from ~500 ms (four serial calls) to ~150 ms (one
    round-trip's worth). Only dimensions whose cache is ``None`` get
    fetched, so a partial invalidation (one dimension flushed by a
    create_* tool) re-populates just that dimension.
    """
    missing = [d for d in _TAXONOMY if _get_cache(d) is None]
    if missing:
        await asyncio.gather(*(_refresh(client, d) for d in missing))


def _remember_created(dimension: _CacheDimension, id_: int, label: str) -> None:
    """Add an entry this process just created — as a new dict swapped in whole.

    Flushing the dimension instead (what create_* used to do) left it
    ``None`` until the next load, and a concurrent call that had already passed
    ``_ensure_caches`` rendered its documents without names in between. A cache
    that was never loaded stays unloaded: the next ``_ensure_caches`` fetches it.
    """
    current = _get_cache(dimension)
    if current is None:
        return
    _set_cache(dimension, {**current, id_: label})


# --- Name → ID resolution helpers ---


def _candidates(name: str, cache: dict[int, str], *, substring: bool = True) -> list[int]:
    """All ids ``name`` could mean, most specific pass first.

    Exact match → case-insensitive → substring (bidirectional). The first pass
    with a hit decides; only the substring pass can return several ids.
    ``substring=False`` stops after the case-insensitive pass (tags — a tag is
    a short label, and "Auto" → "Autoversicherung" is a DIFFERENT tag).
    """
    for id_, cached_name in cache.items():
        if cached_name == name:
            return [id_]
    name_lower = name.lower()
    for id_, cached_name in cache.items():
        if cached_name.lower() == name_lower:
            return [id_]
    if not substring or not name_lower:
        return []
    return [
        id_
        for id_, cached_name in cache.items()
        if cached_name
        and (name_lower in cached_name.lower() or cached_name.lower() in name_lower)
    ]


def _resolve_name_to_id(
    name: str, cache: dict[int, str], *, substring: bool = True
) -> int | None:
    """Resolve a human-readable name to a cache ID — only when UNAMBIGUOUS.

    The substring pass is a convenience for organisation names ("Telekom" →
    "Telekom Deutschland GmbH"); with two candidates it answers None rather
    than the first one the dict happens to yield (``_ambiguity`` says so to the
    caller — it is not "unknown").
    """
    found = _candidates(name, cache, substring=substring)
    return found[0] if len(found) == 1 else None


def _resolve_tags_to_ids(tag_names: list[str], cache: dict[int, str]) -> list[int]:
    """Resolve a list of tag names to IDs, skipping unresolved ones (exact or
    case-insensitive only — see ``_resolve_name_to_id``)."""
    ids = []
    for name in tag_names:
        id_ = _resolve_name_to_id(name, cache, substring=False)
        if id_ is not None:
            ids.append(id_)
    return ids


def _cache_of(dimension: _CacheDimension) -> dict[int, str]:
    return _get_cache(dimension) or {}


def _ambiguity(dimension: _CacheDimension, name: str) -> str | None:
    """The error text for an AMBIGUOUS name, or None if it is not ambiguous.

    "Unknown correspondent: 'Telekom'" would be false when two Telekom entries
    exist — the agent would tell the user there is no such sender, or create a
    third one. Name the candidates instead, so the caller can pick.
    """
    cache = _cache_of(dimension)
    found = _candidates(name, cache, substring=dimension != "tag")
    if len(found) < 2:
        return None
    label = dimension.replace("_", " ")
    shown = sorted(cache[i] for i in found)[:10]
    return f"Ambiguous {label}: '{name}' matches {shown} — use the full name"


async def _resolve(
    client: httpx.AsyncClient, dimension: _CacheDimension, name: str
) -> int | None:
    """Resolve ``name`` in one taxonomy dimension, refreshing that dimension
    ONCE when nothing matches.

    The caches live for the whole process. An entry created in the Paperless
    UI, or by another Renfield process (the document worker runs its own copy
    of this server), was therefore "unknown" until a restart — although it
    existed. A miss is the one moment the cache is provably suspect, so that is
    when it reloads: no timer, no polling, and a hit costs nothing extra. An
    AMBIGUOUS name is not a miss (the entries are there) and does not reload.
    """
    await _ensure_caches(client)
    substring = dimension != "tag"
    found = _candidates(name, _cache_of(dimension), substring=substring)
    if not found:
        await _refresh(client, dimension)
        found = _candidates(name, _cache_of(dimension), substring=substring)
    return found[0] if len(found) == 1 else None


async def _existing_for_create(
    client: httpx.AsyncClient, dimension: _CacheDimension, name: str
) -> int | None:
    """The duplicate pre-check of the ``create_*`` tools.

    Deliberately WIDER than ``_resolve``: any candidate blocks a create, and the
    first one is reported as ``already_exists`` — Renfield's folder ingest relies
    on "a contained name is an existing entry" so it never mints a third
    "Telekom" next to two "Telekom …" (``resolve_or_create_correspondent``).
    Tags match exactly (case-insensitively) only, so "Auto" is creatable next to
    "Autoversicherung". Refreshes once when nothing matches.
    """
    await _ensure_caches(client)
    substring = dimension != "tag"
    found = _candidates(name, _cache_of(dimension), substring=substring)
    if not found:
        await _refresh(client, dimension)
        found = _candidates(name, _cache_of(dimension), substring=substring)
    return found[0] if found else None


async def _resolve_tags(
    client: httpx.AsyncClient, tag_names: list[str]
) -> tuple[list[int], list[str]]:
    """``(ids, unresolved)`` for ``tag_names`` — at most ONE tag-cache refresh
    per call, however many names miss."""
    await _ensure_caches(client)
    if any(
        _resolve_name_to_id(t, _cache_of("tag"), substring=False) is None for t in tag_names
    ):
        await _refresh(client, "tag")
    cache = _cache_of("tag")
    ids: list[int] = []
    unresolved: list[str] = []
    for name in tag_names:
        id_ = _resolve_name_to_id(name, cache, substring=False)
        if id_ is None:
            unresolved.append(name)
        else:
            ids.append(id_)
    return ids, unresolved


_ID_FIELDS: tuple[tuple[str, _CacheDimension], ...] = (
    ("correspondent", "correspondent"),
    ("document_type", "document_type"),
    ("storage_path", "storage_path"),
)


async def _ensure_ids_known(client: httpx.AsyncClient, docs: list[dict]) -> None:
    """id → name: refresh every dimension in which ``docs`` carry an id the cache
    does not know — once per dimension, before the documents are rendered.

    The renderers drop an unknown id silently. A tag set in the Paperless UI
    then made a document look UNTAGGED, and a caller that "fills missing tags"
    PATCHed the list and so REMOVED the UI tag (Paperless replaces the list).
    Same rule as name → id: a miss is the moment to reload.
    """
    await _ensure_caches(client)
    stale: set[_CacheDimension] = set()
    tags = _cache_of("tag")
    for doc in docs:
        if any(t not in tags for t in (doc.get("tags") or [])):
            stale.add("tag")
        for field, dim in _ID_FIELDS:
            value = doc.get(field)
            if value and value not in _cache_of(dim):
                stale.add(dim)
    if not stale:
        return
    try:
        await asyncio.gather(*(_refresh(client, d) for d in sorted(stale)))
    except httpx.HTTPError as exc:
        # A render must not fail on a taxonomy hiccup — least of all the
        # response of update_document, whose PATCH has already gone through.
        # Render with the names known so far; the next miss tries again.
        logger.warning(
            "Taxonomy refresh before rendering failed (%s): %s",
            ",".join(sorted(stale)), type(exc).__name__,
        )


# --- Auto-pagination helper ---


async def _fetch_documents(
    client: httpx.AsyncClient, params: dict, max_results: int
) -> tuple[list[dict], int]:
    """Fetch documents with auto-pagination up to max_results.

    Returns (results, total_count).
    """
    params = {**params, "page": 1, "page_size": _PAGE_SIZE}
    all_results: list[dict] = []
    total_count = 0

    resp = await client.get(
        f"{PAPERLESS_API_URL}/api/documents/",
        params=params,
        headers=_headers(),
    )
    resp.raise_for_status()
    data = resp.json()

    total_count = data.get("count", 0)
    all_results.extend(data.get("results", []))

    next_url = data.get("next")
    while next_url and len(all_results) < max_results:
        resp = await client.get(next_url, headers=_headers())
        resp.raise_for_status()
        data = resp.json()
        all_results.extend(data.get("results", []))
        next_url = data.get("next")

    return all_results[:max_results], total_count


# --- Snippet extraction ---


def _extract_snippet(
    content: str | None, query: str | None, max_length: int = 200
) -> str | None:
    """Extract a relevant snippet from document content around the query match.

    Tries full phrase first, then individual words (longest first).
    Centers the snippet around the match and avoids breaking mid-word.
    """
    if not content:
        return None

    content = content.strip()
    if not content:
        return None

    match_pos = None

    if query:
        # Try full phrase first
        idx = content.lower().find(query.lower())
        if idx >= 0:
            match_pos = idx
        else:
            # Try individual words, longest first (most specific)
            words = [w for w in query.split() if len(w) >= 2]
            words.sort(key=len, reverse=True)
            for word in words:
                idx = content.lower().find(word.lower())
                if idx >= 0:
                    match_pos = idx
                    break

    if match_pos is None:
        # No match or no query — return beginning of content
        if len(content) <= max_length:
            return content
        # Find word boundary
        end = content.rfind(" ", 0, max_length)
        if end < max_length // 2:
            end = max_length
        return content[:end] + "..."

    # Center snippet around match
    half = max_length // 2
    start = max(0, match_pos - half)
    end = min(len(content), start + max_length)

    # Adjust start to not break mid-word
    if start > 0:
        space = content.find(" ", start)
        if space >= 0 and space < start + 20:
            start = space + 1

    # Adjust end to not break mid-word
    if end < len(content):
        space = content.rfind(" ", start, end)
        if space > start + max_length // 2:
            end = space

    snippet = content[start:end]
    if start > 0:
        snippet = "..." + snippet
    if end < len(content):
        snippet = snippet + "..."

    return snippet


# --- Summary builder ---


def _build_summary(
    results: list[dict],
    total_count: int,
    max_results: int,
    filters_applied: dict,
) -> dict:
    """Build an aggregation summary for the search results."""
    # Count correspondents and document types
    corr_counter: Counter = Counter()
    dtype_counter: Counter = Counter()
    for r in results:
        if r.get("correspondent"):
            corr_counter[r["correspondent"]] += 1
        if r.get("document_type"):
            dtype_counter[r["document_type"]] += 1

    summary: dict = {
        "total_matching": total_count,
        "returned": len(results),
    }

    if filters_applied:
        summary["filters"] = filters_applied

    if len(results) < total_count:
        summary["note"] = f"Showing first {len(results)} of {total_count} matches."

    if corr_counter:
        summary["top_correspondents"] = [
            {"name": name, "count": count}
            for name, count in corr_counter.most_common(5)
        ]

    if dtype_counter:
        summary["top_document_types"] = [
            {"name": name, "count": count}
            for name, count in dtype_counter.most_common(5)
        ]

    return summary


def _resolve_document(doc: dict, query: str | None = None) -> dict:
    """Map a raw Paperless document to compact format with resolved names."""
    corr_id = doc.get("correspondent")
    dtype_id = doc.get("document_type")
    tag_ids = doc.get("tags") or []

    # Resolve tag IDs to names
    resolved_tags = []
    if tag_ids and _tag_cache:
        resolved_tags = [_tag_cache[tid] for tid in tag_ids if tid in _tag_cache]

    # Extract snippet from content
    snippet = _extract_snippet(doc.get("content"), query)

    result = {
        "id": doc["id"],
        "title": doc.get("title", ""),
        "created": doc.get("created"),
        # Upload time -- `created` is the document's own date.
        "added": doc.get("added"),
        "correspondent": (_correspondent_cache or {}).get(corr_id) if corr_id else None,
        "document_type": (_document_type_cache or {}).get(dtype_id) if dtype_id else None,
        "tags": resolved_tags if resolved_tags else None,
        # page_count lets callers establish document identity (e.g. the dedupe tool's
        # metadata match) straight from search, without a per-document get_document.
        "page_count": doc.get("page_count"),
        "snippet": snippet,
        "storage_path": (_storage_path_cache or {}).get(doc.get("storage_path")) if doc.get("storage_path") else None,
    }

    return result


def _resolve_list_document(doc: dict) -> dict:
    """Compact mapper for list_all_documents — identity fields + checksum, NO
    content/snippet (kept light for whole-archive enumeration)."""
    corr_id = doc.get("correspondent")
    dtype_id = doc.get("document_type")
    return {
        "id": doc["id"],
        # MD5 of the ORIGINAL file (and of the archived PDF) — the exact
        # byte-identical duplicate signal, independent of any metadata drift.
        "checksum": doc.get("checksum"),
        "archive_checksum": doc.get("archive_checksum"),
        "title": doc.get("title", ""),
        "created": doc.get("created"),
        "correspondent": (_correspondent_cache or {}).get(corr_id) if corr_id else None,
        "document_type": (_document_type_cache or {}).get(dtype_id) if dtype_id else None,
        "page_count": doc.get("page_count"),
    }


_ISO_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _day(name: str, value: str | None) -> tuple[str | None, str | None]:
    """``(value, None)`` for a valid YYYY-MM-DD or None, ``(None, error)`` otherwise."""
    if value is None or value == "":
        return None, None
    try:
        if not isinstance(value, str) or not _ISO_DAY.match(value):
            raise ValueError
        date.fromisoformat(value)
    except ValueError:
        return None, f"{name} must be a date YYYY-MM-DD, got '{value}'"
    return value, None


def _date_window(
    date_from: str | None,
    date_to: str | None,
    added_after: str | None,
    added_before: str | None,
    created_after: str | None,
    created_before: str | None,
) -> tuple[dict, str | None]:
    """The date filters of a search as ``{name: YYYY-MM-DD}`` plus an error.

    ``date_from``/``date_to`` filter on the DOCUMENT date -- Paperless calls it
    ``created``, Renfield sets it to the date printed on the document. The
    old names ``created_after``/``created_before`` mean the same and stay as
    aliases; both given with different values is an error, not a guess.
    ``added_after``/``added_before`` filter on the upload day. All bounds are
    inclusive; each may be given alone.
    """
    window: dict = {}
    for name, new, old_name, old in (
        ("date_from", date_from, "created_after", created_after),
        ("date_to", date_to, "created_before", created_before),
    ):
        new_v, err = _day(name, new)
        if err:
            return {}, err
        old_v, err = _day(old_name, old)
        if err:
            return {}, err
        if new_v and old_v and new_v != old_v:
            return {}, f"{name} and its old name {old_name} disagree ('{new_v}' vs '{old_v}')"
        if new_v or old_v:
            window[name] = new_v or old_v
    for name, value in (("added_after", added_after), ("added_before", added_before)):
        v, err = _day(name, value)
        if err:
            return {}, err
        if v:
            window[name] = v
    for low, high in (("date_from", "date_to"), ("added_after", "added_before")):
        if low in window and high in window and window[low] > window[high]:
            return {}, f"{low} ({window[low]}) is after {high} ({window[high]})"
    return window, None


# --- MCP Server ---
mcp = FastMCP("renfield-paperless")


@mcp.tool()
async def search_documents(
    query: str | None = None,
    document_type: str | None = None,
    correspondent: str | None = None,
    tags: list[str] | None = None,
    storage_path: str | None = None,
    ordering: str = "-created",
    date_from: str | None = None,
    date_to: str | None = None,
    added_after: str | None = None,
    added_before: str | None = None,
    created_after: str | None = None,
    created_before: str | None = None,
    max_results: int = 100,
) -> dict:
    """Search documents in Paperless-NGX with filters, snippets, and auto-pagination.

    Returns a summary (total count, top correspondents/types) followed by
    compact results with id, title, created date, correspondent, document_type,
    tags, page_count, and a content snippet showing WHY the document matched.

    The summary is always at the top so it survives response truncation.

    Args:
        query: Full-text search query (optional — omit for filter-only searches)
        document_type: Filter by document type name (e.g. "Rechnung")
        correspondent: Filter by correspondent name (e.g. "Telekom")
        tags: Filter by tag names (OR logic — matches any of the given tags)
        storage_path: Filter by storage path name
        ordering: Sort order (default: "-created" for newest first)
        date_from: Only documents whose DOCUMENT date (the date printed on it) is on or after this day (YYYY-MM-DD). Use this for a period the user names ("2025", "last year").
        date_to: Only documents whose DOCUMENT date is on or before this day (YYYY-MM-DD)
        added_after: Only documents UPLOADED to Paperless on or after this day (YYYY-MM-DD). Only when the user asks about uploading/adding.
        added_before: Only documents UPLOADED on or before this day (YYYY-MM-DD)
        created_after: Deprecated alias of date_from
        created_before: Deprecated alias of date_to
        max_results: Maximum results to return (default: 100, max: 500)
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}

    window, window_error = _date_window(
        date_from, date_to, added_after, added_before, created_after, created_before,
    )
    if window_error:
        return {"error": window_error}

    max_results = max(1, min(max_results, _MAX_RESULTS_CAP))

    async with httpx.AsyncClient(timeout=30.0) as client:
        await _ensure_caches(client)

        params: dict = {
            "ordering": ordering,
            "fields": "id,title,created,added,correspondent,document_type,tags,content,page_count",
        }

        if query:
            params["query"] = query
        for name, api_key in (
            ("date_from", "created__date__gte"),
            ("date_to", "created__date__lte"),
            ("added_after", "added__date__gte"),
            ("added_before", "added__date__lte"),
        ):
            if name in window:
                params[api_key] = window[name]

        # Resolve structured filters to IDs
        filters_applied: dict = {}

        if document_type:
            dt_id = await _resolve(client, "document_type", document_type)
            if dt_id is None:
                return {"error": _ambiguity("document_type", document_type) or f"Unknown document type: '{document_type}'"}
            params["document_type__id"] = dt_id
            filters_applied["document_type"] = document_type

        if correspondent:
            corr_id = await _resolve(client, "correspondent", correspondent)
            if corr_id is None:
                return {"error": _ambiguity("correspondent", correspondent) or f"Unknown correspondent: '{correspondent}'"}
            params["correspondent__id"] = corr_id
            filters_applied["correspondent"] = correspondent

        if tags:
            # An unresolved tag used to be dropped silently, which turned
            # "documents tagged X" into "all documents" — refuse instead.
            tag_ids, unresolved = await _resolve_tags(client, tags)
            if unresolved:
                return {"error": f"Unknown tags: {unresolved}"}
            params["tags__id__in"] = ",".join(str(tid) for tid in tag_ids)
            filters_applied["tags"] = tags

        if storage_path:
            sp_id = await _resolve(client, "storage_path", storage_path)
            if sp_id is None:
                return {"error": _ambiguity("storage_path", storage_path) or f"Unknown storage path: '{storage_path}'"}
            params["storage_path__id"] = sp_id
            filters_applied["storage_path"] = storage_path

        filters_applied.update(window)

        raw_results, total_count = await _fetch_documents(client, params, max_results)
        await _ensure_ids_known(client, raw_results)

    results = [_resolve_document(doc, query) for doc in raw_results]
    summary = _build_summary(results, total_count, max_results, filters_applied)

    return {
        "summary": summary,
        "results": results,
    }


@mcp.tool()
async def list_all_documents(include_checksum: bool = True) -> dict:
    """List EVERY document in Paperless for exact duplicate detection — DB-ordered,
    index-INDEPENDENT, fully paginated.

    Unlike ``search_documents`` this NEVER uses the full-text search index (no
    ``query`` is sent) and is NOT capped at 500: it walks the whole archive from
    the database (``GET /api/documents/`` ordered by id), so a stale or partial
    search index cannot hide documents. Each result carries the document's
    ``checksum`` (MD5 of the original file), the exact byte-identical duplicate
    signal — callers group by it client-side, no per-document fetch needed.

    Returns::

        {"summary": {"total_count", "returned", "truncated"},
         "results": [{id, checksum, archive_checksum, title, created,
                      correspondent, document_type, page_count}, ...]}

    ``truncated`` is True only if the archive somehow exceeds the safety ceiling
    (100k docs) — callers must treat a truncated list as incomplete.

    Args:
        include_checksum: request checksum/archive_checksum in the field set
            (default True; set False only if the Paperless version rejects them).
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}

    fields = "id,title,created,correspondent,document_type,page_count"
    if include_checksum:
        fields += ",checksum,archive_checksum"

    async with httpx.AsyncClient(timeout=60.0) as client:
        await _ensure_caches(client)
        # ordering=id → a stable, unique cursor: pagination can never stall the way
        # date-window sweeping does when >page_size docs share one created date.
        params: dict = {"ordering": "id", "fields": fields}
        raw_results, total_count = await _fetch_documents(
            client, params, _FULL_LIST_CEILING
        )
        await _ensure_ids_known(client, raw_results)

    results = [_resolve_list_document(doc) for doc in raw_results]
    return {
        "summary": {
            "total_count": total_count,
            "returned": len(results),
            "truncated": len(results) < total_count,
        },
        "results": results,
    }


@mcp.tool()
async def download_document(document_id: int) -> dict:
    """Download a document from Paperless-NGX by ID.

    Returns the file as base64-encoded content with filename and MIME type.
    Use the document IDs from search_documents results.

    Args:
        document_id: Paperless document ID
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(
            f"{PAPERLESS_API_URL}/api/documents/{document_id}/download/",
            headers=_headers(),
        )
        if resp.status_code == 404:
            return {"error": f"Document {document_id} not found"}
        resp.raise_for_status()

    # Extract filename from Content-Disposition header
    filename = f"document_{document_id}.pdf"
    cd = resp.headers.get("content-disposition", "")
    match = re.search(r'filename="?([^";\n]+)"?', cd)
    if match:
        filename = match.group(1).strip()

    mime_type = resp.headers.get("content-type", "application/pdf").split(";")[0].strip()
    content_b64 = base64.b64encode(resp.content).decode("ascii")

    return {
        "id": document_id,
        "filename": filename,
        "mime_type": mime_type,
        "content_base64": content_b64,
    }


# --- Upload helpers: task polling + PATCH with retry ---

# How long to wait for Paperless's consume queue to produce a document id
# before giving up and returning a "pending" result. Keep in line with the
# LLM extraction latency budget — typical Paperless consume is < 10 s for
# text PDFs, 15-30 s for image-PDFs with OCR. Exceed this and the post-upload
# PATCH (storage_path, custom_fields) cannot run synchronously.
_UPLOAD_TASK_POLL_TIMEOUT_S = 30.0
_UPLOAD_TASK_POLL_INTERVAL_S = 1.0

# Paperless-ngx rejects a duplicate document ASYNCHRONOUSLY inside the consume
# task: the task ends in status=FAILURE. The task record has two shapes:
#
#   * API v9 (Paperless-ngx 2.x, and 3.x clients asking for v9): ``result`` is a
#     string, the canonical duplicate message being
#     ``"<file>: Not consuming <file>: It is a duplicate of <title> (#<pk>)"``.
#   * API v10 (the default from Paperless-ngx 3.0, task redesign #12584):
#     ``result_data`` is a JSON object. A duplicate is
#     ``{"duplicate_of": <pk>, "duplicate_in_trash": <bool>}``
#     (``ConsumeFileDuplicateResult``, documents/data_models.py; the postrun
#     handler flips the status to FAILURE when ``duplicate_of`` is present,
#     documents/signals/handlers.py). Any other failure is
#     ``{"error_type": ..., "error_message": ..., "traceback": ...}``.
#
# This MCP sends no ``Accept: ...; version=`` header, so it gets each server's
# DEFAULT version: v9 on 2.x, v10 on 3.x.
#
# For the string shape we pin the SPECIFIC phrase so a duplicate reads as a
# TERMINAL SUCCESS to the caller (the document is already in Paperless — nothing
# to retry). Matched case-insensitively. Kept narrow on purpose: a bare
# "duplicate of" can appear in unrelated failure text, and misreading a genuine
# failure as a duplicate would silently swallow it — a miss (treated as a normal
# failure) is the safe direction, a false positive is not.
_PAPERLESS_DUPLICATE_MARKERS = ("it is a duplicate",)


def _is_duplicate_failure(result) -> bool:
    """True when a consume FAILURE result is Paperless's duplicate rejection.

    ``result`` is either the v9 ``result`` string or the v10 ``result_data``
    object. For the object, the structured ``duplicate_of`` key decides. The
    ``error_message`` is also checked against the marker, as a defensive
    fallback only: in v3.3.4 the sole raise site of ``ConsumeFileDuplicateError``
    (the preflight plugin) runs inside the plugin loop, which turns it into
    ``duplicate_of``; should a later version let it escape, the failure handler
    would record it as an exception whose message is the canonical text.
    Anything else (null, empty, other types) is not a duplicate — and must not
    crash on ``.lower()``."""
    if isinstance(result, dict):
        if result.get("duplicate_of") is not None:
            return True
        result = result.get("error_message")
    if not isinstance(result, str) or not result:
        return False
    low = result.lower()
    return any(marker in low for marker in _PAPERLESS_DUPLICATE_MARKERS)


def _task_failure_result(task: dict):
    """The failure payload of a task record: v10 ``result_data`` when present,
    else the v9 ``result`` string."""
    result_data = task.get("result_data")
    if result_data is not None:
        return result_data
    return task.get("result")


def _failure_detail(result) -> str | None:
    """Human-readable failure text for logs and the ``detail`` field — a string
    on both API versions, so callers never have to know the task shape."""
    if isinstance(result, dict):
        dup = result.get("duplicate_of")
        if dup is not None:
            text = f"Not consuming: It is a duplicate of document #{dup}"
            if result.get("duplicate_in_trash"):
                text += " Note: existing document is in the trash."
            return text
        msg = result.get("error_message")
        if isinstance(msg, str) and msg:
            error_type = result.get("error_type")
            return f"{error_type}: {msg}" if error_type else msg
        return None
    if isinstance(result, str) and result:
        return result
    return None


def _task_document_id(task_id: str, task: dict) -> int | None:
    """Id of the document a SUCCESSful consume task created, on both API versions.

    v10 (3.x) ``related_document_ids`` is a list; upstream's
    ``PaperlessTask.related_document_ids`` yields at most one id
    (``result_data.document_id``, else ``duplicate_of``), and its own v9
    compatibility serializer maps ``related_document`` to the first element. More
    than one id is therefore not a shape any known version produces: rather than
    guess which one is ours (and PATCH the wrong document), it reads as "no id"
    with a WARNING, and the caller falls back to its checksum lookup.
    Only call this on SUCCESS: on a v10 duplicate FAILURE the list holds the id of
    the EXISTING document, not a new one.

    v9 (2.x) ``related_document`` is a single id (a string in the serializer)."""
    ids = task.get("related_document_ids")
    if isinstance(ids, list) and ids:
        if len(ids) > 1:
            logger.warning(
                "Task %s completed SUCCESS with %d related documents; "
                "not picking one",
                task_id,
                len(ids),
            )
            return None
        return int(ids[0])
    related = task.get("related_document")
    if related is not None and related != "":
        return int(related)
    return None


async def _poll_task(
    client: httpx.AsyncClient, task_id: str, timeout_s: float | None = None
) -> dict:
    """Poll Paperless's task endpoint until the consume task reaches a terminal
    state, and report the outcome structurally.

    Returns a dict with ``status`` one of:
      - ``"success"``   — consumed; ``document_id`` is the new Paperless id.
      - ``"duplicate"`` — Paperless rejected it as a duplicate (already filed);
                          terminal SUCCESS for our purposes (nothing to retry).
      - ``"failure"``   — consume failed for a non-duplicate reason; ``detail``
                          carries Paperless's failure text (a string on
                          both API versions).
      - ``"pending"``   — the timeout elapsed before the task became terminal.

    ``timeout_s`` defaults to ``_UPLOAD_TASK_POLL_TIMEOUT_S`` when omitted (the
    default resolves at call time so tests can patch the module constant).
    """
    import json as _json
    if timeout_s is None:
        timeout_s = _UPLOAD_TASK_POLL_TIMEOUT_S
    loop = asyncio.get_running_loop()
    url = f"{PAPERLESS_API_URL}/api/tasks/?task_id={task_id}"
    deadline = loop.time() + timeout_s

    while loop.time() < deadline:
        try:
            resp = await client.get(url, headers=_headers())
            resp.raise_for_status()
            data = resp.json()

            # Paperless's /api/tasks/?task_id= returns a plain list on API v9
            # (2.x) and a paginated {"results": [...]} on API v10 (3.x) —
            # usually length 0 while the task is still being registered,
            # length 1 once it's in the DB.
            tasks = data if isinstance(data, list) else data.get("results", [])
            if tasks:
                task = tasks[0]
                # Normalise case: Paperless returned UPPER-CASE task status
                # ("SUCCESS"/"FAILURE") historically but switched to lower-case
                # ("success"/"failure") in a later version. Comparing case-sensitively
                # against "SUCCESS" then NEVER matched → the poll looped to timeout →
                # the doc never settled → re-upload loop + duplicates (2026-07). Upper()
                # here matches both spellings.
                status = (task.get("status") or "").upper()
                if status == "SUCCESS":
                    document_id = _task_document_id(task_id, task)
                    if document_id is None:
                        logger.warning(
                            "Task %s completed SUCCESS but has no related document",
                            task_id,
                        )
                    return {"status": "success", "document_id": document_id, "detail": None}
                if status == "FAILURE":
                    result = _task_failure_result(task)
                    is_dup = _is_duplicate_failure(result)
                    detail = _failure_detail(result)
                    logger.warning(
                        "Task %s failed in Paperless (%s): %s",
                        task_id,
                        "duplicate" if is_dup else "non-duplicate",
                        detail or "no details",
                    )
                    return {
                        "status": "duplicate" if is_dup else "failure",
                        "document_id": None,
                        "detail": detail,
                    }
        except (httpx.HTTPError, _json.JSONDecodeError, ValueError) as e:
            # Narrow catch so programming errors (AttributeError, KeyError in
            # our own code) don't get silently swallowed into a 30 s hang.
            # Transient Paperless errors on /api/tasks/ do get retried.
            logger.warning("Error polling task %s: %s", task_id, e)

        await asyncio.sleep(_UPLOAD_TASK_POLL_INTERVAL_S)

    logger.warning("Task %s did not complete within %.1fs", task_id, timeout_s)
    return {"status": "pending", "document_id": None, "detail": "timeout"}


async def _poll_task_for_document_id(
    client: httpx.AsyncClient, task_id: str, timeout_s: float | None = None
) -> int | None:
    """Back-compat thin wrapper over :func:`_poll_task` for the upload PATCH
    path: returns the document id on success, else None (duplicate / failure /
    timeout all map to None — "PATCH cannot run now")."""
    outcome = await _poll_task(client, task_id, timeout_s)
    return outcome.get("document_id")


async def _patch_document_with_retry(
    client: httpx.AsyncClient, document_id: int, patch_data: dict, max_tries: int = 3
) -> tuple[dict | None, str | None]:
    """PATCH /api/documents/{id}/ with exponential backoff.

    Returns ``(result_dict, None)`` on success, or ``(None, reason)`` on
    failure where ``reason`` is one of:
      - ``"client_error"`` — 4xx from Paperless (unknown id, invalid
        format). Did not retry; retrying wouldn't help.
      - ``"retries_exhausted"`` — all ``max_tries`` attempts failed with
        transport errors or 5xx responses.

    Backoff schedule: 0.5 s, 1.5 s, 4.5 s between attempts (≈ 6.5 s total
    wall-clock worst case). Retries on httpx transport errors and any
    5xx response; 4xx errors bail immediately.
    """
    url = f"{PAPERLESS_API_URL}/api/documents/{document_id}/"
    last_exc: Exception | None = None
    for attempt in range(max_tries):
        try:
            resp = await client.patch(
                url,
                headers={**_headers(), "Content-Type": "application/json"},
                json=patch_data,
            )
            if 500 <= resp.status_code < 600:
                last_exc = httpx.HTTPStatusError(
                    f"{resp.status_code} on PATCH", request=resp.request, response=resp
                )
                logger.warning(
                    "PATCH document %d got %d on attempt %d",
                    document_id,
                    resp.status_code,
                    attempt + 1,
                )
            else:
                resp.raise_for_status()
                return resp.json(), None
        except (httpx.TimeoutException, httpx.TransportError) as e:
            last_exc = e
            logger.warning(
                "PATCH document %d transport error on attempt %d: %s",
                document_id,
                attempt + 1,
                e,
            )
        except httpx.HTTPStatusError as e:
            # 4xx → don't retry; the bind params are wrong (unknown id,
            # invalid format), and waiting won't help. Return a distinct
            # reason so the caller can distinguish "agent passed bad
            # inputs" from "Paperless was overloaded."
            logger.warning(
                "PATCH document %d got non-retryable %d: %s",
                document_id,
                e.response.status_code,
                e,
            )
            return None, "client_error"

        # Exponential backoff: 0.5 s, 1.5 s, 4.5 s
        if attempt < max_tries - 1:
            await asyncio.sleep(0.5 * (3 ** attempt))

    logger.warning(
        "PATCH document %d exhausted %d attempts: %s",
        document_id,
        max_tries,
        last_exc,
    )
    return None, "retries_exhausted"


@mcp.tool()
async def upload_document(
    title: str,
    file_content_base64: str,
    filename: str = "document.pdf",
    correspondent: str | None = None,
    document_type: str | None = None,
    tags: list[str] | None = None,
    storage_path: str | None = None,
    created_date: str | None = None,
    custom_fields: list[dict] | None = None,
    wait_for_consume: bool = True,
) -> dict:
    """Upload a document to Paperless-NGX for OCR and archiving.

    Accepts a base64-encoded file and submits it to Paperless for processing.
    Returns a task ID that can be used to track the import status.

    The fields that Paperless's ``post_document`` endpoint accepts directly
    (``correspondent``, ``document_type``, ``tags``) are sent with the
    initial POST. Fields that endpoint does NOT accept (``storage_path``,
    ``created_date``, ``custom_fields``) trigger a second-step PATCH once
    Paperless's consume queue produces the document id — see
    ``§ renfield-mcp-paperless additions`` in
    ``docs/design/paperless-llm-metadata.md``.

    The PATCH waits up to 30 s for the consume task to complete. If the
    task hasn't finished in that window, the response carries
    ``post_upload_patch: "timed_out"`` and the caller should surface the
    warning to the user — the document is still uploaded, but the extra
    metadata couldn't be attached synchronously.

    Args:
        title: Document title
        file_content_base64: Base64-encoded file content
        filename: Original filename (default: document.pdf)
        correspondent: Optional correspondent name (must exist in Paperless)
        document_type: Optional document type name (must exist in Paperless)
        tags: Optional list of tag names (must exist in Paperless)
        storage_path: Optional storage path name. Applied via post-upload PATCH.
        created_date: Optional document creation date (YYYY-MM-DD). Applied via PATCH.
        custom_fields: Optional list of ``[{field: id, value: ...}]``. Applied via PATCH.
        wait_for_consume: When True (default), block to apply the post-consume
            PATCH (storage_path/created_date/custom_fields) before returning —
            the historical behaviour. When False, return immediately after the
            POST with ``status="submitted"`` and a ``deferred_patch`` dict; the
            caller polls the consume task itself and applies those fields via
            ``update_document`` once the document id exists. Use False to avoid
            blocking the tool call on Paperless's consume queue, which can
            exceed the caller's tool-call timeout for large / OCR-heavy docs.
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}

    # Strict decoding: reject non-base64 characters (``_``, spaces, etc.) up
    # front instead of silently producing garbage bytes. LLM agents have been
    # observed to pass placeholder strings like
    # ``"base64_encoded_content_of_the_invoice"`` — those would decode without
    # error under the default (lenient) setting and reach Paperless as a
    # corrupt file, producing an opaque HTTP 400 with no useful error chain.
    try:
        file_bytes = base64.b64decode(file_content_base64, validate=True)
    except Exception:
        return {
            "error": (
                "Invalid base64 content. The ``file_content_base64`` parameter "
                "must be real base64-encoded file bytes, not a placeholder "
                "string or description."
            )
        }

    # Size floor: a real document cannot realistically be smaller than a PDF
    # magic-byte header + one object. If the caller passed something short
    # enough to be a placeholder that happened to be valid base64, fail fast
    # with a clear message rather than forwarding obvious garbage to Paperless.
    if len(file_bytes) < 100:
        return {
            "error": (
                f"Decoded file is only {len(file_bytes)} bytes, which is too "
                "small to be a real document. Make sure real file content is "
                "being passed, not a placeholder."
            )
        }

    # Paperless rejects application/octet-stream (httpx's default when the
    # content-type tuple element is omitted). Derive the real MIME from the
    # filename extension so the multipart upload carries a type Paperless'
    # consumer will accept (application/pdf, image/png, ...).
    content_type, _ = mimetypes.guess_type(filename)
    if not content_type:
        content_type = "application/pdf"  # sensible default for the common case

    # Whether we need a post-upload PATCH. Empty list for custom_fields
    # must NOT trigger a PATCH — doing so sends ``{"custom_fields": []}``
    # which would WIPE any existing custom fields on the document. Treat
    # empty list as "no-op, same as None" for the trigger check.
    needs_patch = (
        storage_path is not None
        or created_date is not None
        or (custom_fields is not None and len(custom_fields) > 0)
    )

    async with httpx.AsyncClient(timeout=60.0) as client:
        # Paperless's post_document endpoint uses DRF PrimaryKeyRelatedField
        # for correspondent / document_type / tags — sending raw name strings
        # produces HTTP 400 "Incorrect type. Expected pk value, received str."
        # Resolve name → ID up-front against the cached taxonomy the same way
        # the post-upload PATCH path does for storage_path / custom_fields.
        data: dict[str, str | int] = {"title": title}
        needs_caches = bool(correspondent or document_type or tags)
        if needs_caches:
            await _ensure_caches(client)

        if correspondent:
            cid = await _resolve(client, "correspondent", correspondent)
            if cid is None:
                return {
                    "error": _ambiguity("correspondent", correspondent) or (
                        f"Unknown correspondent: {correspondent!r}. Create it "
                        "first via create_correspondent, or omit the field."
                    ),
                }
            data["correspondent"] = cid
        if document_type:
            dtid = await _resolve(client, "document_type", document_type)
            if dtid is None:
                return {
                    "error": _ambiguity("document_type", document_type) or (
                        f"Unknown document_type: {document_type!r}. Create it "
                        "first via create_document_type, or omit the field."
                    ),
                }
            data["document_type"] = dtid
        if tags:
            tag_ids, unresolved = await _resolve_tags(client, tags)
            if unresolved:
                return {
                    "error": (
                        f"Unknown tag(s): {unresolved!r}. Create them first "
                        "via create_tag, or omit them from the upload."
                    ),
                }
            for i, tid in enumerate(tag_ids):
                data[f"tags[{i}]"] = tid

        resp = await client.post(
            f"{PAPERLESS_API_URL}/api/documents/post_document/",
            headers=_headers(),
            files={"document": (filename, file_bytes, content_type)},
            data=data,
        )
        # Surface Paperless's own error body on 4xx/5xx instead of the
        # generic httpx message — the original bug report hit a plain
        # "Client error '400 Bad Request'" that hid the real reason
        # ("Incorrect type. Expected pk value, received str.").
        if resp.status_code >= 400:
            return {
                "error": (
                    f"Paperless rejected the upload with HTTP {resp.status_code}: "
                    f"{resp.text.strip() or '(empty response body)'}"
                ),
            }

        # Paperless returns the task ID as plain text (sometimes quoted)
        task_id = resp.text.strip().strip('"')

        result: dict = {
            "task_id": task_id,
            "title": title,
            "filename": filename,
        }

        if not needs_patch:
            return result

        if not wait_for_consume:
            # Submit-only: hand the post-consume metadata back to the caller to
            # apply asynchronously (via update_document once the consume task
            # produces a document id). Avoids blocking this tool call on
            # Paperless's consume queue. Field values are returned by NAME (as
            # received) — update_document resolves them the same way the
            # synchronous PATCH path does.
            result["status"] = "submitted"
            result["deferred_patch"] = {
                "storage_path": storage_path,
                "created_date": created_date,
                "custom_fields": custom_fields,
            }
            return result

        # Phase 2: poll the task endpoint to get the document id, then
        # issue a PATCH with the extra metadata fields. If polling times
        # out or the PATCH all retries exhausted, return the upload
        # success AND a patch-status flag so the caller can warn the user.
        await _ensure_caches(client)

        patch_data: dict = {}
        if storage_path is not None:
            sp_id = await _resolve(client, "storage_path", storage_path)
            if sp_id is None:
                result["post_upload_patch"] = "unknown_storage_path"
                result["patch_error"] = _ambiguity("storage_path", storage_path) or (
                    f"Unknown storage path: {storage_path!r}"
                )
                return result
            patch_data["storage_path"] = sp_id
        if created_date is not None:
            patch_data["created"] = created_date
        if custom_fields:
            # Empty list drops through intentionally — see `needs_patch`
            # check above. Passing ``[]`` to Paperless wipes existing
            # custom fields, which is destructive and almost certainly
            # not what the caller wanted.
            patch_data["custom_fields"] = custom_fields

        document_id = await _poll_task_for_document_id(client, task_id)
        if document_id is None:
            result["post_upload_patch"] = "timed_out"
            result["patch_error"] = (
                f"Document was uploaded (task {task_id}) but Paperless's "
                f"consume queue did not produce a document id within "
                f"{_UPLOAD_TASK_POLL_TIMEOUT_S:.0f}s. The extra metadata "
                "(storage_path / created_date / custom_fields) was NOT "
                "attached. Set them manually in Paperless once the "
                "document is consumed."
            )
            return result

        result["document_id"] = document_id

        patched, patch_reason = await _patch_document_with_retry(
            client, document_id, patch_data
        )
        if patched is not None:
            result["post_upload_patch"] = "success"
        elif patch_reason == "client_error":
            # 4xx from Paperless — usually means one of the resolved ids
            # was stale (taxonomy changed between our cache warm-up and
            # the PATCH) or the payload shape was malformed. Different
            # recovery path than a transient 5xx: the caller shouldn't
            # retry blindly.
            result["post_upload_patch"] = "client_error"
            result["patch_error"] = (
                f"Document {document_id} was uploaded but the post-upload "
                "PATCH failed with a 4xx response (check Paperless logs "
                "for the specific reason). Retrying won't help — set the "
                "extra metadata manually via update_document or in the "
                "Paperless UI."
            )
        else:
            # retries_exhausted (5xx / transport errors across all attempts)
            result["post_upload_patch"] = "retries_exhausted"
            result["patch_error"] = (
                f"Document {document_id} was uploaded but the post-upload "
                "PATCH failed after 3 retries on transient errors. The "
                "extra metadata was NOT attached. Retry via update_document "
                "or set it manually in Paperless."
            )

    return result


@mcp.tool()
async def await_consume_result(task_id: str, timeout_s: float | None = None) -> dict:
    """Poll a Paperless consume task to a terminal state and report the outcome.

    Use after ``upload_document(wait_for_consume=False)`` to learn whether the
    document was filed, was rejected as a DUPLICATE (already in Paperless),
    failed to consume, or is still pending — Paperless decides this
    asynchronously, so the upload call returns before the verdict is known.

    Returns ``{"status": ..., "document_id": int|None, "detail": str|None}``
    where ``status`` is one of:
      - ``"success"``   — consumed; ``document_id`` is the new Paperless id.
      - ``"duplicate"`` — already filed (terminal success; nothing to retry).
      - ``"failure"``   — consume failed (non-duplicate); ``detail`` has why.
      - ``"pending"``   — still running after ``timeout_s`` (poll again later).

    ``timeout_s`` defaults to ~30 s. Errors (config / unreachable Paperless)
    surface as ``{"error": ...}``.
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}
    if not task_id:
        return {"error": "task_id is required"}
    async with httpx.AsyncClient(timeout=60.0) as client:
        return await _poll_task(client, task_id, timeout_s)


@mcp.tool()
async def get_document(document_id: int, include_content: bool = True) -> dict:
    """Get full details of a single document from Paperless-NGX by ID.

    Returns the complete document including full OCR text content,
    resolved correspondent/document_type/tag names, and original filename.
    Use the document IDs from search_documents results.

    Args:
        document_id: Paperless document ID
        include_content: When False, omit the (often large) OCR `content`
            field — callers that only need metadata avoid the response being
            truncated by the client's size cap. `content` is then None.
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        await _ensure_caches(client)

        resp = await client.get(
            f"{PAPERLESS_API_URL}/api/documents/{document_id}/",
            headers=_headers(),
        )
        if resp.status_code == 404:
            return {"error": f"Document {document_id} not found"}
        resp.raise_for_status()
        doc = resp.json()
        await _ensure_ids_known(client, [doc])

    corr_id = doc.get("correspondent")
    dtype_id = doc.get("document_type")
    tag_ids = doc.get("tags") or []

    resolved_tags = []
    if tag_ids and _tag_cache:
        resolved_tags = [_tag_cache[tid] for tid in tag_ids if tid in _tag_cache]

    return {
        "id": doc["id"],
        "title": doc.get("title", ""),
        "content": doc.get("content") if include_content else None,
        "created": doc.get("created"),
        "correspondent": (_correspondent_cache or {}).get(corr_id) if corr_id else None,
        "document_type": (_document_type_cache or {}).get(dtype_id) if dtype_id else None,
        "tags": resolved_tags if resolved_tags else None,
        "original_file_name": doc.get("original_file_name"),
        "storage_path": (_storage_path_cache or {}).get(doc.get("storage_path")) if doc.get("storage_path") else None,
        "custom_fields": doc.get("custom_fields"),   # [{field: id, value: ...}]
        "page_count": doc.get("page_count"),
        "added": doc.get("added"),
    }


@mcp.tool()
async def update_document(
    document_id: int,
    title: str | None = None,
    correspondent: str | None = None,
    document_type: str | None = None,
    tags: list[str] | None = None,
    created_date: str | None = None,
    storage_path: str | None = None,
    custom_fields: list[dict] | None = None,
    content: str | None = None,
) -> dict:
    """Update metadata of a document in Paperless-NGX.

    Only the fields you provide will be updated (PATCH semantics).
    Use human-readable names for correspondent, document_type, tags, and
    storage_path — they are resolved to IDs automatically.

    Args:
        document_id: Paperless document ID
        title: New document title
        correspondent: Correspondent name (must exist in Paperless)
        document_type: Document type name (must exist in Paperless)
        tags: The COMPLETE new tag list (must exist in Paperless). It
            REPLACES every tag the document has — a tag left out is removed.
            To add or remove tags while keeping the others, use
            ``modify_document_tags`` instead (also for a single document).
        created_date: Document creation date (YYYY-MM-DD)
        storage_path: Storage path name (must exist in Paperless)
        custom_fields: List of custom field dicts [{field: id, value: ...}]
        content: Replace the document's OCR/text content. Use to write back
            text re-OCR'd by a better engine. Note: this updates the searchable
            content only; the stored archive PDF is not regenerated.
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        await _ensure_caches(client)

        patch_data: dict = {}

        if title is not None:
            patch_data["title"] = title

        if correspondent is not None:
            corr_id = await _resolve(client, "correspondent", correspondent)
            if corr_id is None:
                return {"error": _ambiguity("correspondent", correspondent) or f"Unknown correspondent: '{correspondent}'"}
            patch_data["correspondent"] = corr_id

        if document_type is not None:
            dt_id = await _resolve(client, "document_type", document_type)
            if dt_id is None:
                return {"error": _ambiguity("document_type", document_type) or f"Unknown document type: '{document_type}'"}
            patch_data["document_type"] = dt_id

        if tags is not None:
            tag_ids, unresolved = await _resolve_tags(client, tags)
            if unresolved:
                return {"error": f"Unknown tags: {unresolved}"}
            patch_data["tags"] = tag_ids

        if created_date is not None:
            patch_data["created"] = created_date

        if storage_path is not None:
            sp_id = await _resolve(client, "storage_path", storage_path)
            if sp_id is None:
                return {"error": _ambiguity("storage_path", storage_path) or f"Unknown storage path: '{storage_path}'"}
            patch_data["storage_path"] = sp_id

        if custom_fields is not None:
            patch_data["custom_fields"] = custom_fields

        if content is not None:
            patch_data["content"] = content

        if not patch_data:
            return {"error": "No fields to update"}

        resp = await client.patch(
            f"{PAPERLESS_API_URL}/api/documents/{document_id}/",
            headers={**_headers(), "Content-Type": "application/json"},
            json=patch_data,
        )
        if resp.status_code == 404:
            return {"error": f"Document {document_id} not found"}
        resp.raise_for_status()
        doc = resp.json()
        await _ensure_ids_known(client, [doc])

    corr_id = doc.get("correspondent")
    dtype_id = doc.get("document_type")
    tag_ids = doc.get("tags") or []

    resolved_tags = []
    if tag_ids and _tag_cache:
        resolved_tags = [_tag_cache[tid] for tid in tag_ids if tid in _tag_cache]

    return {
        "id": doc["id"],
        "title": doc.get("title", ""),
        "correspondent": (_correspondent_cache or {}).get(corr_id) if corr_id else None,
        "document_type": (_document_type_cache or {}).get(dtype_id) if dtype_id else None,
        "tags": resolved_tags if resolved_tags else None,
        "storage_path": (_storage_path_cache or {}).get(doc.get("storage_path")) if doc.get("storage_path") else None,
    }


def _bulk_edit_error(resp: httpx.Response) -> str:
    """The reason Paperless gave for refusing a bulk edit, as one line."""
    try:
        body = resp.json()
    except ValueError:
        body = resp.text
    if isinstance(body, dict):
        parts = []
        for key, val in body.items():
            msgs = val if isinstance(val, list) else [val]
            parts.append(f"{key}: {'; '.join(str(m) for m in msgs)}")
        body = ", ".join(parts)
    return f"Paperless refused the tag change (HTTP {resp.status_code}): {body}"


@mcp.tool()
async def modify_document_tags(
    document_ids: list[int],
    add_tags: list[str] | None = None,
    remove_tags: list[str] | None = None,
) -> dict:
    """Add and/or remove tags on one or many documents in ONE call, keeping
    every other tag the documents already have.

    Use this to tag documents — never call ``update_document`` once per
    document for it: ``update_document(tags=…)`` REPLACES the whole tag list.
    One call covers any number of documents (Paperless bulk edit).

    Args:
        document_ids: Paperless document IDs to change (one or many).
        add_tags: Tag names to add (exact names; must exist in Paperless).
        remove_tags: Tag names to remove (exact names; must exist in Paperless).

    Returns ``{"modified": n, "document_ids": [...], "added_tags": [...],
    "removed_tags": [...]}``, or ``{"error": ...}`` — nothing is changed when
    a tag is unknown, a document does not exist or the token may not edit it.
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}

    ids = list(dict.fromkeys(document_ids or []))
    add = list(dict.fromkeys(add_tags or []))
    remove = list(dict.fromkeys(remove_tags or []))
    if not ids:
        return {"error": "No document_ids given"}
    if not add and not remove:
        return {"error": "Nothing to change: give add_tags and/or remove_tags"}
    both = sorted(set(add) & set(remove))
    if both:
        return {"error": f"Tags both added and removed: {both}"}

    async with httpx.AsyncClient(timeout=60.0) as client:
        tag_ids, unresolved = await _resolve_tags(client, add + remove)
        if unresolved:
            return {"error": f"Unknown tags: {unresolved}"}
        add_ids = list(dict.fromkeys(tag_ids[: len(add)]))
        remove_ids = list(dict.fromkeys(tag_ids[len(add):]))
        # Names match case-insensitively, so "Steuer" and "steuer" are one tag.
        clash = set(add_ids) & set(remove_ids)
        if clash:
            names = [n for n, i in zip(add, tag_ids[: len(add)]) if i in clash]
            return {"error": f"Tags both added and removed: {names}"}
        resp = await client.post(
            f"{PAPERLESS_API_URL}/api/documents/bulk_edit/",
            headers={**_headers(), "Content-Type": "application/json"},
            json={
                "documents": ids,
                "method": "modify_tags",
                "parameters": {"add_tags": add_ids, "remove_tags": remove_ids},
            },
        )
        if resp.status_code in (400, 403):
            return {"error": _bulk_edit_error(resp)}
        resp.raise_for_status()

    return {
        "modified": len(ids),
        "document_ids": ids,
        "added_tags": add,
        "removed_tags": remove,
    }


@mcp.tool()
async def delete_document(document_id: int) -> dict:
    """Delete a document from Paperless-NGX by ID.

    On Paperless-ngx 2.x this moves the document to the **trash** (a soft
    delete, recoverable for the instance's trash-retention window), not an
    immediate hard delete — so an over-eager de-duplication can still be
    undone from the Paperless UI. Use only after you have confirmed the
    document is a true duplicate (identical content) of one you are keeping.

    Args:
        document_id: Paperless document ID to delete.

    Returns ``{"deleted": true, "id": document_id}`` on success (HTTP 204),
    ``{"error": ...}`` on a missing id (404) or transport failure.
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.delete(
            f"{PAPERLESS_API_URL}/api/documents/{document_id}/",
            headers=_headers(),
        )
        if resp.status_code == 404:
            return {"error": f"Document {document_id} not found"}
        resp.raise_for_status()

    return {"deleted": True, "id": document_id}


# --- Duplicate detection + removal (dedupe_documents) ---
#
# Ported from the Renfield backend's paperless_dedupe_tool, which orchestrated the
# same logic across many MCP round-trips. Living here, it calls Paperless DIRECTLY
# through the same tool internals (``list_all_documents`` / ``get_document`` /
# ``delete_document``) and owns its own rate-limit handling + delete budget.

# Paperless-ngx REST rate-limits (a 429). The token bucket refills ~1/s, so a
# throttled enumeration / OCR fetch / delete is retried a handful of times with a
# short sleep rather than failing the whole sweep.
_DEDUPE_RATE_RETRY = 6      # attempts on a 429 before giving up on one call
_DEDUPE_RATE_SLEEP = 1.2    # seconds to wait for the bucket to refill
_DEDUPE_MAX_DELETE_SECONDS = 75  # wall-clock budget for the delete loop so one call
#                                  can't hang; extras not reached count as remaining.


def _dedupe_content_hash(text: str | None) -> str | None:
    """sha256 of the FULL OCR text, or None when there is no text to hash (a doc
    with no OCR content can never be *proven* identical → it must never be deleted)."""
    if not text:
        return None
    return hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()


def _dedupe_candidate_key(doc: dict) -> tuple:
    """Cheap metadata grouping key — narrows the set that needs a full-content
    fetch. Re-uploads / re-scans share correspondent, type, date and title."""
    created = (doc.get("created") or "")[:10]  # date only, YYYY-MM-DD
    return (
        (doc.get("correspondent") or "").strip().lower(),
        (doc.get("document_type") or "").strip().lower(),
        created,
        (doc.get("title") or "").strip().lower(),
    )


async def _dedupe_retry(make_coro):
    """Await an async Paperless operation, retrying ONLY on a rate-limit (Paperless
    returns HTTP 429, which the tool internals surface as an ``httpx.HTTPStatusError``;
    an older/other layer may instead return ``{"error": "...rate limit..."}``). Any
    other error is returned/raised as-is. ``make_coro`` is a zero-arg callable that
    returns a fresh coroutine each attempt (so it can actually be retried)."""
    last: dict = {"error": "rate_limited"}
    for _ in range(_DEDUPE_RATE_RETRY):
        try:
            res = await make_coro()
        except httpx.HTTPStatusError as exc:  # noqa: PERF203
            if exc.response is not None and exc.response.status_code == 429:
                await asyncio.sleep(_DEDUPE_RATE_SLEEP)
                continue
            raise
        err = str(res.get("error") or "") if isinstance(res, dict) else ""
        if err and "rate limit" in err.lower():
            await asyncio.sleep(_DEDUPE_RATE_SLEEP)
            last = res
            continue
        return res
    return last


async def _dedupe_build_groups(docs, fetch_content, metadata_match):
    """Group ``docs`` (as returned by ``list_all_documents``) into duplicate sets.

    Returns ``(dup_groups, skipped)`` where each group is
    ``{"ids": sorted[int], "text_differs": bool}`` (``text_differs`` marks a group
    detected via the metadata/page_count path, i.e. a re-scan with differing bytes).
    ``fetch_content(doc_id)`` is an async callable returning ``(content_or_None,
    error_bool)`` — injected so the byte-identical OCR fallback is unit-testable.

    Identity (any one sufficient):
      PASS 1 — identical file ``checksum`` (MD5): the strongest, cheapest signal;
               needs no per-doc fetch. Docs without a checksum fall through.
      PASS 2 — on everything NOT claimed by a checksum group:
        * metadata_match ON, NON-EMPTY title, every member carrying a page_count →
          sub-group by page_count. Same (correspondent, type, date, title, page_count)
          ⇒ the same document even when a re-scan's OCR bytes differ.
        * otherwise (match off / empty title / any missing page_count) → BYTE-IDENTICAL
          OCR fallback: fetch each member's full OCR text, sha256 it, group by hash; a
          member with no OCR text can't be proven identical → skipped, never deleted.
    """
    skipped = 0
    dup_groups: list[dict] = []

    # PASS 1 — exact checksum groups (byte-identical files).
    by_checksum: dict[str, list[int]] = {}
    for d in docs:
        if d.get("id") is None:
            continue
        cs = d.get("checksum")
        if cs:
            by_checksum.setdefault(cs, []).append(d["id"])
    claimed: set[int] = set()
    for ids in by_checksum.values():
        if len(ids) >= 2:
            dup_groups.append({"ids": sorted(ids), "text_differs": False})
            claimed.update(ids)

    # PASS 2 — metadata / OCR-hash on everything not already a byte-identical dup.
    candidates: dict[tuple, list[dict]] = {}
    for d in docs:
        if d.get("id") is None or d["id"] in claimed:
            continue
        candidates.setdefault(_dedupe_candidate_key(d), []).append(d)

    async def _byte_identical_groups(members: list[dict]) -> list[dict]:
        nonlocal skipped
        by_hash: dict[str, list[int]] = {}
        for m in members:
            content, err = await fetch_content(m["id"])
            if err:
                skipped += 1
                continue
            h = _dedupe_content_hash(content)
            if h is None:  # no OCR text → can't prove identity → never delete
                skipped += 1
                continue
            by_hash.setdefault(h, []).append(m["id"])
        return [
            {"ids": sorted(ids), "text_differs": False}
            for ids in by_hash.values()
            if len(ids) >= 2
        ]

    for meta_key, members in candidates.items():
        if len(members) < 2:
            continue
        title = meta_key[3]
        strong_metadata = (
            metadata_match
            and bool(title)
            and all(m.get("page_count") is not None for m in members)
        )
        if not strong_metadata:
            dup_groups.extend(await _byte_identical_groups(members))
            continue
        by_page: dict[object, list[dict]] = {}
        for m in members:
            by_page.setdefault(m["page_count"], []).append(m)
        for grp in by_page.values():
            if len(grp) < 2:
                continue
            ids_sorted = sorted(m["id"] for m in grp)
            # Members reaching pass 2 all have distinct-or-null checksums (identical
            # ones were claimed in pass 1), so a same-page_count group is a re-scan
            # with differing bytes → text_differs.
            checksums = {m.get("checksum") for m in grp}
            text_differs = len(checksums) > 1 or None in checksums
            dup_groups.append({"ids": ids_sorted, "text_differs": text_differs})
    return dup_groups, skipped


@mcp.tool()
async def dedupe_documents(
    dry_run: bool = True,
    max_delete: int = 200,
    metadata_match: bool = True,
) -> dict:
    """Find duplicate Paperless documents and (unless dry_run) delete the extras.

    Enumerates the WHOLE archive INDEX-INDEPENDENTLY via ``list_all_documents`` (so a
    stale search index can't hide copies), groups documents into duplicate sets, keeps
    the LOWEST id (the original) of each group and trashes the rest (Paperless 2.x →
    recoverable trash). A document is a duplicate of another when ANY of: identical
    file checksum; OR — with ``metadata_match`` — identical
    (correspondent, type, created-date, title, page_count) (catches re-scans whose OCR
    bytes differ); OR byte-identical OCR text. A member with no OCR text is never
    deleted (can't be proven identical).

    Rate-limit-safe: each Paperless call retries on a 429; the delete loop is bounded
    by ``max_delete`` AND a ~75 s wall-clock budget, then reports how many ``remaining``
    so the caller re-runs until 0. Only a COMPLETE enumeration sets ``complete=True``.

    Args:
        dry_run: True (default) → find + report only, delete nothing.
        max_delete: max extras to trash in this call (default 200; the rest remain).
        metadata_match: enable the metadata/page_count re-scan path (default True);
            False → byte-identical OCR matching only.

    Returns a dict with: scanned, groups, metadata_groups, duplicate_copies, kept,
    skipped, deleted, remaining, complete, dry_run, deleted_ids (plus a message).
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}

    max_delete = max(0, int(max_delete))

    # 1. Enumerate the whole archive (index-independent, carries checksum + page_count).
    listing = await _dedupe_retry(lambda: list_all_documents(include_checksum=True))
    if not isinstance(listing, dict) or listing.get("error"):
        err = listing.get("error") if isinstance(listing, dict) else "unknown"
        return {"error": f"enumeration failed: {err}"}
    summary = listing.get("summary") or {}
    docs = listing.get("results") or []
    total_count = summary.get("total_count")
    # complete ONLY on a full enumeration — never claim clean on a partial/truncated one.
    complete = (
        total_count is not None
        and len(docs) >= total_count
        and not summary.get("truncated")
    )

    async def _fetch_content(doc_id: int):
        res = await _dedupe_retry(
            lambda: get_document(doc_id, include_content=True)
        )
        if not isinstance(res, dict) or res.get("error"):
            return None, True
        return res.get("content"), False

    dup_groups, skipped = await _dedupe_build_groups(docs, _fetch_content, metadata_match)
    groups_found = len(dup_groups)
    metadata_groups = sum(1 for g in dup_groups if g["text_differs"])
    kept = groups_found  # one canonical original kept per group
    extras = [doc_id for g in dup_groups for doc_id in g["ids"][1:]]
    total_extras = len(extras)

    def _result(skipped_val, deleted, remaining, deleted_ids, message) -> dict:
        return {
            "scanned": len(docs),
            "groups": groups_found,
            "metadata_groups": metadata_groups,
            "duplicate_copies": total_extras,
            "kept": kept,
            "skipped": skipped_val,
            "deleted": deleted,
            "remaining": remaining,
            "complete": complete,
            "dry_run": dry_run,
            "deleted_ids": deleted_ids,
            "message": message,
        }

    partial = "" if complete else " (archive only PARTIALLY enumerated — re-run)"

    if dry_run or total_extras == 0 or max_delete == 0:
        if total_extras == 0:
            msg = f"No duplicates found in {len(docs)} documents{partial}."
        else:
            msg = (
                f"{groups_found} duplicate group(s), {total_extras} extra copies "
                f"({kept} originals kept); nothing deleted (dry_run){partial}."
            )
        return _result(skipped, 0, total_extras, [], msg)

    # 2. Delete a bounded batch of extras (keep the lowest id of each group).
    deadline = time.monotonic() + _DEDUPE_MAX_DELETE_SECONDS
    deleted_ids: list[int] = []
    deleted_set: set[int] = set()
    delete_failed = 0
    for doc_id in extras[:max_delete]:
        if time.monotonic() >= deadline:
            break
        res = await _dedupe_retry(lambda did=doc_id: delete_document(did))
        if isinstance(res, dict) and res.get("deleted"):
            # Circuit-breaker: a "success" for an id we already deleted this call means
            # something is looping — stop rather than double-count / spin forever.
            if doc_id in deleted_set:
                break
            deleted_ids.append(doc_id)
            deleted_set.add(doc_id)
        else:
            delete_failed += 1
    remaining = total_extras - len(deleted_ids)
    total_skipped = skipped + delete_failed

    parts = [f"Trashed {len(deleted_ids)} duplicate(s)"]
    if remaining > 0:
        parts.append(f"{remaining} of {total_extras} copies remain — re-run to continue")
    if total_skipped:
        parts.append(f"{total_skipped} document(s) could not be checked/deleted")
    if not complete:
        parts.append("the archive was only partially enumerated")
    return _result(total_skipped, len(deleted_ids), remaining, deleted_ids, ". ".join(parts) + ".")


# --- Search-index health (Fix B) ------------------------------------------------
#
# What Paperless actually offers (verified against paperless-ngx `dev`, Tantivy
# backend, 2026-09):
#   * a FULL rebuild exists only as the management command
#     ``document_index reindex [--recreate|--if-needed]`` — a shell inside the
#     Paperless container, NOT reachable over REST;
#   * ``POST /api/tasks/run/`` accepts only train_classifier / sanity_check;
#     ``index_optimize`` is a no-op on Tantivy;
#   * ``GET /api/status/`` reports ``tasks.index_status`` OK/ERROR — whether the
#     index can be OPENED, not whether it is COMPLETE;
#   * ``PATCH /api/documents/<id>/`` re-indexes that one document
#     (``DocumentViewSet.update`` → ``get_backend().add_or_update``).
# So the only REST-reachable heal is a per-document re-save, and completeness can
# only be measured per document: list ids from the DB (index-independent), then
# ask the index for each id.

_INDEX_MAX_SAMPLE = 200
_INDEX_MAX_TOUCH = 100
_INDEX_BUDGET_SECONDS = 120  # wall-clock budget so one call can't hang
_INDEX_REPROBE_DELAY_S = 1.0  # let a just-committed index write become visible
_INDEX_CONTROL_CANDIDATES = 5  # newest page-1 docs tried as a positive control
# paperless-ngx WorkflowTrigger.WorkflowTriggerType.DOCUMENT_UPDATED
_WORKFLOW_TRIGGER_DOCUMENT_UPDATED = 3


async def _index_status(client: httpx.AsyncClient) -> tuple[str | None, str | None]:
    """``(index_status, index_error)`` from ``/api/status/``. ``(None, None)`` when
    the endpoint is unavailable (older Paperless, or the token lacks
    view_system_monitoring) — absence of evidence, never a verdict."""
    try:
        resp = await client.get(f"{PAPERLESS_API_URL}/api/status/", headers=_headers())
    except httpx.HTTPError:
        return None, None
    if resp.status_code != 200:
        return None, None
    try:
        tasks = (resp.json() or {}).get("tasks") or {}
    except ValueError:
        return None, None
    err = tasks.get("index_error")
    return tasks.get("index_status"), (str(err)[:300] if err else None)


async def _index_list_page(client: httpx.AsyncClient, page: int, page_size: int) -> dict | None:
    """One page of documents from the DATABASE, newest id first — no ``query`` is
    sent, so the search index is not involved. ``None`` past the last page (DRF
    answers 404 "Invalid page")."""
    resp = await client.get(
        f"{PAPERLESS_API_URL}/api/documents/",
        params={
            "ordering": "-id",
            "page": page,
            "page_size": page_size,
            "fields": "id,title,added",
        },
        headers=_headers(),
    )
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json()


def _paperless_major(resp: httpx.Response) -> int | None:
    """Major version from the ``X-Version`` header Paperless sends to signed-in
    clients, None when it is absent or unreadable."""
    try:
        return int(str(resp.headers.get("X-Version")).split(".")[0])
    except ValueError:
        return None


async def _index_contains(client: httpx.AsyncClient, doc_id: int) -> bool | None:
    """Is ``doc_id`` in the search index? The probe depends on the Paperless version:

    * up to 2.x ``query=id:<n>`` hits exactly the indexed document;
    * from 3.0 on ``id`` is no public query field. Paperless does not reject the
      query but runs it as plain text, which returns unrelated documents and makes
      indexed ones look missing. There ``query=*`` matches the whole index and is
      intersected with the database filter ``id__in``. (Not for 2.x: on its Whoosh
      index ``*`` takes longer than the request timeout.)

    ``None`` when Paperless rejects the query (HTTP 400) — the probe syntax is then
    not supported and NOTHING may be concluded from it."""

    async def _search(**params) -> httpx.Response:
        return await client.get(
            f"{PAPERLESS_API_URL}/api/documents/",
            params={**params, "page_size": 5, "fields": "id"},
            headers=_headers(),
        )

    resp = await _search(query=f"id:{doc_id}")
    if (_paperless_major(resp) or 0) >= 3:
        resp = await _search(query="*", id__in=str(doc_id))
    if resp.status_code == 400:
        return None
    resp.raise_for_status()
    return any(r.get("id") == doc_id for r in (resp.json() or {}).get("results") or [])


async def _index_touch(client: httpx.AsyncClient, doc_id: int) -> str:
    """Re-save a document with an EMPTY partial update so Paperless re-indexes it.

    Verified against paperless-ngx ``DocumentViewSet.update``: it calls
    ``get_backend().add_or_update(doc)`` and ``document_updated.send(...)``
    unconditionally, whatever the request body contains. An empty body therefore
    sets no field — it cannot overwrite a title (or anything else) a user edited
    after the listing was read — but it DOES bump ``modified`` and it DOES run every
    enabled workflow with a "Document Updated" trigger (see
    ``_active_update_workflows``; those may assign tags/owner/permissions, send mail
    or call webhooks).

    Returns ``"ok"``, or ``"gone"`` when the document no longer exists (404)."""
    resp = await client.patch(
        f"{PAPERLESS_API_URL}/api/documents/{doc_id}/",
        headers={**_headers(), "Content-Type": "application/json"},
        json={},
    )
    if resp.status_code == 404:
        return "gone"
    resp.raise_for_status()
    return "ok"


async def _active_update_workflows(client: httpx.AsyncClient) -> int | None:
    """Number of ENABLED Paperless workflows with a "Document Updated" trigger
    (``WorkflowTrigger.type == 3`` in paperless-ngx). Each would run once for every
    healed document. ``None`` when this cannot be verified — endpoint missing, no
    permission, or an unexpected payload shape; callers MUST treat ``None`` as
    blocking (fail closed)."""
    try:
        workflows = await _fetch_all_pages(client, f"{PAPERLESS_API_URL}/api/workflows/")
    except (httpx.HTTPError, ValueError):
        return None
    count = 0
    for wf in workflows:
        if not isinstance(wf, dict):
            return None
        if wf.get("enabled", True) is False:
            continue
        triggers = wf.get("triggers")
        if not isinstance(triggers, list):
            return None
        for trigger in triggers:
            if not isinstance(trigger, dict) or "type" not in trigger:
                return None
            try:
                trigger_type = int(trigger["type"])
            except (TypeError, ValueError):
                return None
            if trigger_type == _WORKFLOW_TRIGGER_DOCUMENT_UPDATED:
                count += 1
                break
    return count


def _parse_added(value) -> float | None:
    """Epoch seconds of a Paperless ``added`` ISO timestamp, None if unparseable."""
    if not isinstance(value, str) or not value:
        return None
    from datetime import datetime

    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _index_verdict(found: int, missing: int, proven: bool = False) -> str:
    """Pure verdict over one probed sample.

    * nothing eligible                  → ``empty``
    * every sampled doc found           → ``healthy``
    * missing, and the probe is PROVEN  → ``degraded`` — proof is a found doc on the
                                          same page, a found positive control, or a
                                          proof the caller carried over from an
                                          earlier call
    * missing, probe unproven           → ``inconclusive`` — equally consistent with
                                          a wiped index and with a probe this
                                          Paperless does not understand
    """
    if found == 0 and missing == 0:
        return "empty"
    if missing == 0:
        return "healthy"
    if found > 0 or proven:
        return "degraded"
    return "inconclusive"


async def _find_positive_control(
    client: httpx.AsyncClient, *, exclude: set[int], min_age_seconds: int, deadline: float
) -> tuple[int | None, bool]:
    """Probe a few of the NEWEST eligible documents (page 1) that are not on the
    page being judged. One hit proves the id probe works on this Paperless, so an
    entirely-missing OLDER page is a real gap — the shape of an index that lost its
    old documents, where no page below the boundary contains a single hit.
    Returns ``(last_control_id_tried, found)``."""
    listing = await _dedupe_retry(
        lambda: _index_list_page(client, 1, _INDEX_CONTROL_CANDIDATES * 4)
    )
    if not isinstance(listing, dict) or listing.get("error"):
        return None, False
    now = time.time()
    tried = 0
    last: int | None = None
    for d in listing.get("results") or []:
        doc_id = d.get("id")
        if doc_id is None or doc_id in exclude:
            continue
        added = _parse_added(d.get("added"))
        if added is not None and now - added < min_age_seconds:
            continue
        if tried >= _INDEX_CONTROL_CANDIDATES or time.monotonic() >= deadline:
            break
        tried += 1
        last = doc_id
        hit = await _dedupe_retry(lambda did=doc_id: _index_contains(client, did))
        if hit is True:
            return doc_id, True
        if hit is not False:  # rejected probe / persistent 429 — no evidence
            break
    return last, False


@mcp.tool()
async def search_index_health(
    sample_size: int = 50,
    page: int = 1,
    heal: bool = False,
    max_touch: int = 25,
    min_age_seconds: int = 900,
    probe_proven: bool = False,
    exclude_ids: list[int] | None = None,
    allow_workflows: bool = False,
) -> dict:
    """Check whether the Paperless full-text SEARCH INDEX actually contains the
    documents in the database, and (with ``heal``) re-index the ones it lacks.

    A stale/partial index makes documents unfindable by full-text search while
    they still exist. Paperless's own status only says whether the index can be
    OPENED, so this measures completeness per document: it takes one page of
    document ids from the database (newest first, index-independent) and asks the
    index for each id (see ``_index_contains``).

    Misses only count once the probe is PROVEN to work: a document on the same page
    was found, OR a positive control (a recent document from page 1) was found in
    this call, OR the caller passes ``probe_proven`` from an earlier call. The
    output ``probe_proven`` reports only evidence gathered in THIS call, so a
    caller's persisted proof can expire.

    Verdicts: ``healthy`` · ``degraded`` (proven misses) · ``inconclusive``
    (misses with an unproven probe, a rejected probe, or a sample cut short — with
    ``heal`` ONE canary is re-saved and re-probed; only if it then appears is the
    verdict upgraded) · ``index_error`` (Paperless reports the index cannot be
    opened — a re-save cannot fix that; run ``document_index reindex`` on the
    Paperless host) · ``empty`` (nothing old enough to judge on this page).

    Healing sends an EMPTY partial update per missing document; Paperless re-indexes
    on every document update. It sets no field, never deletes, never reprocesses or
    re-OCRs, and touches at most ``max_touch`` documents per call. It is NOT free of
    side effects: Paperless bumps ``modified`` and runs every enabled workflow with
    a "Document Updated" trigger once per touched document (such workflows may
    assign tags, owner or permissions, send e-mail or call webhooks). Therefore the
    heal is REFUSED (``heal_blocked="workflows"``, or ``"workflows_unverifiable"``
    when ``/api/workflows/`` cannot be read) unless ``allow_workflows`` is set.

    Documents added less than ``min_age_seconds`` ago are skipped (indexing may
    still be in flight); ids in ``exclude_ids`` (given up by the caller) are never
    touched. Rate-limit-safe: every request retries on HTTP 429; one call has a
    120 s budget, and anything the budget cuts off is reported as unfinished
    (``complete=False``, ``unverified_ids``), never as a failed heal.

    Args:
        sample_size: documents per page to probe (1..200).
        page: page over the id-descending document list (1-based); the result's
            ``next_page`` lets a scheduler walk the whole archive across calls.
        heal: re-save + re-probe missing documents (default False = detect only).
        max_touch: max documents re-saved in this call (0..100).
        min_age_seconds: skip documents added more recently than this.
        probe_proven: the caller already proved the id probe works on this Paperless.
        exclude_ids: documents that must not be re-saved (e.g. repeatedly unhealable).
        allow_workflows: heal even while "Document Updated" workflows are active.

    Returns a dict with: index_check (contract marker), verdict, db_total, page,
    next_page, sampled, found, missing, found_ids, missing_ids, control_id,
    control_found, probe_proven, index_status, index_error, heal_attempted,
    heal_blocked, blocking_workflows, touched, healed, healed_ids,
    still_missing_ids (re-saved and re-probed, still absent), skipped_ids (could
    not be re-saved, e.g. deleted meanwhile), excluded_ids, unverified_ids
    (re-saved but not re-probed), complete, message.
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}

    sample_size = max(1, min(int(sample_size), _INDEX_MAX_SAMPLE))
    page = max(1, int(page))
    max_touch = max(0, min(int(max_touch), _INDEX_MAX_TOUCH))
    min_age_seconds = max(0, int(min_age_seconds))
    exclude = {int(i) for i in (exclude_ids or [])}
    deadline = time.monotonic() + _INDEX_BUDGET_SECONDS

    result: dict = {
        "index_check": True,
        "verdict": "empty",
        "db_total": None,
        "page": page,
        "next_page": None,
        "sampled": 0,
        "found": 0,
        "missing": 0,
        "found_ids": [],
        "missing_ids": [],
        "control_id": None,
        "control_found": False,
        "probe_proven": False,
        "index_status": None,
        "index_error": None,
        "heal_attempted": False,
        "heal_blocked": None,
        "blocking_workflows": 0,
        "touched": 0,
        "healed": 0,
        "healed_ids": [],
        "still_missing_ids": [],
        "skipped_ids": [],
        "excluded_ids": [],
        "unverified_ids": [],
        # False when the wall-clock budget cut the call short — partial results are
        # still reported, but never as healthy and never as a failed heal.
        "complete": True,
        "message": "",
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        status, index_error = await _index_status(client)
        result["index_status"], result["index_error"] = status, index_error
        if isinstance(status, str) and status.upper() == "ERROR":
            result["verdict"] = "index_error"
            result["message"] = (
                "Paperless reports the search index cannot be opened; a per-document "
                "re-save cannot repair that — run `document_index reindex` on the "
                "Paperless host."
            )
            return result

        listing = await _dedupe_retry(lambda: _index_list_page(client, page, sample_size))
        if listing is None:
            result["message"] = f"Page {page} is past the end of the archive."
            return result
        if not isinstance(listing, dict) or listing.get("error"):
            return {"error": f"document listing failed: {listing.get('error') if isinstance(listing, dict) else 'unknown'}"}
        result["db_total"] = listing.get("count")
        if listing.get("next"):
            result["next_page"] = page + 1

        now = time.time()
        eligible: list[dict] = []
        for d in listing.get("results") or []:
            if d.get("id") is None:
                continue
            added = _parse_added(d.get("added"))
            if added is not None and now - added < min_age_seconds:
                continue  # too new — indexing may legitimately still be running
            eligible.append(d)

        found_docs: list[dict] = []
        missing_docs: list[dict] = []
        for d in eligible:
            if time.monotonic() >= deadline:
                result["complete"] = False
                break
            hit = await _dedupe_retry(lambda did=d["id"]: _index_contains(client, did))
            if isinstance(hit, dict):
                # _dedupe_retry gave up (persistent 429): an unanswered probe is
                # neither a hit nor a miss — stop sampling, report incomplete.
                result["complete"] = False
                break
            if hit is None:
                # Paperless rejected the probe query: the syntax is unsupported here,
                # so no miss can be trusted. Report and stop — never heal on this.
                result["verdict"] = "inconclusive"
                result["message"] = (
                    "Paperless rejected the id probe query (HTTP 400); index "
                    "completeness cannot be measured on this version."
                )
                return result
            (found_docs if hit else missing_docs).append(d)

        result["sampled"] = len(found_docs) + len(missing_docs)
        result["found"] = len(found_docs)
        result["missing"] = len(missing_docs)
        result["found_ids"] = [d["id"] for d in found_docs]
        result["missing_ids"] = [d["id"] for d in missing_docs]
        result["excluded_ids"] = [d["id"] for d in missing_docs if d["id"] in exclude]

        # Proof that the probe works, gathered in THIS call.
        evidence = bool(found_docs)
        if missing_docs and not evidence and not probe_proven and result["complete"]:
            control_id, control_found = await _find_positive_control(
                client,
                exclude={d["id"] for d in eligible},
                min_age_seconds=min_age_seconds,
                deadline=deadline,
            )
            result["control_id"], result["control_found"] = control_id, control_found
            evidence = control_found
        result["probe_proven"] = evidence

        verdict = _index_verdict(
            len(found_docs), len(missing_docs), proven=evidence or bool(probe_proven)
        )
        if verdict == "healthy" and not result["complete"]:
            verdict = "inconclusive"  # a cut-short sample never reads healthy

        async def _touch_and_reprobe(docs: list[dict]) -> tuple[list[int], list[int]]:
            """Re-save then re-probe. Returns ``(healed, still_missing)``; documents
            that could not be re-saved go to ``skipped_ids``, re-saved ones the time
            budget left un-probed to ``unverified_ids``. Documents the budget left
            untouched are reported nowhere but ``missing_ids`` (next call)."""
            healed_ids: list[int] = []
            still: list[int] = []
            touched: list[dict] = []
            for d in docs:
                if time.monotonic() >= deadline:
                    result["complete"] = False
                    break
                try:
                    outcome = await _dedupe_retry(lambda did=d["id"]: _index_touch(client, did))
                except httpx.HTTPError:
                    outcome = None
                if outcome == "ok":
                    touched.append(d)
                else:
                    # deleted meanwhile (404), refused, or persistently rate-limited:
                    # nothing was re-saved, so it is not a failed heal.
                    result["skipped_ids"].append(d["id"])
            result["touched"] += len(touched)
            if touched:
                await asyncio.sleep(_INDEX_REPROBE_DELAY_S)
            for d in touched:
                if time.monotonic() >= deadline:
                    result["complete"] = False
                    result["unverified_ids"].append(d["id"])
                    continue
                hit = await _dedupe_retry(lambda did=d["id"]: _index_contains(client, did))
                if hit is True:
                    healed_ids.append(d["id"])
                elif hit is False:
                    still.append(d["id"])
                else:  # rejected / rate-limited re-probe — no evidence either way
                    result["unverified_ids"].append(d["id"])
            return healed_ids, still

        touchable = [d for d in missing_docs if d["id"] not in exclude]
        if heal and max_touch > 0 and verdict in ("degraded", "inconclusive") and touchable:
            if not allow_workflows:
                blocking = await _active_update_workflows(client)
                if blocking is None:
                    result["heal_blocked"] = "workflows_unverifiable"
                elif blocking > 0:
                    result["heal_blocked"] = "workflows"
                    result["blocking_workflows"] = blocking
        if (
            heal and max_touch > 0 and verdict in ("degraded", "inconclusive")
            and touchable and not result["heal_blocked"]
        ):
            result["heal_attempted"] = True
            budget = max_touch
            remaining_missing = list(touchable)
            healed_ids: list[int] = []
            still_ids: list[int] = []
            if verdict == "inconclusive":
                # Canary: re-save ONE document. If it then shows up, the probe works
                # and the index really is missing documents → proceed as degraded.
                canary = remaining_missing.pop(0)
                c_healed, c_still = await _touch_and_reprobe([canary])
                healed_ids += c_healed
                still_ids += c_still
                budget -= 1
                if c_healed:
                    verdict = "degraded"
                    result["probe_proven"] = True
                else:
                    remaining_missing = []  # unproven — touch nothing more
            if verdict == "degraded" and budget > 0 and remaining_missing:
                h, s = await _touch_and_reprobe(remaining_missing[:budget])
                healed_ids += h
                still_ids += s
            result["healed"] = len(healed_ids)
            result["healed_ids"] = healed_ids
            result["still_missing_ids"] = still_ids

    result["verdict"] = verdict
    parts = [
        f"verdict={verdict}",
        f"sampled={result['sampled']}",
        f"missing={result['missing']}",
    ]
    if result["control_found"]:
        parts.append(f"control={result['control_id']}")
    if result["heal_blocked"]:
        parts.append(f"heal_blocked={result['heal_blocked']}")
    if result["heal_attempted"]:
        parts.append(f"touched={result['touched']} healed={result['healed']}")
    if result["skipped_ids"]:
        parts.append(f"skipped={len(result['skipped_ids'])}")
    if not result["complete"]:
        parts.append("cut short by the time budget")
    result["message"] = ", ".join(parts)
    return result


@mcp.tool()
async def reprocess_document(document_id: int) -> dict:
    """Trigger reprocessing of a document in Paperless-NGX.

    This re-runs OCR and content extraction on the document.
    Useful after changing OCR settings or when content was not extracted correctly.

    Args:
        document_id: Paperless document ID
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{PAPERLESS_API_URL}/api/documents/bulk_edit/",
            headers={**_headers(), "Content-Type": "application/json"},
            json={"documents": [document_id], "method": "reprocess"},
        )
        resp.raise_for_status()

    return {"id": document_id, "status": "reprocessing"}


@mcp.tool()
async def list_custom_fields() -> dict:
    """List all custom field definitions from Paperless-NGX.

    Returns field IDs, names, data types (string, url, date, boolean, integer, float, monetary, document_link, select).
    Use this to discover available custom fields before auditing documents.
    """
    api_url = os.environ.get("PAPERLESS_API_URL", "")
    token = os.environ.get("PAPERLESS_API_TOKEN", "")
    if not api_url or not token:
        return {"error": "PAPERLESS_API_URL and PAPERLESS_API_TOKEN must be set"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(
            f"{api_url}/api/custom_fields/",
            headers=_headers(),
        )
        resp.raise_for_status()
        data = resp.json()

    fields = []
    for f in data.get("results", data if isinstance(data, list) else []):
        fields.append({
            "id": f["id"],
            "name": f["name"],
            "data_type": f.get("data_type", "string"),
            "extra_data": f.get("extra_data"),
        })

    return {"fields": fields}


@mcp.tool()
async def list_storage_paths() -> dict:
    """List all storage paths from Paperless-NGX.

    Returns path IDs and path strings. Use to discover available storage paths
    for document organization.
    """
    api_url = os.environ.get("PAPERLESS_API_URL", "")
    token = os.environ.get("PAPERLESS_API_TOKEN", "")
    if not api_url or not token:
        return {"error": "PAPERLESS_API_URL and PAPERLESS_API_TOKEN must be set"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        fresh = await _refresh(client, "storage_path")  # fresh, like the other listings
    paths = [{"id": pid, "path": pname} for pid, pname in fresh.items()]
    return {"paths": paths}


# --- Taxonomy list tools (siblings of list_storage_paths) ---
#
# These three exist so Renfield's LLM-metadata extractor can fetch the
# current Paperless taxonomy in one round-trip per dimension. The
# underlying caches are already populated by ``_ensure_caches``; these
# tools are thin read-only accessors that shape the response as
# ``{"items": [{"id": ..., "name": ...}]}``, matching the convention
# consumer code expects.


@mcp.tool()
async def list_correspondents() -> dict:
    """List all correspondents from Paperless-NGX.

    Returns correspondent IDs and names. Use to discover which
    correspondents already exist before creating a new one via
    ``create_correspondent`` and as the taxonomy input for LLM-driven
    metadata extraction.
    """
    if not PAPERLESS_API_URL or not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_URL and PAPERLESS_API_TOKEN must be set"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        # A listing is the taxonomy as Paperless has it NOW — never the copy
        # this process loaded at start (entries created elsewhere were missing).
        fresh = await _refresh(client, "correspondent")
    items = [{"id": cid, "name": cname} for cid, cname in fresh.items()]
    return {"items": items}


@mcp.tool()
async def list_document_types() -> dict:
    """List all document types from Paperless-NGX.

    Returns document-type IDs and names. Use to discover which types
    already exist before creating a new one via ``create_document_type``
    and as the taxonomy input for LLM-driven metadata extraction.
    """
    if not PAPERLESS_API_URL or not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_URL and PAPERLESS_API_TOKEN must be set"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        # A listing is the taxonomy as Paperless has it NOW — never the copy
        # this process loaded at start (entries created elsewhere were missing).
        fresh = await _refresh(client, "document_type")
    items = [{"id": did, "name": dname} for did, dname in fresh.items()]
    return {"items": items}


@mcp.tool()
async def list_tags() -> dict:
    """List all tags from Paperless-NGX.

    Returns tag IDs and names. Use to discover which tags already exist
    before creating a new one via ``create_tag`` and as the taxonomy
    input for LLM-driven metadata extraction.
    """
    if not PAPERLESS_API_URL or not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_URL and PAPERLESS_API_TOKEN must be set"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        # A listing is the taxonomy as Paperless has it NOW — never the copy
        # this process loaded at start (entries created elsewhere were missing).
        fresh = await _refresh(client, "tag")
    items = [{"id": tid, "name": tname} for tid, tname in fresh.items()]
    return {"items": items}


# --- Taxonomy create tools ---
#
# These four tools exist so Renfield's LLM-metadata extractor can propose
# new correspondents / document_types / tags / storage_paths at confirm
# time, and on user approval create them via a single tool call rather
# than asking the user to open the Paperless admin UI.
#
# Every create_* tool:
#   1. Pre-checks the name via ``_resolve`` (the cache, refreshed once on a
#      miss, so an entry created elsewhere is seen) — if it is already present
#      (exact, case-insensitive, or for non-tags an unambiguous substring),
#      returns an ``already_exists`` error with the existing id rather than
#      creating a duplicate. Tags match exactly only: "Auto" is creatable
#      next to "Autoversicherung".
#   2. POSTs to the Paperless API endpoint.
#   3. Invalidates the corresponding in-process cache so the next
#      ``_ensure_caches`` reflects the new entry.


@mcp.tool()
async def create_correspondent(name: str) -> dict:
    """Create a new correspondent in Paperless-NGX.

    Rejects duplicates (exact or near-match against existing cache). On
    success, invalidates the correspondent cache so subsequent reads see
    the new entry.

    Args:
        name: Correspondent name (must not be empty or already exist).
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}
    if not name or not name.strip():
        return {"error": "name must not be empty"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        await _ensure_caches(client)

        existing_id = await _existing_for_create(client, "correspondent", name)
        if existing_id is not None:
            return {
                "error": "already_exists",
                "existing_id": existing_id,
                "existing_name": (_correspondent_cache or {}).get(existing_id),
            }

        resp = await client.post(
            f"{PAPERLESS_API_URL}/api/correspondents/",
            headers={**_headers(), "Content-Type": "application/json"},
            json={"name": name.strip()},
        )
        if resp.status_code == 400:
            # Paperless rejects duplicates server-side too (case-sensitive).
            # Surface the server's response rather than retrying.
            return {"error": "bad_request", "details": resp.text}
        resp.raise_for_status()

    created = resp.json()
    _remember_created("correspondent", created["id"], created["name"])
    return {"id": created["id"], "name": created["name"]}


@mcp.tool()
async def create_document_type(name: str) -> dict:
    """Create a new document type in Paperless-NGX.

    Rejects duplicates and invalidates the document_type cache on success.

    Args:
        name: Document type name (must not be empty or already exist).
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}
    if not name or not name.strip():
        return {"error": "name must not be empty"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        await _ensure_caches(client)

        existing_id = await _existing_for_create(client, "document_type", name)
        if existing_id is not None:
            return {
                "error": "already_exists",
                "existing_id": existing_id,
                "existing_name": (_document_type_cache or {}).get(existing_id),
            }

        resp = await client.post(
            f"{PAPERLESS_API_URL}/api/document_types/",
            headers={**_headers(), "Content-Type": "application/json"},
            json={"name": name.strip()},
        )
        if resp.status_code == 400:
            return {"error": "bad_request", "details": resp.text}
        resp.raise_for_status()

    created = resp.json()
    _remember_created("document_type", created["id"], created["name"])
    return {"id": created["id"], "name": created["name"]}


@mcp.tool()
async def create_tag(name: str, color: str | None = None) -> dict:
    """Create a new tag in Paperless-NGX.

    Rejects duplicates and invalidates the tag cache on success.

    Args:
        name: Tag name (must not be empty or already exist).
        color: Optional hex color like ``"#a6cee3"``. Paperless assigns
               a default if omitted.
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}
    if not name or not name.strip():
        return {"error": "name must not be empty"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        await _ensure_caches(client)

        existing_id = await _existing_for_create(client, "tag", name)
        if existing_id is not None:
            return {
                "error": "already_exists",
                "existing_id": existing_id,
                "existing_name": (_tag_cache or {}).get(existing_id),
            }

        payload: dict = {"name": name.strip()}
        if color:
            payload["color"] = color

        resp = await client.post(
            f"{PAPERLESS_API_URL}/api/tags/",
            headers={**_headers(), "Content-Type": "application/json"},
            json=payload,
        )
        if resp.status_code == 400:
            return {"error": "bad_request", "details": resp.text}
        resp.raise_for_status()

    created = resp.json()
    _remember_created("tag", created["id"], created["name"])
    return {
        "id": created["id"],
        "name": created["name"],
        "color": created.get("color"),
    }


@mcp.tool()
async def create_storage_path(name: str, path: str) -> dict:
    """Create a new storage path in Paperless-NGX.

    Storage paths are templates for where Paperless saves the original
    file on disk. Typical shapes:
        ``{created_year}/{correspondent}/{title}``
        ``/steuer/{created_year}``

    Rejects duplicates (by name match) and invalidates the storage_path
    cache on success.

    Args:
        name: Display name shown in Paperless UI (must not be empty).
        path: Path template. See Paperless docs for available placeholders.
    """
    if not PAPERLESS_API_URL:
        return {"error": "PAPERLESS_API_URL not configured"}
    if not PAPERLESS_API_TOKEN:
        return {"error": "PAPERLESS_API_TOKEN not configured"}
    if not name or not name.strip():
        return {"error": "name must not be empty"}
    if not path or not path.strip():
        return {"error": "path must not be empty"}

    async with httpx.AsyncClient(timeout=30.0) as client:
        await _ensure_caches(client)

        # Storage-path cache values are the path strings themselves (see
        # _ensure_caches). We resolve against both the name and the path
        # to avoid creating a second entry that duplicates a path.
        existing_id = await _existing_for_create(client, "storage_path", name)
        if existing_id is None:
            existing_id = await _existing_for_create(client, "storage_path", path)
        if existing_id is not None:
            return {
                "error": "already_exists",
                "existing_id": existing_id,
                "existing_path": (_storage_path_cache or {}).get(existing_id),
            }

        resp = await client.post(
            f"{PAPERLESS_API_URL}/api/storage_paths/",
            headers={**_headers(), "Content-Type": "application/json"},
            json={"name": name.strip(), "path": path.strip()},
        )
        if resp.status_code == 400:
            return {"error": "bad_request", "details": resp.text}
        resp.raise_for_status()

    created = resp.json()
    # the storage-path cache is keyed on the path string (see _refresh)
    _remember_created(
        "storage_path", created["id"], created.get("path") or created.get("name", "")
    )
    return {
        "id": created["id"],
        "name": created["name"],
        "path": created.get("path"),
    }


def main():
    """Entry point for console script and python -m."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
