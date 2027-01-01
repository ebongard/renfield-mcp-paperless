# renfield-mcp-paperless

MCP server for [Paperless-NGX](https://docs.paperless-ngx.com/) document search with compact responses and ID resolution.

Replaces other MCP Servers which might return full document objects including OCR content (~2KB each), causing token budget issues when the LLM processes search results.

## What it does

- Uses Paperless `?fields=id,title,correspondent,document_type,storage_path` for server-side field selection
- Resolves integer IDs to human-readable names (e.g. correspondent `178` → `"IONOS SE"`)
- Resolves names back to IDs for filters and writes. Tags match exactly (case-insensitive); correspondents, document types and storage paths also accept a substring when exactly one entry matches. Two candidates give an `Ambiguous …` error that names them, never a guess.
- Keeps the taxonomy (correspondents, document types, storage paths, tags) cached per process, and reloads one dimension when a name or an id misses. An entry created in the Paperless UI is therefore found without a restart. The `list_*` tools always read fresh.
- Returns compact results (~100-200 bytes per document vs ~2-3KB)
- Supports pagination

## Installation

```bash
pip install git+https://github.com/ebongard/renfield-mcp-paperless.git
```

## Configuration

Set environment variables:

```bash
PAPERLESS_API_URL=http://your-paperless-url
PAPERLESS_API_TOKEN=your-api-token
```

Get the API token from: Paperless-NGX → Profile → Auth Tokens.

## Usage

### As a CLI

```bash
renfield-mcp-paperless
```

### As a Python module

```bash
python -m renfield_mcp_paperless
```

### MCP server config (stdio transport)

```yaml
- name: paperless
  transport: stdio
  command: python
  args: ["-m", "renfield_mcp_paperless"]
```

## Tool: `search_documents`

| Parameter        | Type      | Default    | Description                                                        |
|------------------|-----------|------------|--------------------------------------------------------------------|
| `query`          | str       | —          | Full-text search (Paperless requires every word)                   |
| `document_type`  | str       | —          | Document type name                                                 |
| `correspondent`  | str       | —          | Correspondent name                                                 |
| `tags`           | list[str] | —          | Tag names (any of them)                                            |
| `storage_path`   | str       | —          | Storage path name                                                  |
| `ordering`       | str       | `-created` | Sort order                                                         |
| `date_from`      | str       | —          | DOCUMENT date on or after (YYYY-MM-DD) — Paperless `created`       |
| `date_to`        | str       | —          | DOCUMENT date on or before (YYYY-MM-DD)                            |
| `added_after`    | str       | —          | UPLOAD day on or after (YYYY-MM-DD) — Paperless `added`            |
| `added_before`   | str       | —          | UPLOAD day on or before (YYYY-MM-DD)                               |
| `created_after`  | str       | —          | Deprecated alias of `date_from`                                    |
| `created_before` | str       | —          | Deprecated alias of `date_to`                                      |
| `max_results`    | int       | 100        | At most this many results (cap 500)                                |

A period the user names ("invoices from 2025") is the document date:
`date_from`/`date_to`. `added_*` is for questions about when a document was
uploaded. Bounds are inclusive and may be given alone. An invalid day, a
reversed window or an alias that contradicts its new name is an error; the
search is not run. An empty string counts as not given. Needs Paperless-ngx
2.17.1 or newer: older servers drop an unknown filter without an error
(2.16.0 lacks `created__date__*`, 2.14 and older all four).

**Response:** a `summary` (total, top correspondents/types, the filters
applied; a window given through the deprecated aliases is echoed under
`date_from`/`date_to`) and `results`, each with `id`, `title`, `created`
(document date), `added` (upload time), `correspondent`, `document_type`,
`tags`, `page_count`, `snippet`. `storage_path` is in the result but always
null: the search does not request it.

## Tool: `modify_document_tags`

Adds and/or removes tags on one or many documents in one call (Paperless
`bulk_edit`, method `modify_tags`). Every other tag a document has stays.

| Parameter      | Type      | Default | Description                              |
|----------------|-----------|---------|------------------------------------------|
| `document_ids` | list[int] | —       | Documents to change (one or many)        |
| `add_tags`     | list[str] | `[]`    | Tag names to add (exact, must exist)     |
| `remove_tags`  | list[str] | `[]`    | Tag names to remove (exact, must exist)  |

Response: `{"modified": 15, "document_ids": [...], "added_tags": [...], "removed_tags": [...]}`.
Nothing changes when a tag is unknown, a document does not exist, or the token
may not edit it; the error carries the reason Paperless gave.

**Use this to tag documents, not `update_document`.** `update_document(tags=…)`
sets the COMPLETE tag list and removes every tag it does not name.

## Tool: `search_index_health`

Checks whether the Paperless full-text **search index** contains the documents in the
database, and optionally re-indexes the ones it lacks.

Paperless has no REST endpoint for a full reindex — that is the `document_index reindex`
management command on the Paperless host. `/api/status/` only reports whether the index
can be opened. A document `PATCH` re-indexes that one document, which is what healing
uses.

| Parameter         | Type | Default | Description |
|-------------------|------|---------|-------------|
| `sample_size`     | int  | 50      | Documents per page to probe (1–200) |
| `page`            | int  | 1       | Page of the id-descending document list; use `next_page` to walk the archive |
| `heal`            | bool | false   | Re-save (unchanged title) + re-probe missing documents |
| `max_touch`       | int  | 25      | Max documents re-saved per call (0–100) |
| `min_age_seconds` | int  | 900     | Skip documents added more recently (indexing may still run) |
| `probe_proven`    | bool | false   | The caller proved in an earlier call that the id probe works |
| `exclude_ids`     | list | —       | Documents that must never be re-saved (e.g. given up after repeated failures) |
| `allow_workflows` | bool | false   | Heal even while "Document Updated" workflows are active |

How it decides: the page of ids comes from the database (no `query`, index-independent);
each id is probed with `query=id:<n>`, or from Paperless 3.0 on with
`query=*&id__in=<n>`, because 3.x searches `id:<n>` as plain text. Misses only count once the probe is **proven** to
work on this Paperless: a document on the same page was found, a **positive control** (a
recent document from page 1) was found in this call, or the caller passed
`probe_proven`. The control is what catches an index that lost its *old* documents,
where every old page is entirely missing. The output `probe_proven` reports only this
call's evidence, so a caller's stored proof can expire.

| `verdict`      | Meaning |
|----------------|---------|
| `healthy`      | every sampled document is in the index |
| `degraded`     | documents are missing and the probe is proven |
| `inconclusive` | misses with an unproven probe, a rejected probe (HTTP 400), or a sample cut short. With `heal`, ONE canary is re-saved; if it then appears the verdict becomes `degraded` |
| `index_error`  | `/api/status/` reports the index cannot be opened — run `document_index reindex` |
| `empty`        | nothing old enough to judge on this page |

**Healing and its side effects.** A heal sends an **empty** partial update
(`PATCH {}`). paperless-ngx's `DocumentViewSet.update` re-indexes the document on every
update, so no field has to be sent; nothing is overwritten, nothing is deleted or
re-OCR'd. It is still **not side-effect free**: Paperless bumps `modified` and sends
`document_updated`, which runs **every enabled workflow with a "Document Updated"
trigger** once per healed document. Such workflows may assign tags, owner or
permissions, send e-mail or call webhooks. The tool therefore reads `/api/workflows/`
first and **refuses to heal** (`heal_blocked="workflows"`, or
`"workflows_unverifiable"` when the list cannot be read — fail closed) unless
`allow_workflows=true`.

Every request retries on HTTP 429. One call has a 120 s budget: documents the budget
leaves untouched stay in `missing_ids`, re-saved ones it leaves un-probed are reported in
`unverified_ids` with `complete=false` — never as a failed heal.

**Response** (abridged): `index_check` (contract marker), `verdict`, `db_total`, `page`,
`next_page`, `sampled`, `found`, `missing`, `found_ids`, `missing_ids`, `control_id`,
`control_found`, `probe_proven`, `index_status`, `index_error`, `heal_attempted`,
`heal_blocked`, `blocking_workflows`, `touched`, `healed`, `healed_ids`,
`still_missing_ids` (re-saved and still absent), `skipped_ids` (could not be re-saved,
e.g. deleted meanwhile), `excluded_ids`, `unverified_ids`, `complete`, `message`.

Requires renfield-mcp-paperless ≥ 1.13.0.

## License

MIT
