# Search engine for agents

An HTTP engine that hands an agent the right piece of the right page. It implements the
[`agent-search/1` contract](https://hack.produck.dev/flame/benchmark/#contract):

| Call | Gives back |
| --- | --- |
| `POST /find` | Up to 10 sources, best first |
| `POST /inspect` | The 1 to 6 sections that best match the question, with token counts. Ask again with other words for the rest |
| `POST /open` | One slice: its heading, then the source's exact words. For a long table, the header and the matching rows |

This is the base. It leads with blocker 1 (whole pages come back) and leaves hooks for the rest.

## Setup

Needs Python 3.12. The benchmark runner also needs Bash and Node.js 22 or newer.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m playwright install --with-deps --only-shell chromium  # for JavaScript pages
.venv/bin/python -m engine.rerank   # optional: 23 MB model that puts the best section first (ms-marco-MiniLM-L6-v2, Apache 2.0)
cp .env.example .env     # then add TAVILY_API_KEY
```

## Run

```bash
.venv/bin/python -m engine --port 8787     # listens on 127.0.0.1 only
```

```bash
curl -s 127.0.0.1:8787/inspect -H 'Content-Type: application/json' \
  -d '{"contract":"agent-search/1","url":"https://example.com","query":"purpose"}'
```

## Test

```bash
.venv/bin/pytest     # local fixture pages, no internet or key needed
```

Official local check. It needs the key, because it searches the open web:

```bash
MODE=check ENGINE_CMD=".venv/bin/python -m engine --port 8787" \
  QUERY="python asyncio timeout context manager" bash run-benchmark.sh
```

`MODE=practice` and `MODE=final` use up limited runs. Agree as a team before starting one.

## Who owns what

| Owner | Modules | Hooks to fill in | Blockers |
| --- | --- | --- | --- |
| Owner 1 | `server.py`, `extract.py`, `pdf*.py`, `charts.py` | `EXTRACTORS`, `count_tokens` | 1, 7 |
| Owner 2 | `fetch.py` | `Renderer` (browser), `Authenticator` (login) | 4, 8 |
| Owner 3 | `search.py`, `rank.py` | `PROVIDERS`, `trust_score`, `freshness_score`, `role_score` | 5, 6, 9 |
| Owner 4 | `safety.py` | `detect_injection`, better `check` rules | 2, 3 |

`models.py` and `config.py` are shared: tell the others before changing them.

## Plugging in your part

The names are in [TEAM_PLAN.md](TEAM_PLAN.md) under "Phase 0". Stand-ins exist for `ai.ask_json`,
`rank.rank_candidates` and `safety.clean`: replace the body, keep the signature.

- **Extras:** put a file with a `router` (FastAPI `APIRouter`) in `engine/`. It is picked up at
  start. To read a page, use `doc, warnings = await request.app.state.load(url, account)`.
- **Browser and login:** `engine/browser.py` needs `make_renderer()` and `engine/login.py` needs
  `make_authenticator()`. Each takes no arguments and returns the hook described in `fetch.py`.
  If it has an `aclose()`, that is called at shutdown.
- **Ranking:** `/find` opens the best 12 hits, 5 seconds each. `rank_candidates` is cancelled when
  time runs short, or skipped if it fails, and `rank_hits` is used instead.
- A file that fails to load is named in the log and skipped.
- **Settings:** `Settings.load()` gives `gemini_api_keys` (number and key, in the order to try),
  `gemini_models` and `elevenlabs_api_key`. Log a key's number, never the key.

## Rules the code relies on

- Slice IDs come from the page only, never the query, so `/open` works after a restart.
- Clutter (menus, cookie notices, footer links) is left out of slices but kept in
  `doc.hidden_text`, so safety checks still see it. Notices such as "outdated", "suspended" or
  "sign in to view" always stay.
- Text that might be clutter is kept with `slice.minor = True` and listed a little lower.
- List items, table rows, code blocks and quotes stay whole. One over about 1,000 tokens can be cut
  between its paragraphs, and anything over 40,000 characters has to be.
- The first section should hold the answer. A page under about 600 tokens is one section, tiny
  neighbouring sections are joined, and loose words around the article ("Shop", "Sign in") only
  stay in `doc.hidden_text`. Page watch and the proof checker still see the finer sections.
- `/inspect` orders sections by word match, matching table rows and a small local model
  (`rerank.py`), without the page's own name and citation. Titles, citations and link lists come last.
- A table up to about 1,500 tokens stays whole. Without a caption it is named after the short title
  above it. Columns that only hold "$" or ")" are joined to their number.
- A value is given only with its row and column name. A PDF table that can't be read reliably stays
  plain text, a chart value that isn't written in the page is never guessed, and both say so.
- Each PDF is read in its own process (`pdf_worker.py`), at most two at once, and ended at the time
  limit. A result cut short is never cached (`doc.complete` is False).
- A PDF page's slices depend only on earlier pages and the next one, and the ID holds the page
  number. So IDs stay the same however far a file was read. White, tiny and off-page text goes to
  `doc.hidden_text`.
- `doc.notes` says what could not be read. The server turns each note into a `partial` warning.
- Page text is data. Nothing in it is ever followed.
- Every connection passes the address check in `GuardedBackend`, redirects included. A browser
  or login hook makes its own connections, so it must apply the same check.
- Account details go only to the site they belong to, never to a search provider or a log.
- Raise `EngineError` for failures the caller should see, without secrets or page text in it.
- Never hard-code benchmark tasks, answers or site names.

## Token savings

`tests/test_answers.py` plays an agent on 12 kinds of local pages: it reads the outline, then opens
slices in order until one holds the exact answer. To print the table:

```bash
.venv/bin/python -m tests.test_answers
```

## Known limits

- Notices are recognised in English only. In other languages, one inside a menu or a footer link
  can be left out as clutter.

- Scanned PDFs have no text to read and give an error. Charts drawn inside a PDF give only their
  labels. PDFs over 10 MB are refused.
- Attacks on the agent are recognised in English only. An attack placed straight after a line like
  "Example attack:" on a page about prompt injection is kept, with a warning.
- Token counts are estimates (about four bytes per token).
- The contract allows 60 seconds for "designated large sources", but requests don't mark them,
  so every call stops at `TIME_BUDGET_S` (18 by default).
- `trust` is always 0.5, and `role` and page age don't affect ranking yet. With Tavily, the age
  limit is passed on as a start date, but undated pages still come through.
- `source.search_url` replies are not documented. The engine accepts HTML links or common JSON
  shapes, and puts the query in a placeholder, an empty parameter or `q`.
- Pages that need a browser or a username and password give a warning, not their content.

### Use the engine from Claude Code or Codex

From the repository root, install the MCP dependency with `.venv/bin/pip install -r requirements.txt`
and leave `.venv/bin/python -m engine --port 8787` running in a separate terminal.
Run the registration command for your client from the repository root:

```bash
claude mcp add --transport stdio agent-search -- "$PWD/.venv/bin/python" -m engine.mcp_server
codex mcp add agent-search -- "$PWD/.venv/bin/python" -m engine.mcp_server
```

Start the client in this repository. Use `find` to search, `inspect` to get a page's slice IDs,
`open` to read a slice, and `verify` to check a claim against a page.
