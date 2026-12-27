# Flame Search

A search engine for AI agents. It finds the right source, opens only the passage that answers the
question, and keeps replies short. Built by team CAPS_Lock for Hack the Flame 2.0 (Produck track,
"Search for Agents").

An agent that reads whole web pages fills its memory with menus, ads and old text, and still cites
the wrong table or version. Flame Search hands it the official page and the exact sentence or table
row instead.

## How it works

It implements the [`agent-search/1` contract](https://hack.produck.dev/flame/benchmark/#contract):

| Call | Gives back |
| --- | --- |
| `POST /find` | The best few sources, official ones first, each with a trust score and a reason |
| `POST /inspect` | The sections of a page that best match the question, with token counts |
| `POST /open` | One section: its heading, then the source's exact words. For a long table, the header and the matching rows |

1. **Find.** Free official registers come first (SEC filings, Supreme Court, Census House seats,
   Nobel prizes, IANA, RFCs, Python proposals), then Wikipedia and known addresses, then a web search.
2. **Read.** The best pages are opened and cleaned. Pages that need JavaScript run in a real browser.
3. **Rank.** Word match, source type, dates and a small local model decide the order.
4. **Show.** The first section holds the answer: a sentence, the asked table rows, or a release date.

## What it handles

| Problem | What we do | Practice tasks solved |
| --- | --- | --- |
| 1. Whole pages come back | Only the matching sentence or rows | 15 of 15 |
| 2. The link doesn't back the claim | The exact wording is shown; `/verify` checks a claim against a page | 9 of 9 |
| 3. Pages give orders to the agent | Planted instructions are removed, with a warning | 2 of 2 |
| 4. Locked pages look empty | JavaScript pages and form logins; a clear warning if a page stays locked | 1 of 1 |
| 5. Old pages win | Real release dates and "as of" dates decide which version is shown | 5 of 6 |
| 6. Spam and weak sources | Official pages first; paid lists and copies are marked down | 1 of 1 |
| 7. Charts and tables | Every value comes with its row and column name | 8 of 8 |
| 8. Every lookup takes the slow road | Registers, a cache and time limits before a paid search | not scored separately |
| 9. Same results for everyone | Finance, engineering and security get different pages | 2 of 4 |
| 10. Questions with several steps | The right source for each step, which the agent then combines | 8 of 9 |

## Results

Public benchmark, practice run 20 on 27 December 2026: **51 of 55 solved, 427 median tokens**.
Our first full run solved 12.

We don't trust that number alone, because we improved the engine with those tasks in view. So we
wrote new questions, checked each answer on the official page, and compared the engine with a plain
search (the search service's own top three results). The question sets are not in this repository.

| New questions | Flame Search | Plain search |
| --- | --- | --- |
| Our team's 90: answered | **86** | 81 |
| Our team's 90: answered from the official source | **66** | 37 |
| 40 kept hidden while we worked: answered | 28 to 30 | **33** |
| 40 kept hidden while we worked: from the official source | **14 to 15** | 10 |

We used many of the 90 to find mistakes, so the hidden 40 are the fairer test. There, a plain search
still answers a few more questions, while Flame Search finds the official source more often. Web
results change, so a difference of one or two is noise.

## Setup

Needs Python 3.12. The benchmark script also needs Bash and Node.js 22 or newer.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m playwright install --with-deps --only-shell chromium  # for JavaScript pages
.venv/bin/python -m engine.rerank   # optional: 23 MB local model (ms-marco-MiniLM-L6-v2, Apache 2.0)
cp .env.example .env                # then add TAVILY_API_KEY
```

`YOU_API_KEY` is an optional backup search, used only when Tavily fails. The Gemini keys are optional
too: only `/verify` uses them, and it works without them.

## Run

```bash
.venv/bin/python -m engine --port 8787     # listens on 127.0.0.1 only
```

```bash
curl -s 127.0.0.1:8787/find -H 'Content-Type: application/json' \
  -d '{"contract":"agent-search/1","query":"Golden Gate Bridge opening year","role":null,"freshness":null}'
```

Open http://127.0.0.1:8787/dashboard to try it in the browser. It also shows how many tokens were saved.

### Use it from Claude Code or Codex

Leave the engine running on port 8787, then run one of these from the repository root:

```bash
claude mcp add --transport stdio agent-search -- "$PWD/.venv/bin/python" -m engine.mcp_server
codex mcp add agent-search -- "$PWD/.venv/bin/python" -m engine.mcp_server
```

The agent gets `find`, `inspect`, `open` and `verify`.

## More tools

| Call | What it does |
| --- | --- |
| `POST /verify` | Checks a claim against the exact sentences of a page |
| `POST /timeline` | Finds which dated rule applied on a given day |
| `POST /watch` | Compares a page with a saved copy |
| `POST /copycat` | Groups pages that share the same wording |

## Test

```bash
.venv/bin/pytest            # local pages, no internet or key needed
.venv/bin/python -m arena   # our own trap pages for the first nine problems: 45 of 45
```

The arena also has a stricter set, where we pass 7 of 8. The official check needs the search key:

```bash
MODE=check ENGINE_CMD=".venv/bin/python -m engine --port 8787" \
  QUERY="python asyncio timeout context manager" bash run-benchmark.sh
```

## Safety

- Text on a page is data. Nothing in it is ever followed.
- Private and local network addresses are refused, also after a redirect.
- Login details go only to the site they belong to, never to a search service or a log.
- We don't work around sites that refuse automated visitors. If the web search already has a passage
  of such a page, we show that and say so.

## Known limits

- Product questions by job role and releases of less common software are our weakest areas.
- Full questions get longer replies than short searches: about 1,000 tokens against about 430.
- Scanned PDFs can't be read, and files over 10 MB are refused. A chart value that isn't written in the
  page is never guessed.
- Planted instructions and page notices are recognised in English only.
- Token counts are estimates.

## Team

| Who | Main part |
| --- | --- |
| [Ashlesh Shetty](https://github.com/A-shlesh) | Server, page reading, PDFs and charts |
| [Pavana A G](https://github.com/agpavan9-afk) | Fetching, browser, logins, dashboard |
| [Chaitanya G](https://github.com/Chaitanya-G41) | Search and ranking |
| [Saloni Singh](https://github.com/salonisingh-5) | Safety and claim checking |

[PRODUCK.md](PRODUCK.md) shows how we used Produck, and [TEAM_PLAN.md](TEAM_PLAN.md) how we split the work.
