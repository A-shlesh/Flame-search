# Flame Search

**The part an AI agent needs, not the whole page.**

Flame Search is a search engine for AI agents. It finds the original source, opens only the section
that answers the question, and shows where it came from. Built by team CAPS_Lock for Hack the Flame 2.0
(Produck track, "Search for Agents").

[Live website](https://hack-the-flame.onrender.com) · [Connect it to Claude Code or Codex](#connect-it-to-claude-code-or-codex) · [How it works](#how-it-works) · [Results](#results) · [Limits](#known-limits)

![The dashboard: the full page is about 18,137 tokens, Flame Search used 245](docs/dashboard.png)

## Why

An agent that reads whole web pages pays for menus, ads and old text. It fills its memory, and it can
still quote the wrong table or an old version. Flame Search splits the work into three small questions:

| Call | Question | Gives back |
| --- | --- | --- |
| `POST /find` | Which page has it? | The best few sources, official ones first, each with a trust score and a reason |
| `POST /inspect` | Which part of it? | The sections that fit the question, with the token cost of each |
| `POST /open` | What does it say? | One section in the source's exact words. For a long table, the header and the matching rows |

They follow the [`agent-search/1` contract](https://hack.produck.dev/flame/benchmark/#contract).

## See it work

With the engine running, `python examples/show.py` makes all three calls. This is its real output:

```text
Question: RFC 6265 cookie minimum bytes per cookie

 POST /find
  trust 0.95  https://www.rfc-editor.org/rfc/rfc6265.html
  The source itself, at its public address. No date found.

 POST /inspect
   170 tokens  6.1.  Limits  s-bd5f323510~2-17

 POST /open
  6.1.  Limits
     provide each of the following minimum capabilities:
     o  At least 4096 bytes per cookie (as measured by the sum of the
        length of the cookie's name, value, and attributes).
     ...
```

Try your own question: `python examples/show.py Walmart FY2023 10-K total revenues`

## How it works

```mermaid
flowchart LR
    Q[Question] --> F[1. Find]
    F --> O[2. Open]
    O --> C[3. Cut]
    C --> S[4. Clean]
    S --> R[5. Rank]
    R --> A[6. Reply]
    G[Official sources] --> F
    W[Tavily, then You.com] --> F
```

1. **Find.** Free official registers come first (SEC filings, Supreme Court, Census House seats, Nobel
   prizes, IANA, RFCs, Python proposals), then Wikipedia and known addresses, then a web search.
2. **Open.** Up to 8 of the best pages open at the same time, and a slow one is not waited for. Pages
   that need JavaScript run in a real browser.
3. **Cut.** Each page becomes small sections and tables. Every section has an ID that stays the same.
4. **Clean.** Orders aimed at an AI are removed sentence by sentence, with a warning.
5. **Rank.** BM25 matches the words. A small local model (MiniLM, 23 MB) then reads the best 30 sections
   for meaning. Source type, dates and table rows count too.
6. **Reply.** The agent gets a short list with token costs and opens only what it needs.

No large AI model is needed for searching. Nothing about the answers is stored: every reply is read from
the live page.

## Connect it to Claude Code or Codex

Flame Search has an [MCP](https://modelcontextprotocol.io) server, so an agent can use it as a tool.

**1. Start the engine** and leave it running (see [Setup](#setup)):

```bash
.venv/bin/python -m engine --port 8787
```

**2. Add it to your agent.** Run one of these from the repository root:

```bash
claude mcp add --transport stdio agent-search -- env PYTHONPATH="$PWD" "$PWD/.venv/bin/python" -m engine.mcp_server
codex mcp add agent-search -- env PYTHONPATH="$PWD" "$PWD/.venv/bin/python" -m engine.mcp_server
```

<details>
<summary>Claude Code on Windows, with the engine in WSL</summary>

Run this in PowerShell. Replace `YOU` and the folder with your own:

```powershell
claude mcp add --transport stdio agent-search -- wsl.exe --cd /home/YOU/hack-the-flame -d Ubuntu -u YOU -- /home/YOU/hack-the-flame/.venv/bin/python -m engine.mcp_server
```

</details>

**3. Check it.** `claude mcp list` should say `agent-search: ... Connected`.

**4. Ask your agent:**

```text
Use agent-search to find the minimum bytes per cookie in RFC 6265. Show the source.
```

| Tool | What the agent uses it for |
| --- | --- |
| `find` | Get ranked sources, optionally for a job role or a maximum age |
| `inspect` | List the sections of a page, best first |
| `open` | Read one section |
| `verify` | Check a claim against a page |

**If it doesn't work:**

| What you see | What to do |
| --- | --- |
| Connected, but a tool says `All connection attempts failed` | The engine isn't running. Do step 1 and leave it open |
| `Failed to connect` | Check that `.venv` exists in this folder and the packages are installed |
| Claude Code doesn't list `agent-search` | It is added for one folder. Open Claude Code in the folder where you ran the command |
| `No such slice` or a 404 from `open` | Use a `slice_id` from a new `inspect` of the same page |

The MCP server always talks to port 8787. Any other program can call the same HTTP endpoints directly.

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

## More tools

| Call | What it does |
| --- | --- |
| `POST /verify` | Checks a claim against the exact sentences of a page: supported, contradicted or not found |
| `POST /timeline` | Finds which dated rule applied on a given day |
| `POST /watch` | Saves a page, then shows what changed |
| `POST /copycat` | Groups pages that share the same wording, so copies count as one source |

```bash
curl -s 127.0.0.1:8787/verify -H 'Content-Type: application/json' \
  -d '{"url":"https://www.rfc-editor.org/rfc/rfc6265.html","claim":"At least 80 cookies per domain"}'
# "verdict": "contradicted", "quote": "o  At least 50 cookies per domain."
```

All of them are in the dashboard too, at http://127.0.0.1:8787/dashboard.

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

Needs Python 3.12 on Linux, macOS or WSL. The benchmark script also needs Bash and Node.js 22 or newer.

```bash
git clone https://github.com/A-shlesh/hack-the-flame.git && cd hack-the-flame
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m playwright install --with-deps --only-shell chromium  # for JavaScript pages
.venv/bin/python -m engine.rerank   # optional: 23 MB local model (ms-marco-MiniLM-L6-v2, Apache 2.0)
cp .env.example .env                # then add TAVILY_API_KEY
.venv/bin/python -m engine --port 8787     # listens on 127.0.0.1 only
```

| Key | Needed? | Used for |
| --- | --- | --- |
| `TAVILY_API_KEY` | Yes, for open web questions | Web search, only when free sources don't settle it |
| `YOU_API_KEY` | Optional | Backup web search if Tavily fails |
| `GEMINI_API_KEY_1` to `_4` | Optional | A second opinion in `/verify` only |

The `Dockerfile` and `render.yaml` run the public website, which limits searches and refuses logins. SEC
and Wikipedia refuse requests from that host, so those pages open only when the engine runs locally.

## Where things are

| Part | Files in `engine/` |
| --- | --- |
| The calls, time limits and reply sizes | `server.py`, `models.py`, `config.py` |
| Finding sources | `registers.py`, `sources.py`, `search.py`, `you_search.py` |
| Opening pages safely | `fetch.py`, `browser.py`, `login.py` |
| Reading pages, PDFs and charts | `extract.py`, `pdf.py`, `charts.py`, `sections.py` |
| Ranking | `rank.py` (BM25 and trust), `rerank.py` (MiniLM) |
| Safety | `injection.py`, `safety.py` |
| Extra tools | `proof.py`, `timeline.py`, `watch.py`, `copycat.py` |
| For people and agents | `dashboard/`, `mcp_server.py` |

## Test

```bash
.venv/bin/python -m pytest    # over 400 tests on local pages, no key needed
.venv/bin/python -m arena     # our own trap pages for the first nine problems: 45 of 45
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

## What's next

These are plans, not built yet:

- A small decision model that chooses to answer, search again, or say it isn't sure
- More official sources, from more countries
- A claim checker that understands the same fact in different words
- Scanned PDFs, and safety patterns beyond English

## Team

| Who | Main part |
| --- | --- |
| [Ashlesh Shetty](https://github.com/A-shlesh) | Server, page reading, PDFs and charts |
| [Pavana A G](https://github.com/agpavan9-afk) | Fetching, browser, logins, dashboard, website |
| [Chaitanya G](https://github.com/Chaitanya-G41) | Search and ranking |
| [Saloni Singh](https://github.com/salonisingh-5) | Safety and claim checking |

[PRODUCK.md](PRODUCK.md) shows how we used Produck, and [TEAM_PLAN.md](TEAM_PLAN.md) how we split the work.
