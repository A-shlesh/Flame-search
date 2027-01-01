# Flame Search

**A search engine for AI agents. It finds the original source and opens only the part that answers the question.**

🏆 **Finalist at Hack the Flame 2.0: one of the top 7 of 52 teams in the Produck "Search for Agents" track.**

Built in 24 hours by team **CAPS_Lock** at [Ignite Room's online hackathon](https://thenymble.com/events/hack-the-flame-2-0), 26 and 27 December 2026.

| 1,264 people | Top 100 teams | 52 teams | 7 finalists |
| :---: | :---: | :---: | :---: |
| registered for the hackathon | selected for the 24-hour build | built for our track | presented live to the judges, **including us** |

**[Try the live website](https://hack-the-flame.onrender.com)** · **[See the slides](docs/flame-search-slides.pdf)** · **[Connect it to Claude Code or Codex](#connect-it-to-claude-code-or-codex)**

| 245 tokens, not 18,137 | 4 tools for your agent | 1,203 tests |
| --- | --- | --- |
| to answer one question about a long web standard | find, inspect, open and verify, through MCP | that need no keys and no internet |

![The dashboard: the full page is about 18,137 tokens, Flame Search used 245](docs/images/answer.png)

**Contents:** [The problem](#the-problem) · [See it work](#see-it-work) · [Our approach](#our-approach) · [Architecture](#architecture) · [What it handles](#what-it-handles) · [Extra tools](#extra-tools) · [Connect it](#connect-it-to-claude-code-or-codex) · [API](#api) · [Run it](#run-it) · [Limits](#known-limits)

## The problem

When an AI agent needs one fact, it often reads the whole page: menus, ads, comments and old versions. That costs more and fills its memory. It can still quote a copied number, the wrong table, or obey an order hidden in the page.

Flame Search splits the job into three small questions, so the agent reads only what it needs:

| Call | Question |
| --- | --- |
| `/find` | Which page has it? |
| `/inspect` | Which part of the page? |
| `/open` | What does it say, word for word? |

## See it work

### The right part of a long page

**Question:** RFC 6265 cookie minimum bytes per cookie

| What the agent could read | Tokens |
| --- | ---: |
| The whole page | about 18,137 |
| **The section list and the one section that answers** | **about 245** |

The answer comes from the standard itself: *"At least 4096 bytes per cookie"*. Token counts are estimates.

### The same question, for two different jobs

**Question:** Cloudflare Workers launch review

| Finance gets the pricing page | Engineering gets the limits page |
| --- | --- |
| ![Finance: Cloudflare's pricing page comes first](docs/images/finance.png) | ![Engineering: Cloudflare's limits page comes first](docs/images/engineering.png) |

### Catching a false claim

The page says 50 cookies per domain. The claim says 80, so it is marked as contradicted, with the exact sentence.

![The claim checker says contradicted, because the page gives a different number](docs/images/verify.png)

## Our approach

| Decision | How it works | Why |
| --- | --- | --- |
| **Original sources first** | An RFC number, a company report or a court case leads straight to the official page. Everything else goes to web search. | A copy can get a number wrong. Official pages are also free to look up. |
| **Read the page, not the preview** | We open up to 8 of the best pages together, then rank them again on their full text. | A search preview can be old or miss the answer. |
| **Words first, then meaning** | BM25 scores every section by its words. MiniLM, a 23 MB model, then reads the best 30 with the question. | Word match is fast. The small model understands different wording, and runs on a normal laptop. |
| **Exact words only** | Replies are copied from the page. No AI model writes them. | The agent can quote them safely. |
| **Show the cost and the reason** | Every section has a token count, and every source has a trust score and a reason. | The agent can choose before it reads. |
| **Always a plan B** | Each step has its own time limit and something to fall back on. | One slow website can't stop the whole answer. |

## Architecture

![Agents, people and programs call the server. Every page goes through find, open, cut, clean and rank](docs/images/architecture.png)

1. **Find.** SEC filings, US court cases, RFCs, IANA, Nobel prizes, Census tables and Python proposals come first, then Wikipedia, then Tavily. You.com is the backup.
2. **Open.** Pages load together through a guard that refuses private network addresses. Pages that are empty without JavaScript run in a real browser.
3. **Cut.** Headings and tables become small sections. Their IDs stay the same, so an agent can come back later.
4. **Clean.** Orders aimed at an AI are removed sentence by sentence, with a warning.
5. **Rank.** BM25, MiniLM, source trust, dates and matching table rows decide the order.

| Part | Built with |
| --- | --- |
| Server | Python 3.12, FastAPI, uvicorn |
| Downloading and browsing | httpx, Playwright with Chromium |
| Reading | selectolax for HTML, pypdfium2 for PDFs |
| Ranking | our own BM25, ms-marco-MiniLM-L6-v2 on onnxruntime |
| Web search | Tavily, You.com as backup |
| Claim checks | our own rules, Gemini as an optional second opinion |
| Agents | MCP |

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

## What it handles

| Problem | What we do |
| --- | --- |
| The whole page comes back | Only the matching section, or the header and the matching rows of a table |
| The link doesn't back the claim | The source's exact wording, and a tool that checks a claim against a page |
| Pages give orders to the agent | Planted instructions are removed, with a warning |
| Locked pages look empty | JavaScript pages and form logins, or a clear warning if a page stays locked |
| Old pages win | Release dates and "as of" dates decide which version is shown |
| Spam and weak sources | Official pages first; paid lists and copies are marked down |
| Charts and tables get lost | Every value keeps its row and column name. Chart values are never guessed |
| Every lookup is slow | Official sources, a cache and time limits before a paid search |
| Everyone gets the same results | Finance, engineering and security get different pages |
| Questions with several steps | The right source for each step, which the agent then combines |

## Extra tools

| Tool | Call | What it does |
| --- | --- | --- |
| **Claim checker** | `POST /verify` | Says if a page supports or contradicts a claim, or if it can't be found there |
| **Time machine** | `POST /timeline` | Finds which dated rule applied on a chosen day |
| **Page watch** | `POST /watch` | Saves a page, then shows what was added, removed or changed |
| **Copycat check** | `POST /copycat` | Counts pages with the same wording as one source |
| **Dashboard** | `/dashboard` | All of this in the browser, with the tokens saved |

## Connect it to Claude Code or Codex

Flame Search has an [MCP](https://modelcontextprotocol.io) server, so an agent can use it as a tool.

**1. Start the engine** and leave it running (see [Run it](#run-it)):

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
claude mcp add --transport stdio agent-search -- wsl.exe --cd /home/YOU/Flame-search -d Ubuntu -u YOU -- /home/YOU/Flame-search/.venv/bin/python -m engine.mcp_server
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

## API

The three calls follow the [`agent-search/1` contract](https://hack.produck.dev/flame/benchmark/#contract). All are `POST` with JSON.

**1. Find the page**

```json
{"contract": "agent-search/1", "query": "Walmart FY2023 10-K total revenues", "role": null, "freshness": null}
```

```json
{"results": [{
  "url": "https://www.sec.gov/Archives/edgar/data/104169/000010416923000020/wmt-20230131.htm",
  "title": "Walmart Inc. (WMT) 10-K, period ended 2023-01-31",
  "date": "2023-03-17",
  "trust": 0.95,
  "why": "The source itself, at its public address."
}]}
```

**2. Inspect it.** Send `url` and `query`. The first section in the reply is `t-8cfef45295~0-1`, with 62 tokens.

**3. Open the section.** Send `url` and `slice_id`. The `content` has the header and only the row that was asked for:

```text
Consolidated Results of Operations

(Amounts in millions, except unit counts) | Fiscal Years Ended January 31, / 2023 | ... 2022 | ... 2021
Total revenues | $611,289 | $572,754 | $559,151
```

| Optional field | Used in | Meaning |
| --- | --- | --- |
| `role` | `/find` | A job, such as `"finance"` or `"security"` |
| `freshness` | `/find` | `{"max_age_days": 30}` prefers recent pages |
| `source` | `/find` | `{"search_url": "..."}` searches one website instead of the web |
| `account` | all three | A login for a site that needs one. It is sent only to that site |

`role` and `freshness` must always be sent to `/find`; use `null` if you don't need them. Warnings are `login_required`, `not_found`, `outdated`, `injection`, `partial` and `other`.

## Run it

Needs Python 3.12 on Linux, macOS or WSL.

```bash
git clone https://github.com/A-shlesh/Flame-search.git && cd Flame-search
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m playwright install --with-deps --only-shell chromium  # for JavaScript pages
.venv/bin/python -m engine.rerank   # optional: downloads the 23 MB ranking model
cp .env.example .env                # then add TAVILY_API_KEY
.venv/bin/python -m engine --port 8787     # listens on 127.0.0.1 only
```

Open http://127.0.0.1:8787/dashboard, or see all three calls in the terminal:

```bash
.venv/bin/python examples/show.py Walmart FY2023 10-K total revenues
```

| Key | Needed? | Used for |
| --- | --- | --- |
| `TAVILY_API_KEY` | Yes, for open web questions | Web search, when free sources don't settle it |
| `YOU_API_KEY` | Optional | Backup web search if Tavily fails |
| `GEMINI_API_KEY_1` to `_4` | Optional | A second opinion in `/verify` only |

Run the tests:

```bash
.venv/bin/python -m pytest    # 1,203 tests on local pages
.venv/bin/python -m arena     # our own trap pages: hidden orders, old pages, broken tables
```

The `Dockerfile` and `render.yaml` run the live website, which limits searches and refuses logins.

## Safety

- Text on a page is data. Nothing in it is ever followed.
- Private and local network addresses are refused, also after a redirect.
- Login details go only to the site they belong to, never to a search service or a log.
- We don't work around sites that refuse automated visitors. If the web search already has a passage
  of such a page, we show that and say so.

## Known limits

- **Everyday questions:** for simple general questions, a plain web search can be as good or better, and it is faster. Flame Search is strongest when the original source matters.
- **Job roles and less common software** are our weakest areas.
- **The claim checker is strict.** A true claim in different words can come back as "not found".
- **PDFs:** scanned ones can't be read, and files over 10 MB are refused.
- **Languages:** planted instructions and page notices are recognised in English only.
- **The live website** can't open SEC or Wikipedia pages, because they refuse its host. They work when you run it yourself. The first load can take up to a minute.

## What's next

These are plans, not built yet: a small decision model that chooses to answer, search again or say it isn't sure; more official sources from more countries; a claim checker that understands different wording; and scanned PDFs.

## How we used Produck

We picked the problem with `/draw-theme`, then saved our own quality check as a Produck workflow. It asks the running engine sample questions and reports what is missing. [PRODUCK.md](PRODUCK.md) shows each time we used it, what it found and what we changed.
