# Flame Search

**A search engine for AI agents. It finds a source and returns only the part that answers the question, word for word.**

Top 7 of 52 teams in the Produck "Search for Agents" track at [Hack the Flame 2.0](https://thenymble.com/events/hack-the-flame-2-0). Built in 24 hours by team **CAPS_Lock**, then tested and reworked afterwards.

**[Live website](https://hack-the-flame.onrender.com)** (the hackathon version) · **[Slides](docs/flame-search-slides.pdf)** · **[Use it in Claude Code or Codex](#use-it-in-claude-code-or-codex)**

![The dashboard: the full page is about 18,137 tokens, Flame Search used 245](docs/images/answer.png)

## The idea

An agent that needs one fact often reads a whole page. Flame Search splits that into three small calls:

| Call | Question |
| --- | --- |
| `/find` | Which page has it? |
| `/inspect` | Which part of the page? |
| `/open` | What does it say, word for word? |

## How good is it?

We wrote the questions and checked every answer **before** running anything on them. Half were locked away while the engine was changed and used once, at the end. These are the results on that locked half: 46 questions in 9 languages, on science, law, code, cricket, films, food and more.

| Locked questions | Answer in the 1st result | In the first 3 | Typical time |
| --- | ---: | ---: | ---: |
| Plain web search (Tavily) | **42 of 46** | 45 | **1.1 s** |
| **Flame Search now** | 40 of 46 | 44 | 5.4 s |
| BM25 alone | 38 of 46 | 44 | 1.1 s |
| Flame Search at the hackathon | 38 of 46 | 43 | 8.8 s |

**For everyday questions, plain web search is as good and faster.** Flame Search is better when the original document matters:

| 10 company results, such as "Tesla total revenue fiscal year 2023" | Right number in the 1st result | Source |
| --- | ---: | --- |
| Plain web search | 6 of 10 | the SEC filing in the first 3 results for 7 |
| **Flame Search** | **9 of 10** | always the SEC filing, and no paid search |

Run it yourself: `python -m quality.run engine` (see [quality/run.py](quality/run.py)). With this few questions, a gap of two or three can be luck.

## What we learned

At the hackathon we scored 51 of 55 on the public practice questions and **14 of 51 on the private final**. We had tuned the ranking to the practice questions.

Afterwards we switched groups of rules off and measured on new questions. Most of them didn't help, so we deleted them: the engine is about 2,400 lines shorter. The ranking now starts from the search engine's own order, and a page moves only for one of a few [stated reasons](engine/rank.py).

The same lesson came back: on the 46 open questions we worked with, the new engine went from 36 to 43 right. On the 46 locked ones it went from 38 to 40. The code is simpler and faster, but the gain in quality is small, and only the locked half shows that.

## How it works

```mermaid
flowchart LR
    A[Agent, person or program] --> F
    F["1 Find<br>official registers,<br>then web search"] --> O["2 Open<br>6 pages at once,<br>a browser if needed"]
    O --> C["3 Cut<br>sections, tables,<br>PDFs, charts"]
    C --> S["4 Clean<br>orders aimed<br>at an AI"]
    S --> R["5 Rank<br>search order, words,<br>then meaning"]
    R --> A
```

| Decision | Why |
| --- | --- |
| An RFC, a US company report or a US Supreme Court case leads straight to the original | A copy can get a number wrong, and the original is free to look up |
| BM25 first, then MiniLM, a 23 MB model on your own computer | Word match is fast; the model understands other wording. It reads English only, so other languages rely on words and the search's order |
| "Official" needs proof: a government address, or the website listed in Wikidata for that exact name | Anyone can register `isro.evil.com` |
| Text is copied from the page, never written by a model | It can be quoted |
| Every step has a time limit and a fallback | One slow site can't stop the answer |

Built with Python 3.12, FastAPI, httpx, Playwright, selectolax, pypdfium2 and onnxruntime.

## Use it in Claude Code or Codex

Needs Python 3.12 on Windows, macOS or Linux, and a free [Tavily](https://tavily.com) key for web questions.

```bash
git clone https://github.com/A-shlesh/Flame-search.git && cd Flame-search
python3.12 -m venv .venv                     # on Windows: py -3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt    # on Windows: .venv\Scripts\pip
.venv/bin/python -m engine.rerank            # downloads the 23 MB ranking model
.venv/bin/python -m playwright install --only-shell chromium   # optional, for pages that need JavaScript
cp .env.example .env                         # then add TAVILY_API_KEY
```

Add it from this folder. Nothing else has to run: the agent starts the engine itself.

```bash
claude mcp add --scope user agent-search -e PYTHONPATH="$PWD" -- "$PWD/.venv/bin/python" -m engine.mcp_server
codex mcp add agent-search --env PYTHONPATH="$PWD" -- "$PWD/.venv/bin/python" -m engine.mcp_server
```

On Windows, in PowerShell:

```powershell
claude mcp add --scope user agent-search -e PYTHONPATH="$PWD" -- "$PWD\.venv\Scripts\python.exe" -m engine.mcp_server
```

Then ask: *"Use agent-search: how tall is Mount Fuji?"*

| Tool | What it does |
| --- | --- |
| `search` | The three best pages, each with the passage that answers |
| `find`, `inspect`, `open` | The same in single steps, to look further |
| `verify` | Checks a claim against a page and shows the exact sentence |

## Run the website and the API

```bash
.venv/bin/python -m engine --port 8787       # only on this computer
```

Open http://127.0.0.1:8787/dashboard, or try `python examples/show.py Walmart FY2023 10-K total revenues`. `/find`, `/inspect` and `/open` follow the [`agent-search/1` contract](https://hack.produck.dev/flame/benchmark/#contract):

```json
{"contract": "agent-search/1", "query": "Walmart FY2023 10-K total revenues", "role": null, "freshness": null}
```

More calls: `/verify`, `/timeline` (which dated rule applied on a day), `/watch` (what changed on a page) and `/copycat` (pages with the same wording).

## Safety

- Private and local addresses are refused, also after a redirect. The address is checked and connected to in one step.
- Orders to an AI hidden in a page are removed. On 20 locked attacks in 8 languages it caught 19; the hackathon version caught 2. It left all 20 normal sentences alone. We wrote these tests ourselves, so a real attacker will find more: **treat it as a filter, not a guarantee**.
- Logins go only to the site they belong to. Sites that refuse automated visitors are not worked around.

## Tests

```bash
.venv/bin/python -m pytest     # local pages only: no keys, no internet
.venv/bin/python -m arena      # trap pages: hidden orders, old pages, broken tables
```

Both run on GitHub for every push.

## Known limits

- **Speed:** about 5 seconds for a question, against 1 for a plain search. One server handles about 10 page requests a second.
- **Official sources are only found if the web search finds them,** except for the registers above, which are mostly American.
- **The claim checker is strict.** On our locked test it confirmed only 3 of 8 true claims, but never called a false one true. When unsure it gives the closest sentences.
- **Job roles** (`role` in `/find`) are a simple keyword boost.
- **PDFs:** scanned ones can't be read, and files over 10 MB are refused.

## Code map

| Part | Files in `engine/` |
| --- | --- |
| Calls and time limits | `server.py`, `mcp_server.py`, `config.py`, `models.py` |
| Finding sources | `sources.py`, `registers.py`, `search.py`, `owners.py` |
| Opening pages safely | `fetch.py`, `browser.py`, `login.py` |
| Reading pages, PDFs and charts | `extract.py`, `sections.py`, `pdf*.py`, `charts.py` |
| Ranking | `rank.py` (pages), `match.py` (words), `rerank.py` (the model) |
| Safety | `injection.py`, `safety.py` |
| Extra tools | `proof.py`, `timeline.py`, `watch.py`, `copycat.py`, `dashboard/` |

[PRODUCK.md](PRODUCK.md) shows how we used Produck during the hackathon.
