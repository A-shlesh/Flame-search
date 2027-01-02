"""Order search results: start from the search engine's order, and move a page only for a stated reason.

    results = rank_hits(hits, context)               # /find, before opening the pages
    results = await rank_candidates(found, context)  # /find, after opening them: a short list

The score of a page is its place in the search, plus the words it shares with the question, plus how well a
small model finds that it answers, plus the few REASONS below. Every reason works for any topic, country or language: none names a subject.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from urllib.parse import unquote, urlsplit

from .extract import parse_date, visible_date
from .match import STOPWORDS, bm25, lacks_kind, tokenize
from .models import Candidate, Document, Hit, QueryContext
from .owners import is_government
from .registers import FIGURE
from .search import role_topics
from .sources import LANGUAGES, certain_pages


@dataclass(frozen=True)
class RankedHit:
    hit: Hit
    trust: float
    why: str


PLACE = 0.5  # the first result of the search gets this much, the second half of it, the third a third
PLACE_PREVIEW = 1.0  # more when only the search's own passages are compared: the search has seen the whole pages
WORDS = 0.3  # for the page that shares most with the question; tells "Zone R-3" from "Zone R-1", which the model can't
REASONS = {  # the model's reading adds 0 to 1, so a reason of 0.3 can't make up for a page that doesn't answer
    "asked edition": 0.4,  # the version or the year in the question
    "other edition": -0.4,
    "old": -0.5,  # the page says it is out of date, or is an archived copy
    "foreign": -0.5,  # in another language than the question
    "social": -0.4,
    "paid list": -0.4,
    "unread": -0.1,  # opened too slowly, so only the search's passage is known
    "refused": -0.4,  # the site turns programs away, so that passage is all an agent will get
}
OFFICIAL = 0.4  # for a proven official page, times how well it answers: no help to one that doesn't
ROLE = 0.8  # for a page on what the asked job needs, such as prices for finance
MOST = 3  # results in a reply
PER_HOST = 5  # many requests at once make a site refuse us
READ_S = 1.5
PREVIEWS = 8  # results whose passage is read for a quick answer
SURE = 0.8  # the model's reading of a passage that answers
SHARED = 0.5  # or, in a language it can't read, the part of the question's words the passage has


# --- trust ---

ENCYCLOPEDIA = re.compile(r"(?:^|\.)(?:wikipedia\.org|britannica\.com)$")
SOCIAL = re.compile(
    r"(?:^|\.)(?:facebook|instagram|threads|tiktok|twitter|x|youtube|pinterest|reddit|linkedin|quora)\.(?:com|net)$")
LISTING = re.compile(r"\b(?:top\s+\d+|best|ranked|picks|compared|reviewed|roundup)\b", re.I)
COMMISSION = re.compile(
    r"\b(?:earns?|receives?|get) (?:an? )?(?:small |affiliate |referral )*commissions?\b"
    r"|\baffiliate (?:links?|commissions?|partners?)\b", re.I
)


def trust(hit: Hit, body: str, query: str) -> tuple[float, str]:
    """0 to 1 and the reason. Only what can be checked counts, not what a page says of itself."""
    parts = urlsplit(hit.url)
    host = (parts.hostname or "").lower()
    if hit.url in {known.url for known in certain_pages(query)}:
        return 0.95, "The source itself, at its public address."
    if set(host.split(".")[:-2]) & {"community", "forum", "forums", "discuss", "groups", "lists", "ml"} or re.search(
        r"/(?:answers|questions|discussions|forums?|community|qna)/", parts.path, re.I
    ):
        return 0.5, "Questions and answers by users."
    if is_government(host):
        return 0.95, "A government or treaty organisation's own site."
    if hit.official:
        return 0.9, f"Official website of {hit.official}, as listed in Wikidata."
    if ENCYCLOPEDIA.search(host):
        return 0.8, "Encyclopedia article."
    if COMMISSION.search(f"{hit.title} {hit.snippet} {body}") and LISTING.search(hit.title):
        return 0.3, "A list that earns a commission."
    if SOCIAL.search(host):
        return 0.3, "A post on social media."
    return 0.5, "Source not confirmed."


# --- dates ---


def _dated(hit: Hit, page_date: str | None = None, body: str = "") -> Hit:
    today = date.today().isoformat()
    for stamp in (parse_date(hit.date), parse_date(page_date), visible_date(body), visible_date(hit.snippet)):
        if stamp and stamp <= today:
            break
    else:
        match = re.search(r"(?<!\d)\d{4}([-/])\d{2}\1\d{2}(?!\d)", unquote(urlsplit(hit.url).path))
        stamp = parse_date(match[0].replace("/", "-")) if match else None
        if stamp and stamp > today:
            stamp = None
    return replace(hit, date=stamp) if stamp != hit.date else hit


def _age(hit: Hit, context: QueryContext) -> tuple[int, str]:
    """Without an age limit 0. With one: 0 if recent enough, -1 if undated, -2 if older; and a note."""
    if not context.max_age_days:
        return 0, ""
    if not hit.date:
        return -1, " No date found. Age limit unverified."
    if (date.today() - date.fromisoformat(hit.date)).days > context.max_age_days:
        return -2, " Older than the requested limit."
    return 0, ""


# --- versions and languages ---

OLD = re.compile(r"\b(?:archived?|superseded|obsolete|outdated|old version|unsupported version)\b", re.I)
PREVIEW = re.compile(r"\b(?:alpha|beta|rc|preview|nightly|devel|release[ -]candidate)\d*\b|(?<=\d)(?:rc|a|b)\d+\b", re.I)


NUMBER = r"(?<![\d.])\d{1,3}(?:\.\d{1,5}){1,3}(?![\d.]*\d)"  # 3.11
YEAR = r"(?<!\d)(?:19|20)\d{2}(?!\d)"
NUMBERED = re.compile(r"\b([^\W\d_]+)[ -]?(\d{1,3})\b(?![.,]\d)")  # "iPhone 15", "Zone R-3", "Voyager 1"


def _edition(hit: Hit, query: str) -> str:
    """For a question that names a version, a year or one of a series: whether the page is about that one."""
    title = re.split(r"\s+[—|–]\s+", hit.title, maxsplit=1)[0]  # a site's name can hold a number of its own
    label = f"{title} {unquote(urlsplit(hit.url).path)}"
    for kind in (NUMBER, YEAR):
        asked, named = set(re.findall(kind, query)), set(re.findall(kind, label))
        if asked and named:
            fits = any(f"{one}.".startswith(f"{want}.") for one in named for want in asked)
            return "asked edition" if fits else "other edition" if kind == NUMBER or re.search(kind, title) else ""
    asked, named = ([(name.lower(), number) for name, number in NUMBERED.findall(text)] for text in (query, title))
    for one in asked:
        if one not in named and one[0] in {name for name, _ in named}:
            return "other edition"
    return "other edition" if PREVIEW.search(label) and not PREVIEW.search(query) else ""


FOREIGN_WORDS = frozenset(
    "der die das und ist nicht le les des est une dans el los las del una por para il di che della "
    "het een van niet och att som det og ikke w na jest sie nie e o os uma nao ve bir ile dan yang".split()
)


def _is_foreign(text: str) -> bool:
    """True if the text is clearly not English: another alphabet, or another language's small words."""
    text = text[:6000]
    letters = [c for c in text if c.isalpha()]
    if sum(ord(c) > 0x24F for c in letters) > 0.4 * len(letters):
        return True
    words = re.findall(r"\w+", text.lower())
    other = sum(w in FOREIGN_WORDS for w in words)
    return other >= 2 and other > sum(w in STOPWORDS for w in words)


def _translated(hit: Hit, body: str, query: str) -> bool:
    """True if an English question got a page in another language. Other questions get any page."""
    if _is_foreign(query):
        return False
    if len(body) > 400:
        return _is_foreign(body[len(body) // 4 :])  # menus and language lists come first
    parts = urlsplit(hit.url)
    codes = [(parts.hostname or "").split(".")[0], *parts.path.lower().split("/")[1:4]]
    return any(re.split("[-_]", code)[0] in LANGUAGES and len(code) in (2, 5) for code in codes)


# --- the same page twice ---


def _edition_free(url: str) -> str:
    """The address without its host's "www", language and version folders, to spot the same page twice."""
    parts = urlsplit(url)
    *folders, name = [part for part in unquote(parts.path).lower().split("/") if part] or [""]
    kept = [
        part for part in folders
        if not re.fullmatch(r"v?\d+(?:\.\d+)*|current|devel|dev|latest|stable|[a-z]{2}(?:[-_][a-z]{2,4})?", part)
    ]
    name = re.sub(r"(?:index)?\.(?:html?|md|txt|php)$|^index\b.*", "", name)
    host = re.sub(r"^www\d*\.|(?:\.com?|\.org)?\.[a-z]+$", "", parts.hostname or "")
    return "/".join(filter(None, (host, *kept, name))) + (f"?{parts.query}" if parts.query else "")


def _shingles(text: str) -> set[tuple[str, ...]]:
    words = tokenize(text[:20000])
    return set(zip(words, words[1:], words[2:], words[3:]))


# --- before opening ---


def rank_hits(hits: Sequence[Hit], context: QueryContext) -> list[RankedHit]:
    """The search's order, with pages that suit the job or the version first and a page's other editions last."""
    known = {hit.url for hit in certain_pages(context.query)}
    shared = _shared(context.query, [f"{hit.title}\n{hit.snippet}" for hit in hits])
    ranked = []
    for place, hit in enumerate(hits):
        hit = _dated(hit)
        worth, why = trust(hit, "", context.query)
        found = _reasons(hit, hit.snippet, context, worth)
        role, covers = _role(hit, "", context)
        score = PLACE / (1 + place) + shared[place] + role + sum(map(REASONS.get, found)) + 9 * (hit.url in known)
        age, note = _age(hit, context)
        ranked.append(((age, score), RankedHit(hit, worth, _short(covers or why, WHY - len(note)) + note)))
    ordered = [item for _, item in sorted(ranked, key=lambda pair: pair[0], reverse=True)]
    hosts: Counter[str] = Counter()
    seen: set[str] = set()
    early, late = [], []
    for item in ordered:
        address, host = _edition_free(item.hit.url), urlsplit(item.hit.url).hostname or ""
        hosts[host] += 1
        (late if address in seen or hosts[host] > PER_HOST else early).append(item)
        seen.add(address)
    return early + late


def _shared(query: str, texts: Sequence[str]) -> list[float]:
    """0 to WORDS for each text, by BM25."""
    scores = bm25(query, texts)
    return [WORDS * score / (max(scores) or 1) for score in scores]


def _reasons(hit: Hit, body: str, context: QueryContext, worth: float) -> list[str]:
    found = []
    if SOCIAL.search(urlsplit(hit.url).hostname or ""):
        found.append("social")
    elif worth == 0.3:
        found.append("paid list")
    if edition := _edition(hit, context.query):
        found.append(edition)
    if OLD.search(f"{hit.title} {unquote(hit.url)}") and not OLD.search(context.query):
        found.append("old")
    if _translated(hit, body, context.query):
        found.append("foreign")
    return found


def _role(hit: Hit, body: str, context: QueryContext) -> tuple[float, str]:
    """0 to ROLE for the words the asked job looks for, most in the title, and which ones they are."""
    topics = set(tokenize(" ".join(role_topics(context.role)))) - STOPWORDS
    titled = topics & set(tokenize(hit.title))
    told = topics & set(tokenize(f"{hit.snippet} {body[:32000]}"))
    names = ", ".join(sorted(titled) + sorted(told - titled))
    return ROLE * min(1, len(titled) / 2 + len(told) / 8), f"Covers {names}." if names else ""


# --- after opening ---

SHARED_NAME = re.compile(r"\bmay (?:also )?refer to:?\s", re.I)  # a page that only tells names apart


async def rank_candidates(found: list[Candidate], context: QueryContext) -> list[RankedHit]:
    """The few pages worth reading, best first. `found` is in the search's order."""
    readings = await asyncio.to_thread(_readings, found, context)
    return _shortlist(order_candidates(found, context, readings), found)


async def rank_previews(hits: Sequence[Hit], context: QueryContext) -> tuple[list[RankedHit], bool]:
    """The best results by the search's own passages, without opening a page, and whether the first one answers."""
    found = [Candidate(hit, None, problem="preview") for hit in hits[:PREVIEWS] if len(hit.snippet) > 80]
    if not found or context.max_age_days or FIGURE.search(context.query) or certain_pages(context.query):
        return [], False  # nothing to go by, or the page itself matters: its date, its table, its exact words
    readings = await asyncio.to_thread(_readings, found, context)
    results = _shortlist(order_candidates(found, context, readings), found)
    if not results:
        return [], False
    first = results[0].hit
    place = next(i for i, c in enumerate(found) if c.hit.url == first.url)
    asked = set(tokenize(context.query)) - STOPWORDS
    told = asked & set(tokenize(f"{first.title} {first.snippet}"))
    answers = readings[place] >= SURE if readings else len(told) >= SHARED * len(asked)
    return results, answers and not lacks_kind(first.snippet, context.query)


def _readings(found: list[Candidate], context: QueryContext) -> list[float]:
    """0 to 1 for each page: how well the search's preview or its best passage answers, or [] without the model."""
    from . import rerank  # it is only needed here

    query = f"{context.query} for a {context.role}" if context.role else context.query
    texts, pages = [], []
    for i, c in enumerate(found):
        if c.hit.snippet:
            texts.append(f"{c.hit.title}\n{c.hit.snippet[:600]}")
            pages.append(i)
        slices = [s for s in c.doc.slices if s.text.strip()][:200] if c.doc else []
        if slices:
            scores = bm25(query, [f"{s.title}\n{s.text}" for s in slices])
            best = slices[max(range(len(slices)), key=lambda n: scores[n])]
            texts.append(f"{c.hit.title}\n{rerank.passages(best, query)[0]}")
            pages.append(i)
    scores = rerank.read_texts(query, texts, time.monotonic() + READ_S)
    if len(scores) < len(texts):
        return []
    return [max((s for s, page in zip(scores, pages) if page == i), default=0.0) for i in range(len(found))]


def order_candidates(
    found: list[Candidate], context: QueryContext, readings: Sequence[float] = ()
) -> list[RankedHit]:
    """All opened results: what can't be read comes last, then those past the age limit."""
    known = {hit.url for hit in certain_pages(context.query)}
    shared = _shared(context.query, [
        f"{c.hit.title}\n{c.hit.snippet}\n{' '.join(s.text for s in c.doc.slices)[:32000] if c.doc else ''}" for c in found])
    ranked = []
    for place, (c, reading) in enumerate(zip(found, readings or [0.0] * len(found))):
        body = " ".join(s.text for s in c.doc.slices) if c.doc else ""
        if problem := _problem(c, body):
            ranked.append(((-9, -place), RankedHit(c.hit, 0.1, problem)))
            continue
        hit = _dated(c.hit, c.doc.date if c.doc else None, body)
        worth, why = trust(hit, body, context.query)
        reasons = _reasons(hit, body, context, worth)
        if "old" not in reasons and any(w.code == "outdated" for w in c.warnings):
            reasons.append("old")
        if c.problem == "blocked":
            reasons.append("refused")
            why = "The site refused us. Only the web search's passage can be shown."
        elif not c.doc and c.problem != "preview":
            reasons.append("unread")
            why = "Slow to open: ranked by the search result only."
        role, covers = _role(hit, body, context)
        answers = reading if readings else shared[place] / WORDS
        first = PLACE_PREVIEW if c.problem == "preview" else PLACE
        score = first / (1 + place) + shared[place] + reading + OFFICIAL * answers * (worth >= 0.9) + role + sum(map(REASONS.get, reasons)) + 9 * (hit.url in known)
        age, note = _age(hit, context)
        ranked.append(((age, score), RankedHit(_titled(hit, c), worth, _short(why if not c.doc else covers or why, WHY - len(note)) + note)))
    return [item for _, item in sorted(ranked, key=lambda pair: pair[0], reverse=True)]


def _problem(c: Candidate, body: str) -> str:
    """Why a page is no use, or ""."""
    status = c.doc.status if c.doc else None
    fatal = {"blocked", "not_found", "login_required", "unsupported"} & {c.problem, *(w.code for w in c.warnings)}
    if fatal == {"blocked"} and not c.private and len(c.hit.snippet) > 100:
        return ""  # the search's passage can stand in, see "refused"
    if fatal or status in (401, 403, 404, 410):
        return f"Page unavailable ({min(fatal) if fatal else f'HTTP {status}'})."
    if c.doc and not body.strip():
        return "Opened, but no readable text was found."
    return "Only lists pages that share this name." if SHARED_NAME.search(body[:600]) else ""


def _shortlist(ordered: list[RankedHit], found: list[Candidate]) -> list[RankedHit]:
    """The best few, without those that can't be read and copies of a better one."""
    pages = {c.hit.url: c for c in found}
    if not any(item.trust > 0.1 for item in ordered):
        return ordered  # nothing could be checked, so leave the choice to the reader
    kept: list[RankedHit] = []
    seen: list[tuple[str, str, set]] = []
    for item in ordered:
        doc = pages[item.hit.url].doc
        if item.trust <= 0.1 or len(kept) == MOST:
            continue
        words = _shingles(" ".join(s.text for s in doc.slices)) if doc else set()
        address, final = _edition_free(item.hit.url), doc.url if doc else item.hit.url
        if not any(
            address == other or final == place
            or (len(words) > 15 and len(words & theirs) > 0.6 * min(len(words), len(theirs)))
            for other, place, theirs in seen
        ):
            kept.append(_at_home(item, doc))
        seen.append((address, final, words))
    return kept


def _at_home(item: RankedHit, doc: Document | None) -> RankedHit:
    """The address the page really has, if we were only sent on to another host."""
    if not doc or urlsplit(item.hit.url).path.rstrip("/") != urlsplit(doc.url).path.rstrip("/"):
        return item
    return replace(item, hit=replace(item.hit, url=doc.url))


def _titled(hit: Hit, candidate: Candidate) -> Hit:
    """A page we found by its address gets the title it has."""
    title = candidate.doc.title if candidate.doc else ""
    return replace(hit, title=title) if title.startswith(hit.title) else hit


WHY = 80  # letters of `why` in a reply


def _short(text: str, size: int) -> str:
    """The text itself, or its first whole words."""
    return text if len(text) <= size else text[: size - 1].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
