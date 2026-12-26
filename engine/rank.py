"""Order search hits and slices by relevance (BM25).

    results = rank_hits(hits, context)               # /find, before opening the pages
    results = await rank_candidates(found, context)  # /find, after opening them
    slices = rank_slices(doc.slices, query)          # /inspect
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date

from urllib.parse import unquote, urlsplit

from .extract import parse_date, visible_date
from .search import role_topics
from .models import Candidate, Hit, QueryContext, Slice

K1, B = 1.2, 0.75
STOPWORDS = frozenset(
    "a an and are as at be by do does for from has have how i in is it of on or that the this to "
    "was were what when where which who will with".split()
)


@dataclass(frozen=True)
class RankedHit:
    hit: Hit
    trust: float
    why: str


# --- hooks ----------------------------------------------------------------------------


def trust_score(hit: Hit, context: QueryContext) -> float:
    """Hook: 0 to 1, returned to the agent as `trust`. 0.5 means "not assessed"."""
    return _evidence(hit, "", context.query)[0]


def role_score(hit: Hit, context: QueryContext) -> float:
    """Hook: added to the hit's score. Use context.role."""
    topics = set(tokenize(" ".join(role_topics(context.role))))
    topics -= STOPWORDS
    title_terms = topics.intersection(tokenize(hit.title))
    snippet_terms = topics.intersection(tokenize(hit.snippet))
    return min(2, len(title_terms)) * 0.6 + min(3, len(snippet_terms)) * 0.12


# --- dates and editions ---


YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
LATEST = re.compile(r"\b(?:latest|newest|most recent|current)\b", re.I)
DOCS = re.compile(r"\b(?:docs?|documentation|manuals?|reference|guides?)\b", re.I)
OLD = re.compile(r"\b(?:archived?|superseded|obsolete|outdated|replaced|old version|unsupported version)\b", re.I)
PREVIEW = re.compile(r"\b(?:alpha|beta|rc|preview|release[ -]candidate)\d*\b", re.I)
ATTACHED_PREVIEW = re.compile(r"(?<=\d)(?:rc|a|b)\d+\b", re.I)


def _preview(hit: Hit, query: str) -> bool:
    if PREVIEW.search(query) or ATTACHED_PREVIEW.search(query):
        return False
    path = urlsplit(hit.url).path
    label = f"{hit.title} {path}"
    return bool(PREVIEW.search(label) or ATTACHED_PREVIEW.search(label))


def _dated(hit: Hit, page_date: str | None = None, body: str = "") -> Hit:
    today = date.today().isoformat()
    for stamp in (parse_date(hit.date), parse_date(page_date), visible_date(body), visible_date(hit.snippet)):
        if stamp and stamp <= today:
            break
    else:
        path = unquote(urlsplit(hit.url).path)
        match = re.search(r"(?<!\d)\d{4}([-/])\d{2}\1\d{2}(?!\d)", path)
        stamp = parse_date(match[0].replace("/", "-")) if match else None
        if stamp and stamp > today:
            stamp = None
    return replace(hit, date=stamp) if stamp != hit.date else hit


def _too_old(hit: Hit, context: QueryContext) -> bool:
    if not hit.date or not context.max_age_days:
        return False
    return (date.today() - date.fromisoformat(hit.date)).days > context.max_age_days


def _age_note(hit: Hit, context: QueryContext) -> str:
    if not hit.date:
        return " No date found." if not context.max_age_days else " No date found. Age limit unverified."
    if _too_old(hit, context):
        return " Older than the requested limit."
    return ""


def freshness_score(hit: Hit, context: QueryContext) -> float:
    if not context.max_age_days:
        return 0
    if not hit.date:
        return -8
    return -16 if _too_old(hit, context) else 0


def _version(text: str, docs: bool) -> tuple[int, ...]:
    text = ATTACHED_PREVIEW.sub("", text)
    number = r"(\d{1,4}(?:\.\d{1,5}){0,3})(?!\w|\.\d)"
    match = re.search(r"\b(?:v(?:ersion)?|release|edition)[ /:-]*" + number, text, re.I)
    if not match:
        match = re.search(r"\b(\d{1,3})(?:st|nd|rd|th) edition\b", text, re.I)
    if not match and docs:
        match = re.search(r"(?<![\w.])" + number, text)
    if not match:
        match = re.search(r"(?<![\w.])(\d{1,3}(?:\.\d{1,5}){1,3})(?![\w.])", text)
    if not match or YEAR.fullmatch(match[1]):
        return ()
    return tuple(map(int, match[1].split(".")))


def _subject_title(hit: Hit) -> str:
    # A trailing site label can name a different manual.
    return re.split(r"\s+[—|–]\s+", hit.title, maxsplit=1)[0]


def _title_version(hit: Hit, docs: bool) -> tuple[int, ...]:
    return _version(_subject_title(hit), docs)


def _edition(hit: Hit, docs: bool) -> tuple[int, ...]:
    path = unquote(urlsplit(hit.url).path)
    version = _title_version(hit, docs) or _version(path, docs)
    if version:
        return version
    year = YEAR.search(hit.title)
    if year:
        return (int(year[0]),)
    if hit.date:
        return tuple(map(int, hit.date.split("-")))
    year = YEAR.search(path)
    return (int(year[0]),) if year else ()


def _previous_index(ordered: list[RankedHit], context: QueryContext, docs: bool, terms: set[str]) -> int:
    top = ordered[0].hit
    first = _edition(top, docs)
    if not first:
        return 1
    named = _title_version(top, docs)
    age = freshness_score(top, context)
    best = ()
    index = 1
    for i, item in enumerate(ordered[1:], 1):
        if item.trust <= 0.2 or freshness_score(item.hit, context) < age:
            continue
        if len(terms.intersection(tokenize(item.hit.title))) < len(terms) / 2:
            continue
        if _preview(item.hit, context.query):
            continue
        if named and not _title_version(item.hit, docs):
            continue
        candidate = _edition(item.hit, docs)
        if candidate and (candidate[0] < 1900) == (first[0] < 1900) and best < candidate < first:
            best, index = candidate, i
    return index


def _order(ranked: list[tuple[float, RankedHit]], context: QueryContext,
           outdated: set[str]) -> list[RankedHit]:
    """Compare editions only after checking access, topic and publisher."""
    query = context.query
    docs = bool(DOCS.search(query))
    latest = bool(LATEST.search(query))
    subject = re.sub(r"\b(?:latest|newest|most recent)\s+2\b", "", query, flags=re.I)
    wanted = _version(subject, docs)
    year = YEAR.search(query)
    previous = latest and (subject != query or re.search(r"\b(previous|prior|before|preceding|two)\b", query, re.I))
    terms = set(tokenize(LATEST.sub("", query))) - STOPWORDS - {
        "previous", "prior", "before", "preceding", "edition", "version", "two", "one", "find",
        "doc", "documentation", "manual", "guide", "2",
    }

    terms = {t for t in terms if not re.fullmatch(r"v?\d+", t)}

    def key(pair):
        score, item = pair
        hit = item.hit
        if item.trust <= 0.2:
            return (0, score)
        path = unquote(urlsplit(hit.url).path)
        edition = _edition(hit, docs)
        title_terms = set(tokenize(hit.title))
        host_terms = set(tokenize(urlsplit(hit.url).hostname or ""))
        coverage = len(terms & (title_terms | host_terms))
        relevant = coverage >= len(terms) / 2
        topic = terms <= title_terms or (item.trust == 0.95 and relevant)
        exact = bool(topic and wanted and edition[:len(wanted)] == wanted)
        if year:
            named = YEAR.search(hit.title) or YEAR.search(path)
            exact = topic and (named[0] if named else (hit.date or "")[:4]) == year[0]
        stale = hit.url in outdated or bool(OLD.search(f"{hit.title} {urlsplit(hit.url).hostname} {path}"))
        if not (latest or docs or wanted) or year:
            if exact and not re.search(r"\b(?:v\.?|vs\.?|versus)\s", query, re.I):
                score += 10
            elif stale:
                score -= 6
            return (1, freshness_score(hit, context), score)
        current = bool(
            re.search(r"/(?:current|stable|latest)(?:/|$)", path, re.I)
            or re.search(r"\b(?:current|stable|latest) version\b", hit.title, re.I)
        )
        primary = item.trust == 0.95
        named = bool(_title_version(hit, docs) or YEAR.search(hit.title))
        versioned = bool(edition and edition[0] < 1900)
        stable = not versioned or not _preview(hit, query)
        manual = bool(exact and docs and terms <= host_terms and DOCS.search(_subject_title(hit)))
        return (1, exact, freshness_score(hit, context), relevant, not stale, stable, primary,
                manual, current, coverage, versioned if docs else named, edition, score)

    ordered = [item for _, item in sorted(ranked, key=key, reverse=True)]
    if previous and len(ordered) > 1:
        ordered.insert(1, ordered.pop(_previous_index(ordered, context, docs, terms)))
    return ordered


# --- BM25 -----------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") and w[-2] != "s" else w for w in words]


def bm25(query: str, texts: Sequence[str]) -> list[float]:
    words = set(tokenize(query))
    terms = {w for w in words if w not in STOPWORDS} or words
    counts = [Counter(tokenize(text)) for text in texts]
    lengths = [sum(c.values()) for c in counts]
    average = sum(lengths) / len(lengths) if lengths else 0
    scores = [0.0] * len(texts)
    for term in sorted(terms):
        containing = sum(1 for c in counts if term in c)
        if not containing:
            continue
        idf = math.log(1 + (len(texts) - containing + 0.5) / (containing + 0.5))
        for i, count in enumerate(counts):
            if tf := count[term]:
                norm = K1 * (1 - B + B * lengths[i] / average)
                scores[i] += idf * tf * (K1 + 1) / (tf + norm)
    return scores


DATE_WORDS = frozenset(
    "january february march april may june july august september october november december".split()
)


def _is_date_word(word: str) -> bool:
    return word in DATE_WORDS or bool(re.fullmatch(r"\d\d?|(?:19|20)\d\d", word))


def _name_words(text: str) -> set[str]:
    """Words to compare names by, with "inventories" and "inventory" as one."""
    words = set(tokenize(text)) - STOPWORDS
    return {word[:-2] + "y" if word.endswith("ie") else word for word in words}


def table_score(item: Slice, query: str) -> float:
    """0 to 2: how well a table's row names, title and dates match the question.

    Long tables lose out in BM25, though one row may be exactly what was asked for.
    """
    if item.kind != "table":
        return 0.0
    asked = _name_words(query)
    dates = {word for word in asked if _is_date_word(word)}
    words = asked - dates

    def match(name: str) -> float:
        named = _name_words(name)
        shared = len(named & words)
        return shared * shared / (len(named) * len(words)) if shared else 0.0

    lines = item.text.split("\n")
    score = max(match(line.split(" | ")[0]) for line in lines) + match(item.title) / 2
    if score and dates:
        top = _name_words("\n".join((item.title, *lines[:3])))
        score += len(dates & top) / len(dates) / 2
    return score


def slice_scores(slices: Sequence[Slice], query: str) -> list[float]:
    """Word match from 0 to 1, plus table_score.

    The top heading is left out: every slice shares it, so it would only favour short ones.
    """
    scores = bm25(query, ["\n".join((*s.path[1:], s.text)) for s in slices])
    best = max(scores, default=0)
    return [score / best + table_score(s, query) if best else 0.0 for score, s in zip(scores, slices)]


def rank_slices(slices: Sequence[Slice], query: str) -> list[Slice]:
    """Best match first. Ties keep page order."""
    scores = slice_scores(slices, query)
    order = sorted(range(len(slices)), key=lambda i: -scores[i])
    return [slices[i] for i in order]


def rank_hits(hits: Sequence[Hit], context: QueryContext) -> list[RankedHit]:
    """Text match (0 to 1), plus up to 0.5 for the source's own order, plus the hook scores."""
    relevance = bm25(context.query, [f"{h.title}\n{h.snippet}" for h in hits])
    best = max(relevance, default=0) or 1
    scores = [relevance[i] / best + 0.5 * (1 - i / len(hits)) for i in range(len(hits))]
    ranked = []
    for i, hit in enumerate(hits):
        hit = _dated(hit)
        total = scores[i] + role_score(hit, context)
        trust = min(max(trust_score(hit, context), 0.0), 1.0)
        total += _priority(hit, context, trust) + _fact_score(hit, context.query)
        why = _why(hit, context.query)
        if context.max_age_days or LATEST.search(context.query) or DOCS.search(context.query):
            why += _age_note(hit, context)
        ranked.append((total, RankedHit(hit, trust, why)))
    return _order(ranked, context, set())


async def rank_candidates(found: list[Candidate], context: QueryContext) -> list[RankedHit]:
    """Rank opened sources using availability, evidence, relevance and role."""
    bodies = [" ".join(s.text for s in c.doc.slices)[:32000] if c.doc else "" for c in found]
    texts = [f"{c.hit.title} {c.hit.snippet} {body}" for c, body in zip(found, bodies)]
    matches = bm25(context.query, texts)
    best = max(matches, default=0) or 1
    ranked = []
    outdated = set()
    for c, body, text, match in zip(found, bodies, texts, matches):
        warnings = {w.code for w in c.warnings}
        status = c.doc.status if c.doc else None
        fatal = {"blocked", "not_found", "login_required"} & (warnings | {c.problem})
        if fatal or status in (401, 403, 404, 410):
            reason = min(fatal) if fatal else f"HTTP {status}"
            ranked.append((-100 + match / best, RankedHit(c.hit, 0.1, f"Page unavailable ({reason}).")))
            continue
        if c.doc and not body.strip():
            why = "Opened, but no readable text was found."
            ranked.append((-50 + match / best, RankedHit(c.hit, 0.2, why)))
            continue
        hit = _dated(c.hit, c.doc.date if c.doc else None, body)
        trust, reason = _evidence(hit, body, context.query)
        topics = set(tokenize(" ".join(role_topics(context.role)))) - STOPWORDS
        terms = topics.intersection(tokenize(text))
        why = reason
        if c.problem == "timeout":
            why += " Slow to open. Ranked using the search result."
        if terms:
            if terms & {"pricing", "billing", "fee", "cost"}:
                why += " Helps compare prices and billing terms."
            elif terms & {"api", "limit", "implementation", "integration"}:
                why += " Provides implementation details or service limits."
            elif terms & {"security", "isolation", "permission", "patching", "vulnerability"}:
                why += " Describes security controls or access requirements."
            else:
                source = Hit(c.hit.url, c.hit.title, c.hit.snippet + "\n" + body)
                why += " " + _why(source, " ".join(sorted(terms)))
        elif context.role and c.hit.title:
            why += " " + c.hit.title
        score = match / best + trust + _priority(c.hit, context, trust)
        score += role_score(c.hit, context) + min(len(terms), 3) * 0.22
        if "outdated" in warnings or (c.doc and OLD.search(c.doc.title)):
            outdated.add(hit.url)
        score += _fact_score(hit, context.query, body)
        note = _age_note(hit, context)
        ranked.append((score, RankedHit(hit, trust, why[:300 - len(note)] + note)))
    return _order(ranked, context, outdated)


def _fact_score(hit: Hit, query: str, body: str = "") -> int:
    if len(query.split()) > 12 or not re.match(r"^(when|where|who|what)\b", query, re.I):
        return 0
    if re.search(r"/(?:posts?|status|reels?|shorts|tweets?)/|/@", urlsplit(hit.url).path, re.I):
        return -4
    return 2 if body.strip() else 0


def _evidence(hit: Hit, body: str, query: str) -> tuple[float, str]:
    host = (urlsplit(hit.url).hostname or "").lower()
    labels = host.split(".")
    brand = labels[-3] if len(labels) >= 3 and labels[-2] in {"co", "com", "org"} else labels[-2] if len(labels) >= 2 else ""
    if set(labels[:-2]) & {"community", "forum", "forums", "discuss"}:
        return 0.55, "Community discussion hosted on the publisher’s domain."
    if host.endswith((".gov", ".gov.uk")) or brand in (set(tokenize(query)) - STOPWORDS):
        return 0.95, "Published by a government or the organization named in the search."
    measured = re.search(r"\bwe (measured|tested|ran|observed)\b", body, re.I)
    if measured and re.search(r"\d+(?:\.\d+)?\s*(?:ms|seconds?|hours?|kg|mb\b|%)", body, re.I):
        return 0.9, "Reports first-hand measurements with units."
    if re.search(r"\btop\s+10\b|affiliate (?:link|commission)", hit.title, re.I):
        return 0.3, "Title identifies a ranked list or affiliate content."
    return 0.5, "Source authority is unconfirmed."


def _priority(hit: Hit, context: QueryContext, trust: float) -> float:
    """Prefer matching primary sources and distinguish similar filings and opinions."""
    query = context.query.lower()
    title = hit.title.lower()
    words = set(tokenize(query)) - STOPWORDS
    title_words = set(tokenize(title))
    score = 4.0 if trust == 0.95 and words.intersection(title_words | set(tokenize(hit.snippet))) else 0
    filing = re.search(r"annual report|form 10[- ]?k|10[- ]?k", query)
    case = re.search(r"\b(?:v\.?|vs\.?|versus)\s", query)
    if not (filing or case):
        return score

    # A date or document type alone cannot identify the requested issuer or parties.
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", query))
    labels = {"annual", "report", "form", "10", "k", "10k", "v", "vs", "versu",
              "case", "opinion", "decision", "filing", "fiscal", "year", "find"}
    names = words - labels - years
    metadata = unquote(" ".join((title, hit.snippet, hit.url))).lower()
    evidence = set(tokenize(metadata))
    if case and not _party_names(query) <= title_words:
        return 0  # an official page that only cites the case is not the opinion
    if names:
        score += 3 * len(names & title_words) / len(names)
    if not names or not names <= evidence:
        return score

    score += 5
    if years:
        dated = set(re.findall(r"(?<!\d)((?:19|20)\d{2})(?:[-/]?\d{2}[-/]?\d{2})?(?!\d)", metadata))
        score += 4 if years <= dated else -2
    if filing and re.search(r"10[- ]?k", query) and re.search(r"10[- ]?k", metadata):
        score += 1
    return score


def _party_names(query: str) -> set[str]:
    """The name on each side of "v." in a case name."""
    sides = re.search(r"([\w'’-]+)[.,]?\s+(?:v\.?|vs\.?|versus)\s+([\w'’-]+)", query)
    return set(tokenize(" ".join(sides.groups()))) - STOPWORDS if sides else set()


def _why(hit: Hit, query: str) -> str:
    """The snippet sentence closest to the query, quoted as found."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", hit.snippet) if s.strip()]
    if not sentences:
        return "Matched by title."
    scores = bm25(query, sentences)
    best = sentences[max(range(len(sentences)), key=lambda i: scores[i])]
    return " ".join(best.split())[:300]
