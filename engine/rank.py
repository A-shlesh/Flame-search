"""Order search hits and slices by relevance (BM25).

    results = rank_hits(hits, context)               # /find, before opening the pages
    results = await rank_candidates(found, context)  # /find, after opening them
    slices = rank_slices(doc.slices, query)          # /inspect

Hooks: trust_score, freshness_score and role_score are neutral until a teammate fills them in.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from urllib.parse import unquote, urlsplit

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


def freshness_score(hit: Hit, context: QueryContext) -> float:
    """Hook: added to the hit's score. Use context.max_age_days and hit.date."""
    return 0.0


def role_score(hit: Hit, context: QueryContext) -> float:
    """Hook: added to the hit's score. Use context.role."""
    topics = set(tokenize(" ".join(role_topics(context.role))))
    topics -= STOPWORDS
    title_terms = topics.intersection(tokenize(hit.title))
    snippet_terms = topics.intersection(tokenize(hit.snippet))
    return min(2, len(title_terms)) * 0.6 + min(3, len(snippet_terms)) * 0.12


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
        total = scores[i] + freshness_score(hit, context) + role_score(hit, context)
        trust = min(max(trust_score(hit, context), 0.0), 1.0)
        total += _priority(hit, context, trust)
        ranked.append((total, RankedHit(hit, trust, _why(hit, context.query))))
    ranked.sort(key=lambda pair: -pair[0])
    return [item for _, item in ranked]


async def rank_candidates(found: list[Candidate], context: QueryContext) -> list[RankedHit]:
    """Rank opened sources using availability, evidence, relevance and role."""
    bodies = [" ".join(s.text for s in c.doc.slices)[:32000] if c.doc else "" for c in found]
    texts = [f"{c.hit.title} {c.hit.snippet} {body}" for c, body in zip(found, bodies)]
    matches = bm25(context.query, texts)
    best = max(matches, default=0) or 1
    ranked = []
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
        trust, reason = _evidence(c.hit, body, context.query)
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
        ranked.append((score, RankedHit(c.hit, trust, why[:300])))
    return [item for _, item in sorted(ranked, key=lambda pair: -pair[0])]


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
