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
from functools import lru_cache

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
LATEST = re.compile(r"\b(?:latest|newest|most recent|current(?! (?:assets|liabilities|ratio)))\b", re.I)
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
           outdated: set[str], foreign: set[str] = frozenset(),
           unread: set[str] = frozenset()) -> list[RankedHit]:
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
            if _as_of(query):
                return (1, freshness_score(hit, context), score)  # that year is a limit, not a topic
            if exact and not re.search(r"\b(?:v\.?|vs\.?|versus)\s", query, re.I):
                score += 3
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
        read = primary or hit.url not in unread
        return (1, exact, freshness_score(hit, context), relevant, read, not stale, stable, primary,
                manual, current, coverage, versioned if docs else named, edition, hit.url not in foreign, score)

    ordered = [item for _, item in sorted(ranked, key=key, reverse=True)]
    if previous and len(ordered) > 1:
        ordered.insert(1, ordered.pop(_previous_index(ordered, context, docs, terms)))
    return ordered


# --- language ---

LANGUAGES = frozenset(
    "ar bg bn ca cs da de el es et fa fi fr he hi hr hu id it ja ko lt lv ms nb nl no pl pt ro ru "
    "sk sl sr sv th tr uk vi zh".split()
)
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
    """True if an English query got a page in another language."""
    if _is_foreign(query):
        return False
    if len(body) > 400:
        return _is_foreign(body[len(body) // 4 :])  # menus and language lists come first
    parts = urlsplit(hit.url)
    codes = [(parts.hostname or "").split(".")[0], *parts.path.lower().split("/")[1:4]]
    return any(re.split("[-_]", code)[0] in LANGUAGES and len(code) in (2, 5) for code in codes)


# --- what kind of answer is asked for ---

AS_OF = re.compile(r"\bas of ([A-Z][a-z]+ \d{1,2},? \d{4}|\d{4}-\d{2}-\d{2})")
CASE = re.compile(r"\b(?:v\.?|vs\.?|versus)\s", re.I)
FILING = re.compile(r"\bannual report|\b10[- ]?k\b", re.I)
TABLE = re.compile(
    r"\btable|\bstandings|\brankings?\b|\bcensus\b|\bmedals?\b|\bbalance sheets?|\bstatements? of\b"
    r"|\bby (?:state|province|country)\b", re.I
)
QUANTITY = re.compile(
    r"\bhow (?:tall|high|long|deep|wide|far|fast|heavy|big|large|old|hot|cold|many|much)\b"
    r"|\b(?:height|length|depth|speed|weight|mass|distance|population|temperature|area) of\b", re.I
)
FACT = re.compile(
    QUANTITY.pattern + r"|^(?:who|when|which|where|in what year)\b|\bbirth|\bborn\b|\bbiography\b|\bnamed? (?:for|after)\b"
    r"|\bnamesake\b|\bdesigne[rd]\b|\bopen(?:ed|ing)\b|\bfounded\b|\byear\b", re.I
)
FULL_DATE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|[A-Z][a-z]{2,8}\.? \d{1,2},? \d{4}|\d{1,2} [A-Z][a-z]{2,8} \d{4})\b")


def _as_of(query: str) -> str:
    """The day a "newest as of" question is about, as YYYY-MM-DD, or ""."""
    found = AS_OF.search(query) if LATEST.search(query) else None
    return (_stamp(found[1]) or "") if found else ""


def _stamp(text: str) -> str | None:
    return parse_date(re.sub(r"(\w+) (\d{1,2}),? (\d{4})", r"\1 \2, \3", text))


# --- answers in the page text ---

INSTRUCTIONS = frozenset(
    "answer give use cite quote report million dollar supported contradicted exact sentence claim both "
    "number brief filing per not than rather only full its official".split()
)
MAX_READ = 300_000  # letters of one page to look through


def _specific(query: str) -> set[str]:
    words = _name_words(query) - INSTRUCTIONS
    return {w for w in words if len(w) > 1 and not re.fullmatch(r"\d\d?", w)} or words


def _holds(text: str, word: str) -> bool:
    """`text` is lower case. A word ending in "y" also finds its plural."""
    stem = word[:-1] if len(word) > 4 and word.endswith("y") else word
    return bool(re.search(rf"\b{re.escape(word)}\b", text)) if len(stem) < 5 else stem in text


def _weights(query: str, texts: list[str]) -> dict[str, float]:
    """How telling each word of the query is: rare ones among these pages count most."""
    weights = {}
    for word in _specific(query):
        count = sum(_holds(text, word) for text in texts)
        weights[word] = math.log(1 + (len(texts) - count + 0.5) / (count + 0.5)) + 0.2
    return weights


def _passage_score(slices: Sequence[Slice], weights: dict[str, float]) -> float:
    """0 to 1: the largest share of the query's telling words found together in one slice."""
    best, read = 0.0, 0
    for item in slices:
        text = f"{item.title}\n{item.text}".lower()
        best = max(best, sum(w for word, w in weights.items() if _holds(text, word)))
        read += len(text)
        if read > MAX_READ:
            break
    return best / (sum(weights.values()) or 1)


AMOUNT = re.compile(
    r"\d[\d,. ]*(?:%|°|[a-zµ]{1,3}/[a-z]|(?:met(?:er|re)|kilomet(?:er|re)|mile|feet|foot|ft|inch|km|cm|mm|m|kg|ton|tonne"
    r"|pound|gram|year|day|hour|minute|second|people|million|billion)s?\b)|\d{1,3}(?:,\d{3})+", re.I
)
MEASURE_WORDS = frozenset(
    "tall high long deep wide far fast heavy big large old hot cold many much year date day when birth "
    "metre meter second kilometre kilometer mile feet foot hour name history biography".split()
)


def _value_score(body: str, query: str) -> float:
    """0 to 1: how many of the question's subject words stand in one sentence with a value.

    The value is an amount for "how tall", and a year for "when" or "birth year".
    """
    if QUANTITY.search(query):
        value = AMOUNT
    elif re.search(r"^when\b|\byear\b|\bbirth|\bborn\b|\bopen(?:ed|ing)\b|\bfounded\b", query, re.I):
        value = YEAR
    else:
        return 0
    subject = _specific(query) - MEASURE_WORDS
    if not subject:
        return 0
    best = 0
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", body):
        if len(sentence) < 600 and value.search(sentence):
            text = sentence.lower()
            best = max(best, sum(_holds(text, word) for word in subject))
    return best / len(subject)


def _row_score(slices: Sequence[Slice], title: str, query: str) -> float:
    """0 to 1: a table row named in the query, with numbers, in a table about the query's topic."""
    asked = _specific(query)
    named_page = _name_words(title)
    best, read = 0.0, 0
    for item in slices:
        read += len(item.text)
        if read > MAX_READ:
            break
        if item.kind != "table":
            continue
        lines = item.text.split("\n")
        about = named_page | _name_words("\n".join((*item.path, item.title, *lines[:2])))
        for line in lines:
            cells = line.split(" | ")
            if sum(bool(re.search(r"\d", cell)) for cell in cells[1:]) < 2:
                continue
            name = next((c for c in cells[:2] if re.search(r"[A-Za-z]{2}", c)), "")
            row = _name_words(re.sub(r"\([^)]*\)|\[[^]]*\]", "", name))
            if row and row <= asked:
                rest = asked - row
                topic = len(rest & about) / len(rest) if rest else 1
                best = max(best, 0.4 * min(len(lines) / 20, 1) + 0.6 * min(2 * topic, 1))
    return best


# --- signals for each kind of question ---

OPINION = re.compile(
    r"delivered the opinion|opinion of the court|\baffirmed\b|\breversed\b|\bremanded\b|\bcertiorari\b"
    r"|\bdissent|\bconcurring\b|\bcircuit judges?\b|\bper curiam\b|\bwe (?:hold|conclude|affirm|reverse)\b", re.I
)
STUDY = re.compile(r"\b(?:briefs?|summary|quiz|flashcards?|study|essays?|explained|encyclopedia)\b", re.I)
SHOP = re.compile(r"\b(?:tickets?|tours?|shop|buy|book now|things|facts|top \d+|deals?)\b", re.I)
SOCIAL = re.compile(
    r"(?:^|\.)(?:facebook|instagram|threads|tiktok|twitter|x|youtube|pinterest|reddit|linkedin|quora)\.(?:com|net)$"
)
QUARTER = re.compile(r"10-?q(?![a-z])|\bquarter|(?<![a-z])[1-4]q|q[1-4](?:\d\d)?(?!\d)", re.I)


def _opinion_score(hit: Hit, body: str, query: str) -> float:
    """The full text of the opinion comes before pages about it."""
    start = f"{hit.title} {body[:3000]}".lower()
    if not all(_holds(start, name) for name in _party_names(query.lower())):
        return -2
    marks = len({m.group().lower() for m in OPINION.finditer(body)})
    score = min(marks, 5) * 0.5 + 2.5 * min(len(body) / 20000, 1) if marks > 2 else 0
    return score - 3 * bool(STUDY.search(f"{hit.title} {urlsplit(hit.url).path}"))


def _filing_score(hit: Hit, query: str) -> float:
    """The annual report for the asked year, not a quarter or another year."""
    label = f"{hit.title} {unquote(hit.url)}"
    if QUARTER.search(label) and not QUARTER.search(query):
        return -4
    years = set(YEAR.findall(query))
    # A fiscal year can end in the next calendar year, so any year of the question will do.
    found = set(re.findall(r"(?<!\d)((?:19|20)\d{2})(?=\d{4}(?!\d)|(?!\d))", label))
    score = 2.0 if FILING.search(label) else 0.0
    # Filings are often named by the last day of their period, such as x-20240630.htm.
    asked = {_stamp(day) for day in FULL_DATE.findall(query)} - {None}
    periods = {"-".join(day) for day in re.findall(r"(?<!\d)((?:19|20)\d{2})(\d{2})(\d{2})(?!\d)", label)}
    if asked and periods:
        return score + (4 if asked & periods else -4)
    if years and found:
        score += 3 if years & found else -4
    return score


def _topic_score(hit: Hit, query: str) -> float:
    """A page whose whole title is in the question is about that very topic."""
    title = _name_words(re.split(r"\s+[-—|–]\s+", hit.title)[0])
    return 2 if len(title) > 1 and title <= _name_words(query) else 0


def _table_year_score(hit: Hit, query: str) -> float:
    """A page titled with another year holds another table."""
    years, named = set(YEAR.findall(query)), set(YEAR.findall(hit.title))
    return (1.5 if years & named else -4) if years and named else 0


def _release_score(hit: Hit, body: str, query: str, limit: str) -> float:
    """The release that was newest on that day, or a list of releases that reaches it."""
    if _preview(hit, query) or re.search(r"\bdraft\b", f"{hit.title} {hit.url}", re.I):
        return -6
    year_before = f"{int(limit[:4]) - 1}{limit[4:]}"
    in_path = re.search(r"/releases?/v?(\d+(?:[._]\d+)*)", urlsplit(hit.url).path, re.I)
    version = _title_version(hit, False) or (_version(f"v{in_path[1]}", False) if in_path else ())
    if version:
        dated = FULL_DATE.search(hit.title) or FULL_DATE.search(body[:1500])
        stamp = (_stamp(dated[0]) if dated else None) or hit.date
        if stamp and stamp > limit:
            return -8
        patch = len(version) > 2 and version[2] > 0
        return (-2 if patch else 3) + (3 if stamp and stamp > year_before else 0)
    stamps = {_stamp(text) for text in FULL_DATE.findall(body)} - {None}
    listed = len(set(re.findall(r"\b\d+\.\d+(?:\.\d+)?\b", body))) >= 4
    if listed and any(year_before < stamp <= limit for stamp in stamps):
        return 5
    return 1.5 * bool(re.search(r"\breleases?\b", hit.title, re.I))


def _answer_score(hit: Hit, slices: Sequence[Slice], query: str, weights: dict[str, float]) -> float:
    """How likely this page is to hold the answer itself."""
    body = " ".join(s.text for s in slices)[:MAX_READ]
    score = 3 * _passage_score(slices, weights)
    if SOCIAL.search(urlsplit(hit.url).hostname or ""):
        score -= 8
    if re.search(r"[?&](?:q|query|search)=", hit.url):
        score -= 3  # a page of search results, not a source
    if CASE.search(query):
        return score + _opinion_score(hit, body, query)
    if limit := _as_of(query):
        return score + _release_score(hit, body, query, limit)
    if FILING.search(query):
        score += _filing_score(hit, query)
    if TABLE.search(query):
        score += 4 * _row_score(slices, hit.title, query)
        if not FILING.search(query):
            score += _table_year_score(hit, query) + _topic_score(hit, query)
        score -= 3 * bool(re.search(r"/talk:", hit.url, re.I))
    elif FACT.search(query):
        birth = re.search(r"\bbirth|\bborn\b", query, re.I)  # about a person, not the named thing
        score += (1.5 + (0 if birth else _topic_score(hit, query))) * min(len(body) / 8000, 1)
        score -= 2 * bool(SHOP.search(hit.title) and not SHOP.search(query))
        score += 3 * _value_score(body, query)
        if birth:
            score += bool(re.search(r"\bborn\b[^.]{0,60}\d{4}|\(\d{4}\s?[–-]\s?\d{4}\)", body))
    return score


def _is_named_source(hit: Hit, trust: float, query: str) -> bool:
    """True for the exact filing, opinion or official document a question names."""
    if trust < 0.95 and not CASE.search(query):
        return False
    if CASE.search(query):
        return _party_names(query.lower()) <= set(tokenize(hit.title))
    if FILING.search(query):
        return _filing_score(hit, query) >= 4
    return not (FACT.search(query) or TABLE.search(query))


def _copies(found: Sequence[tuple[Hit, str]]) -> set[str]:
    """URLs of pages that repeat an earlier one: the same title and text at another address."""
    seen, copies = set(), set()
    for hit, text in found:
        mark = (_subject_title(hit).lower(), text[:1500])
        if text and mark in seen:
            copies.add(hit.url)
        seen.add(mark)
    return copies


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
MONTHS = {word[:3] for word in DATE_WORDS}


def _is_date_word(word: str) -> bool:
    return word in DATE_WORDS or bool(re.fullmatch(r"\d\d?|(?:19|20)\d\d", word))


def _name_words(text: str) -> set[str]:
    """Words to compare names by, with "inventories" and "inventory" as one."""
    words = set(tokenize(text)) - STOPWORDS
    return {word[:-2] + "y" if word.endswith("ie") else word for word in words}


ASIDE = re.compile(r"\([^)]*\)|\[[^\]]*\]|[*†‡§]")  # "Japan (JPN)*", "Inventories [4]"
NAME_WORDS = 10  # a cell with more words is a description, not a name


EVENTS = {  # how a page says it: the word that stands for all of them
    "founded": "founding foundation established establishment formed formation created creation",
    "opened": "opening inaugurated inauguration open",
    "born": "birth",
    "died": "death",
    "launched": "launch launching",
    "dedicated": "dedication",
}
SAME = {word: main for main, words in EVENTS.items() for word in (main, *words.split())}


def _words(text: str) -> set[str]:
    """Words to compare, with "birth" and "born" as one."""
    return {SAME.get(word, word) for word in _name_words(text)}


def _names(row: str) -> list[set[str]]:
    """The words of each cell that names something."""
    found = []
    for cell in row.split(" | "):
        words = _words(ASIDE.sub(" ", cell)) or _words(cell)
        if len(words) <= NAME_WORDS and any(
            re.search(r"[^\W\d_]", word) and not _is_date_word(word) for word in words
        ):
            found.append(words)
    return found


@lru_cache(50_000)
def _stem(word: str) -> str:
    """The start of a word, so that "orthodoxy" finds "orthodox" and "opening" finds "opened"."""
    if word in SAME or "_" in word:  # MAX_FRAME_SIZE is a name of its own
        return SAME.get(word, word)
    return re.sub(r"(?<=\w{4})(?:ing|ed|er|or)$", "", word)[:6]


def _stems(text: str) -> list[str]:
    return [_stem(word) for word in tokenize(text)]


def is_named(heading: str, query: str) -> bool:
    """True if the question holds every word of a heading, apart from its number."""
    words = _words(re.sub(r"^[\d.]+\s", "", heading))
    return bool(words) and words <= _words(query)


def named_rows(rows: Sequence[str], query: str) -> dict[int, set[str]]:
    """Rows with a cell whose whole name is in the question: row number -> the words they share.

    "Total assets" is left out if "Total current assets" was asked for and found.
    """
    asked = _words(query)
    found = {}
    for number, row in enumerate(rows):
        if len({cell.strip() for cell in row.split(" | ") if cell.strip()}) < 2:
            continue  # a title that runs across the table
        names = [name for name in _names(row) if name <= asked]
        if names:
            found[number] = max(names, key=len)
    every = {frozenset(name) for name in found.values()}
    return {n: name for n, name in found.items() if not any(name < other for other in every)}


YEARS = r"\b(?:1\d|20)\d\d\b"
ANSWERS = [  # what a question asks for, how a text that says it looks, and what that is worth
    (re.compile(r"\b(?:birth|born)\b", re.I),
     re.compile(rf"\bborn\b.{{0,80}}{YEARS}|\bbirth\b.{{0,40}}{YEARS}|\([^()]{{0,60}}{YEARS}\s?[-–—]", re.I | re.S), 0.4),
    (re.compile(r"\bv\.? .*\b(?:hold|holding|held)\b", re.I),
     re.compile(r"\bwe (?:\w+ )?(?:hold|conclude|reaffirm)\b", re.I), 0.6),
    (re.compile(r"\bv\.? .*\bopinion\b", re.I),
     re.compile(r"(?<!\bI )\b(?:cannot|must|may not|unless|entitled|no \w+ (?:can|may|shall))\b", re.I), 0.4),
    (re.compile(r"\b(?:prices?|pricing|costs?|fees?|charges?|paid|plans?)\b", re.I),
     re.compile(r"[$€£¥]\s?\d"), 0.3),
]
NEAR = {  # an event and a year close to each other
    main: re.compile(rf"\b(?:{main}|{words.replace(' ', '|')})\b.{{0,60}}{YEARS}|{YEARS}.{{0,40}}\b{main}\b", re.I | re.S)
    for main, words in EVENTS.items()
}


def answer_score(text: str, query: str) -> float:
    """More than 0 if a text gives the kind of thing asked for: a birth date, a ruling, a price."""
    score = max((worth for asks, gives, worth in ANSWERS if asks.search(query) and gives.search(text)), default=0)
    if re.search(r"\b(?:year|date|when)\b", query, re.I):
        asked = _words(query)
        if any(event in asked and near.search(text) for event, near in NEAR.items()):
            score = max(score, 0.4)
    return score


FIGURES = re.compile(r"\b(?:pric(?:es?|ing)|costs?|fees?|plans?|billing|limits?|quotas?)\b", re.I)
PRICE = re.compile(r"[$€£¥]\s?\d")
MAIN_TABLE = 2.0  # for a table whose heading names nothing but the subject


def figures_score(item: Slice, query: str, page_title: str) -> float:
    """0 to MAIN_TABLE: whether a table gives the prices or limits a question or its page is about."""
    if not FIGURES.search(f"{query} {page_title}"):
        return 0.0
    rows = [line for line in item.text.split("\n") if " | " in line][1:]
    if not rows or item.kind == "section" and len(rows) < 3:
        return 0.0
    wanted = PRICE if re.search(r"\bpric|\bbilling|\bcosts?\b", page_title, re.I) else re.compile(r"\d")
    if 2 * sum(bool(wanted.search(row)) for row in rows) < len(rows):
        return 0.0
    known = _name_words(f"{query} {page_title}")
    heading = _name_words(item.path[-1] if item.path else item.title)
    return MAIN_TABLE if heading <= known else 0.8


def line_scores(lines: Sequence[str], query: str) -> list[float]:
    """How much of the question each line shares. Words few lines have count more."""
    asked = set(map(_stem, _name_words(query)))
    words = [set(_stems(line)) for line in lines]
    counts = Counter(word for line in words for word in line & asked)
    weights = {word: math.log(1 + len(lines) / count) for word, count in counts.items()}
    extra = max(weights.values(), default=0)
    return [
        sum(weights[word] for word in shared) + (extra if shared and answer_score(line, query) else 0)
        for line, shared in ((line, found & asked) for line, found in zip(lines, words))
    ]


def named_columns(header: str, query: str) -> set[str]:
    """The words of all column names that stand in the question in full."""
    asked = _words(query)
    return set().union(*(name for name in _names(header) if name <= asked))


def _dates(text: str) -> set[str]:
    """Days, months and years, with "December" and "Dec" as one."""
    words = {word[:3] if word[:3] in MONTHS else word for word in tokenize(text) if word.isalnum()}
    return {word for word in words if word in MONTHS or _is_date_word(word)}


def _word_weights(texts: Sequence[set[str]], query: str) -> dict[str, float]:
    """The words of the question without dates. Words few texts have count more."""
    asked = _words(query)
    asked = {word for word in asked if not _is_date_word(word)} or asked
    counts = {word: sum(word in text or word[:-1] + "ie" in text for text in texts) for word in asked}
    return {word: math.log(1 + len(texts) / count) if count else 1.0 for word, count in counts.items()}


def table_score(item: Slice, query: str, weights: dict[str, float] | None = None) -> float:
    """0 to 4.5: how well a table's row names, title, columns and dates match the question.

    Long tables lose out in BM25, though one row may be exactly what was asked for.
    """
    if item.kind != "table":
        return 0.0
    weights = weights or _word_weights([], query)
    whole = sum(weights.values()) or 1

    def match(name: str) -> float:
        named = _words(ASIDE.sub(" ", name))
        shared = named & weights.keys()
        return len(shared) / len(named) * sum(weights[word] for word in shared) / whole if named else 0

    lines = item.text.split("\n")
    score = match(item.title)
    rows = set().union(*named_rows(lines[1:], query).values())
    columns = named_columns(lines[0], query)
    if rows or len(columns) > 1:
        named = (rows | columns) & weights.keys()
        score += (3 if rows else 1.5) * sum(weights[word] for word in named) / whole
    else:
        score = score / 2 + max(match(line.split(" | ")[0]) for line in lines)
    if score and (dates := _dates(query)):
        top = _dates("\n".join((item.title, *lines[:3])))
        score += len(dates & top) / len(dates) / 2
    return score


def slice_scores(slices: Sequence[Slice], query: str, full_query: str = "") -> list[float]:
    """Word match from 0 to 1, plus table_score, which gets the question in full.

    The top heading is left out: every slice shares it, so it would only favour short ones.
    """
    words = [tokenize("\n".join((*item.path[1:], item.text))) for item in slices]
    scores = bm25(" ".join(_stems(query)), [" ".join(map(_stem, found)) for found in words])
    best = max(scores, default=0)
    full_query = full_query or query
    weights = _word_weights([{SAME.get(word, word) for word in found} for found in words], full_query)
    return [
        score / best + table_score(item, full_query, weights) if best else 0.0
        for score, item in zip(scores, slices)
    ]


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
    weights = _weights(context.query, [f"{h.title}\n{h.snippet}".lower() for h in hits])
    copies = _copies([(h, h.snippet) for h in hits])
    ranked, foreign = [], set()
    for i, hit in enumerate(hits):
        hit = _dated(hit)
        total = scores[i] + role_score(hit, context)
        snippet = Slice("", "section", hit.title, (), hit.snippet)
        total += _answer_score(hit, [snippet], context.query, weights) - 6 * (hit.url in copies)
        if _translated(hit, hit.snippet, context.query):
            foreign.add(hit.url)
            total -= 3
        trust = min(max(trust_score(hit, context), 0.0), 1.0)
        total += _priority(hit, context, trust) + _fact_score(hit, context.query)
        why = _why(hit, context.query)
        if context.max_age_days or LATEST.search(context.query) or DOCS.search(context.query):
            why += _age_note(hit, context)
        ranked.append((total, RankedHit(hit, trust, why)))
    return _order(ranked, context, set(), foreign)


async def rank_candidates(found: list[Candidate], context: QueryContext) -> list[RankedHit]:
    """Rank opened sources using availability, evidence, relevance and role."""
    bodies = [" ".join(s.text for s in c.doc.slices)[:32000] if c.doc else "" for c in found]
    texts = [f"{c.hit.title} {c.hit.snippet} {body}" for c, body in zip(found, bodies)]
    matches = bm25(context.query, texts)
    best = max(matches, default=0) or 1
    weights = _weights(context.query, [text.lower() for text in texts])
    copies = _copies([(c.hit, body) for c, body in zip(found, bodies)])
    ranked = []
    outdated, foreign, unread = set(), set(), set()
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
        score += {0.9: 1.5, 0.3: -1.5}.get(trust, 0)  # first-hand tests, paid lists
        score += role_score(c.hit, context) + min(len(terms), 3) * 0.22
        if not c.doc:
            unread.add(hit.url)
            score -= 1 if _is_named_source(hit, trust, context.query) else 5
        if "outdated" in warnings or (c.doc and OLD.search(c.doc.title)):
            outdated.add(hit.url)
        score += _fact_score(hit, context.query, body)
        read = c.doc.slices if c.doc else [Slice("", "section", hit.title, (), hit.snippet)]
        score += _answer_score(hit, read, context.query, weights) - 6 * (hit.url in copies)
        if _translated(hit, body or hit.snippet, context.query):
            foreign.add(hit.url)
            score -= 3
        note = _age_note(hit, context)
        ranked.append((score, RankedHit(hit, trust, why[:300 - len(note)] + note)))
    return _order(ranked, context, outdated, foreign, unread)


def _fact_score(hit: Hit, query: str, body: str = "") -> int:
    if len(query.split()) > 12 or not re.match(r"^(when|where|who|what)\b", query, re.I):
        return 0
    if re.search(r"/(?:posts?|status|reels?|shorts|tweets?)/|/@", urlsplit(hit.url).path, re.I):
        return -4
    return 2 if body.strip() else 0


def _is_publisher(brand: str, query: str) -> bool:
    """True if the site is named after one or two words of the query, as in "pine-lang" for Pine."""
    words = re.findall(r"\w+", query.lower())
    names = (set(words) | set(tokenize(query))) - STOPWORDS
    names |= {a + b for a, b in zip(words, words[1:]) if a not in STOPWORDS and len(a + b) > 5}
    core = re.sub(r"-?(?:lang|project|docs|software|foundation|db)$", "", brand)
    return bool({brand, core} & names)


TOP_LIST = re.compile(r"\btop\s+10\b|affiliate (?:link|commission)", re.I)
LISTING = re.compile(r"\b(?:top\s+\d+|best|ranked|picks|compared|reviewed|roundup)\b", re.I)
COMMISSION = re.compile(
    r"\b(?:earns?|receives?|get) (?:an? )?(?:small |affiliate |referral )*commissions?\b"
    r"|\baffiliate (?:links?|commissions?|partners?)\b", re.I
)
MEASURED = re.compile(r"\b(?:we|i) (?:measured|tested|ran|observed|timed|benchmarked)\b", re.I)
VALUE = re.compile(
    r"\b\d[\d,.]*\s?(?:ms|s|seconds?|minutes?|hours?|days?|kg|g|kb|mb|gb|db|°?c|%|jobs?|requests?)(?!\w)", re.I
)
METHOD = re.compile(
    r"\b(?:using an? |logged|calibrated|repeated|each run|\w+ runs\b|test setup|the same (?:\w+ )?(?:machine|server|hardware|load|data|input|stream)"
    r"|on one (?:machine|server)|for (?:a|one|\w+) (?:days?|weeks?|months?)|every \d+)", re.I
)


def _measured(body: str) -> bool:
    """A real first-hand test: several different values, and a word on how it was done."""
    values = {m.group().lower() for m in VALUE.finditer(body)}
    return bool(MEASURED.search(body) and len(values) >= 3 and METHOD.search(body))


def _evidence(hit: Hit, body: str, query: str) -> tuple[float, str]:
    host = (urlsplit(hit.url).hostname or "").lower()
    labels = host.split(".")
    brand = labels[-3] if len(labels) >= 3 and labels[-2] in {"co", "com", "org"} else labels[-2] if len(labels) >= 2 else ""
    if set(labels[:-2]) & {"community", "forum", "forums", "discuss"}:
        return 0.55, "Community discussion hosted on the publisher’s domain."
    if host.endswith((".gov", ".gov.uk")) or _is_publisher(brand, query):
        return 0.95, "Published by a government or the organization named in the search."
    listed = bool(LISTING.search(hit.title))
    paid = bool(COMMISSION.search(f"{hit.title} {hit.snippet} {body}"))
    if TOP_LIST.search(hit.title) or (paid and (listed or re.search(r"\bguide\b", hit.title, re.I))):
        return 0.3, "A ranked list or buying guide, or a page paid by commission."
    text = f"{hit.title}\n{body}"
    if not listed and not paid and MEASURED.search(text):
        if _measured(text):
            return 0.9, "Reports first-hand measurements with units and how they were made."
        if VALUE.search(body):
            return 0.6, "Mentions its own measurement, but not how it was made."
    return 0.5, "Source authority is unconfirmed."


def _priority(hit: Hit, context: QueryContext, trust: float) -> float:
    """Prefer matching primary sources and distinguish similar filings and opinions."""
    query = context.query.lower()
    title = hit.title.lower()
    words = set(tokenize(query)) - STOPWORDS
    title_words = set(tokenize(title))
    # For a table or a fact, what the page says matters more than who runs the site.
    official = 1.5 if (TABLE.search(query) or FACT.search(query)) and not FILING.search(query) else 4.0
    score = official if trust == 0.95 and words.intersection(title_words | set(tokenize(hit.snippet))) else 0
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
