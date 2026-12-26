"""Time machine (POST /timeline): find which dated rule applied on a given date.

Works with no AI key. Never guesses missing or ambiguous dates, and returns
exact verbatim sentences from the page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from .injection import REMOVED_NOTE
from .models import Account, Document, EngineError, Warning
from .proof import text_fragment_link

router = APIRouter()

# --- request & route ---


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, hide_input_in_errors=True)


class _AccountIn(_Strict):
    username: str = Field("", repr=False)
    password: str = Field("", repr=False)
    login_url: str = Field("", repr=False)
    cookie: str = Field("", repr=False, pattern=r"^[^\r\n\x00]*$")


class TimelineIn(_Strict):
    url: str
    date: str
    query: str | None = None
    account: _AccountIn | None = None


@router.post("/timeline")
async def timeline(body: TimelineIn, request: Request) -> dict[str, Any]:
    url = body.url.strip()
    date_text = body.date.strip()
    query = body.query.strip() if body.query else None
    if not url or not date_text:
        raise EngineError("unsupported", "Both url and date are required.")
    target_date = parse_date(date_text)
    if target_date is None:
        raise EngineError("unsupported", "Date must be a valid full date (for example YYYY-MM-DD).")
    account = Account(**body.account.model_dump()) if body.account else None
    doc, warnings = await request.app.state.load(url, account)
    return analyze_document(doc, target_date, warnings, query=query)


# --- dates ---

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}  # fmt: skip
_MONTH_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATE_RE = re.compile(
    rf"(?P<iso>(?<!\d)\d{{4}}-(?:0?[1-9]|1[0-2])-(?:0?[1-9]|[12]\d|3[01])(?!\d))"
    rf"|(?P<ymd>(?<!\d)\d{{4}}/(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])(?!\d))"
    rf"|(?P<slash>(?<!\d)\d{{1,2}}/\d{{1,2}}/\d{{4}}(?!\d))"
    rf"|(?P<dmy>\b(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<m1>{_MONTH_NAMES})\.?,?\s+(?P<y1>\d{{4}})\b)"
    rf"|(?P<mdy>\b(?P<m2>{_MONTH_NAMES})\.?\s+(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<y2>\d{{4}})\b)",
    re.I,
)


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _date_from_match(match: re.Match[str]) -> date | None:
    if match.group("iso"):
        y, m, d = map(int, match.group("iso").split("-"))
        return _safe_date(y, m, d)
    if match.group("ymd"):
        y, m, d = map(int, match.group("ymd").split("/"))
        return _safe_date(y, m, d)
    if match.group("slash"):
        a, b, y = map(int, match.group("slash").split("/"))
        # Reject ambiguous DD/MM vs MM/DD dates when both parts are <= 12.
        if a > 12 and b <= 12:
            return _safe_date(y, b, a)
        if b > 12 and a <= 12:
            return _safe_date(y, a, b)
        return None
    if match.group("dmy"):
        d = int(match.group("d1"))
        m = _MONTHS[match.group("m1").lower()]
        y = int(match.group("y1"))
        return _safe_date(y, m, d)
    if match.group("mdy"):
        m = _MONTHS[match.group("m2").lower()]
        d = int(match.group("d2"))
        y = int(match.group("y2"))
        return _safe_date(y, m, d)
    return None


def parse_date(text: str) -> date | None:
    """Parse a single full date string without guessing missing parts."""
    cleaned = text.strip()
    match = _DATE_RE.fullmatch(cleaned)
    return _date_from_match(match) if match else None


def find_dates(text: str) -> list[tuple[int, date]]:
    """Return (char_offset, date) for every unambiguous full date in text."""
    found: list[tuple[int, date]] = []
    for match in _DATE_RE.finditer(text):
        parsed = _date_from_match(match)
        if parsed is not None:
            found.append((match.start(), parsed))
    return found


# --- sentences ---

_ABBREVIATIONS = {
    "a.m.", "p.m.", "u.s.", "u.k.", "e.g.", "i.e.", "et.", "al.", "cf.", "v.", "vs.",
    "no.", "mr.", "mrs.", "ms.", "dr.", "prof.", "jr.", "sr.", "inc.", "ltd.", "co.",
    "corp.", "st.", "sec.", "art.", "p.", "pp.", "jan.", "feb.", "mar.", "apr.", "aug.",
    "sept.", "oct.", "nov.", "dec.",
}  # fmt: skip
_SENTENCE_END = re.compile(r"""[.!?]+["'”’)\]]*(?:\s+|$)""")


def _split_sentences(line: str) -> list[str]:
    """Split a line into exact substrings without breaking common abbreviations."""
    pieces: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(line):
        raw_end = match.group(0).rstrip()
        before = line[start : match.start()] + raw_end
        last_word = before.rsplit(None, 1)[-1].lower().lstrip("\"'([") if before.strip() else ""
        if last_word in _ABBREVIATIONS and match.end() < len(line):
            continue
        piece = line[start : match.end()].strip()
        if piece:
            pieces.append(piece)
        start = match.end()
    tail = line[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


def _iter_sentences(doc: Document) -> list[tuple[str, str]]:
    """Return (slice_id, exact_sentence) pairs that appear verbatim in doc.slices."""
    found: list[tuple[str, str]] = []
    for item in doc.slices:
        for line in item.text.splitlines():
            for piece in _split_sentences(line):
                if piece and piece != REMOVED_NOTE and piece in item.text:
                    found.append((item.slice_id, piece))
    return found


# --- rule extraction ---

_EFFECTIVE_RE = re.compile(
    r"\b(?<!not\s)(?<!never\s)(?:effective(?:\s+(?:from|on|as\s+of))?"
    r"|takes?\s+effect(?:\s+(?:from|on))?|took\s+effect(?:\s+(?:from|on))?"
    r"|in\s+(?:effect|force)\s+(?:from|as\s+of|on)|comes?\s+into\s+force\s+on|came\s+into\s+force\s+on"
    r"|commenc(?:es?|ed)\s+on|appl(?:ies|icable)\s+from)\b",
    re.I,
)
_AMENDED_RE = re.compile(
    r"\b(?<!not\s)(?<!never\s)(?:amend(?:ed|ment)?|updat(?:ed|e)|revis(?:ed|ion)"
    r"|modif(?:ied|ication)|supersed(?:ed|es)|replac(?:ed|es))\b",
    re.I,
)
_SUSPENDED_RE = re.compile(
    r"\b(?<!not\s)(?<!never\s)(?:suspend(?:ed|s)?|paus(?:ed|es)?)\b",
    re.I,
)
_REPEALED_RE = re.compile(
    r"\b(?<!not\s)(?<!never\s)(?:repeal(?:ed|s)?|revok(?:ed|es)?|rescind(?:ed|s)?"
    r"|terminat(?:ed|es)?|abolish(?:ed|es)?)\b",
    re.I,
)
_UNTIL_RE = re.compile(r"\b(?:until|to)\b", re.I)
_THROUGH_RE = re.compile(r"\bthrough\b", re.I)
_KIND_ORDER = {"effective": 0, "amended": 1, "suspended": 2, "repealed": 3}


@dataclass(frozen=True)
class _Step:
    date: date
    kind: str
    sentence: str
    slice_id: str
    index: int
    start_date: date | None = None
    end_date: date | None = None
    end_inclusive: bool = False


def _closest_after(pos: int, dates: list[tuple[int, date]]) -> date | None:
    for offset, parsed in dates:
        if offset >= pos:
            return parsed
    return None


def _extract_step(slice_id: str, sentence: str, index: int) -> _Step | None:
    """Extract a dated rule step from one sentence, or None if no full date is present."""
    dates = find_dates(sentence)
    if not dates:
        return None

    repeal_m = _REPEALED_RE.search(sentence)
    suspend_m = _SUSPENDED_RE.search(sentence)
    amend_m = _AMENDED_RE.search(sentence)
    eff_m = _EFFECTIVE_RE.search(sentence)

    if repeal_m:
        chosen = _closest_after(repeal_m.end(), dates) or dates[0][1]
        return _Step(date=chosen, kind="repealed", sentence=sentence, slice_id=slice_id, index=index)

    if suspend_m:
        until_m = _UNTIL_RE.search(sentence, suspend_m.end())
        through_m = _THROUGH_RE.search(sentence, suspend_m.end())
        end_m = through_m or until_m
        end_date = _closest_after(end_m.end(), dates) if end_m else None
        start_date = None
        for offset, parsed in dates:
            if offset >= suspend_m.end() and (end_m is None or offset < end_m.start()):
                start_date = parsed
                break
        if end_date is None and start_date is None:
            start_date = dates[0][1]
        step_date = start_date or end_date
        assert step_date is not None
        return _Step(
            date=step_date,
            kind="suspended",
            sentence=sentence,
            slice_id=slice_id,
            index=index,
            start_date=start_date,
            end_date=end_date,
            end_inclusive=through_m is not None,
        )

    if amend_m:
        # Prefer an explicit "effective from" date when an amendment states both adoption and effective dates.
        chosen = (
            (_closest_after(eff_m.end(), dates) if eff_m and eff_m.start() > amend_m.start() else None)
            or _closest_after(amend_m.end(), dates)
            or dates[0][1]
        )
        return _Step(date=chosen, kind="amended", sentence=sentence, slice_id=slice_id, index=index)

    if eff_m:
        chosen = _closest_after(eff_m.end(), dates) or dates[0][1]
        return _Step(date=chosen, kind="effective", sentence=sentence, slice_id=slice_id, index=index)

    return None


def extract_steps(doc: Document) -> list[_Step]:
    """Find all dated rule steps in doc.slices and sort them chronologically."""
    steps: list[_Step] = []
    for idx, (slice_id, sentence) in enumerate(_iter_sentences(doc)):
        step = _extract_step(slice_id, sentence, idx)
        if step is not None:
            steps.append(step)
    steps.sort(key=lambda s: (s.date, _KIND_ORDER[s.kind], s.index))
    return steps


# --- topic matching & ambiguity ---

_TOPIC_WORD = re.compile(r"[a-z]+")
_STOP_AND_CUE_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "if", "in",
    "into", "is", "it", "its", "may", "might", "must", "no", "not", "of", "on", "or",
    "our", "shall", "should", "so", "some", "such", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "to", "until", "through",
    "was", "were", "will", "with", "would", "all", "any", "each", "every",
    "effective", "effect", "force", "takes", "took", "take", "comes", "came", "come",
    "commences", "commenced", "applies", "applicable", "rule", "rules", "policy",
    "amended", "amend", "amendment", "updated", "update", "revised", "revision",
    "modified", "modification", "superseded", "supersedes", "replaced", "replaces",
    "suspended", "suspend", "suspends", "paused", "pause", "pauses",
    "repealed", "repeal", "repeals", "revoked", "revoke", "revokes", "rescinded",
    "rescind", "rescinds", "terminated", "terminate", "terminates", "abolished",
    "abolish", "abolishes", "dated", "date", "following", "under", "per",
    *_MONTHS.keys(),
}  # fmt: skip


def _stem_word(word: str) -> str:
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "shes", "ches", "xes", "zes")) and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _topic_terms(text: str) -> set[str]:
    return {
        _stem_word(w)
        for w in _TOPIC_WORD.findall(text.lower())
        if len(w) > 1 and w not in _STOP_AND_CUE_WORDS
    }


def _filter_by_query(steps: list[_Step], doc: Document, query: str) -> list[_Step]:
    q_terms = _topic_terms(query)
    if not q_terms:
        return []
    titles = {s.slice_id: s.title for s in doc.slices}
    scored: list[tuple[int, _Step]] = []
    for step in steps:
        s_terms = _topic_terms(step.sentence) | _topic_terms(titles.get(step.slice_id, ""))
        score = len(q_terms & s_terms)
        if score > 0:
            scored.append((score, step))
    if not scored:
        return []
    best = max(score for score, _ in scored)
    return [step for score, step in scored if score == best]


def _is_ambiguous(steps: list[_Step]) -> bool:
    """True when dated steps appear to belong to different rules or ownership is unclear."""
    if len(steps) <= 1:
        return False
    anchor_terms: set[str] = set()
    eff_count = 0
    for step in steps:
        terms = _topic_terms(step.sentence)
        if step.kind == "effective":
            eff_count += 1
            if eff_count > 1:
                union = anchor_terms | terms
                overlap = len(anchor_terms & terms) / len(union) if union else 0.0
                if overlap < 0.5:
                    return True
            anchor_terms |= terms
            continue
        if not terms:
            continue
        if not anchor_terms:
            anchor_terms |= terms
        elif anchor_terms.isdisjoint(terms):
            return True
        else:
            anchor_terms |= terms
    return False


# --- timeline evaluation ---


def _suspension_active(step: _Step, target: date, has_current: bool, has_future_eff: bool) -> bool:
    if step.start_date is not None and step.end_date is not None:
        if step.end_inclusive:
            return step.start_date <= target <= step.end_date
        return step.start_date <= target < step.end_date
    if step.end_date is not None:
        if not has_current and has_future_eff:
            return False
        return target < step.end_date if not step.end_inclusive else target <= step.end_date
    if step.start_date is not None:
        return step.start_date <= target
    return False


def _step_dict(step: _Step, url: str, target: date) -> dict[str, Any]:
    return {
        "date": step.date.isoformat(),
        "end_date": step.end_date.isoformat() if step.end_date else None,
        "kind": step.kind,
        "sentence": step.sentence,
        "slice_id": step.slice_id,
        "link": text_fragment_link(url, step.sentence),
        "future": step.date > target,
    }


def _timeline_slice_text(status: str, applied: _Step | None, steps: list[_Step], target: date) -> str:
    if not steps:
        return f"No dated rules found for {target.isoformat()}."
    lines = [f"Date: {target.isoformat()} ({status})"]
    if applied is not None:
        lines.append(f"Applied ({applied.date.isoformat()}): {applied.sentence}")
    lines.append("Steps:")
    for step in steps:
        lines.append(f"- {step.date.isoformat()} [{step.kind}] {step.sentence}")
    return "\n".join(lines)


def analyze_document(
    doc: Document,
    target_date: date,
    warnings: tuple[Warning, ...] = (),
    *,
    query: str | None = None,
) -> dict[str, Any]:
    """Compute which rule applied on target_date and return all dated steps."""
    steps = extract_steps(doc)
    if query:
        steps = _filter_by_query(steps, doc, query)
    if not steps:
        return {
            "url": doc.url,
            "date": target_date.isoformat(),
            "status": "not_found",
            "applied": None,
            "steps": [],
            "future_changes": [],
            "slice": {"title": "Timeline", "text": _timeline_slice_text("not_found", None, [], target_date)},
            "warnings": [w.as_dict() for w in warnings[:20]],
        }

    if _is_ambiguous(steps):
        step_dicts = [_step_dict(s, doc.url, target_date) for s in steps]
        future_dicts = [s for s in step_dicts if s["future"]]
        return {
            "url": doc.url,
            "date": target_date.isoformat(),
            "status": "ambiguous",
            "applied": None,
            "steps": step_dicts,
            "future_changes": future_dicts,
            "slice": {
                "title": "Timeline",
                "text": _timeline_slice_text("ambiguous", None, steps, target_date),
            },
            "warnings": [w.as_dict() for w in warnings[:20]],
        }

    current_rule: _Step | None = None
    repealed = False
    active_suspension: _Step | None = None
    has_future_eff = any(s.kind in ("effective", "amended") and s.date > target_date for s in steps)

    for step in steps:
        if step.kind in ("effective", "amended") and step.date <= target_date:
            current_rule = step
            repealed = False
            active_suspension = None
        elif step.kind == "repealed" and step.date <= target_date:
            repealed = True
            current_rule = None
            active_suspension = None
        elif step.kind == "suspended" and not repealed:
            if _suspension_active(step, target_date, current_rule is not None, has_future_eff):
                active_suspension = step

    if repealed:
        status = "repealed"
        applied = None
    elif active_suspension is not None:
        status = "suspended"
        applied = None
    elif current_rule is not None:
        status = "active"
        applied = current_rule
    else:
        status = "not_yet_effective"
        applied = None

    step_dicts = [_step_dict(s, doc.url, target_date) for s in steps]
    future_dicts = [s for s in step_dicts if s["future"]]
    return {
        "url": doc.url,
        "date": target_date.isoformat(),
        "status": status,
        "applied": _step_dict(applied, doc.url, target_date) if applied else None,
        "steps": step_dicts,
        "future_changes": future_dicts,
        "slice": {
            "title": "Timeline",
            "text": _timeline_slice_text(status, applied, steps, target_date),
        },
        "warnings": [w.as_dict() for w in warnings[:20]],
    }
