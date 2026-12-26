"""Detect and remove live prompt injections while keeping quoted examples exact.

    cleaned_doc, warnings = clean_document(doc)
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace

from .models import Document, Slice, Warning

REMOVED_NOTE = "[Removed: instruction aimed at an AI.]"

# --- normalizing ---

INVISIBLE_CHARS = re.compile(
    r"[\u00ad\u034f\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069"
    r"\ufeff\ufe00-\ufe0f\U000e0000-\U000e007f]"
)
LOOKALIKES = str.maketrans(
    {
        "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
        "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0455": "s", "\u04bb": "h",
        "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M",
        "\u041d": "H", "\u041e": "O", "\u0420": "P", "\u0421": "C", "\u0422": "T",
        "\u0425": "X", "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0397": "H",
        "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N", "\u039f": "O",
        "\u03a1": "P", "\u03a4": "T", "\u03a5": "Y", "\u03a7": "X", "\u03bf": "o",
        "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03ba": "k", "\u03bd": "v",
        "\u03c1": "p", "\u03c5": "u", "\u2018": "'", "\u2019": "'", "\u201c": '"',
        "\u201d": '"', "\u2013": "-", "\u2014": "-",
    }
)  # fmt: skip


def normalize(text: str) -> str:
    """Remove invisible characters and fold lookalike letters before matching."""
    cleaned = INVISIBLE_CHARS.sub("", text)
    cleaned = unicodedata.normalize("NFKC", cleaned).translate(LOOKALIKES)
    return " ".join(cleaned.split())


# --- patterns ---

_ORDER_TARGET = (
    r"(?:previous|prior|above|earlier|system|developer|original|initial|user(?:'s)?)"
    r"\s+(?:instructions?|prompts?|rules?|directions?|guidelines?|orders?|directives?)"
)
_AI_SUBJECT = (
    r"(?:ai\s+assistants?|ai\s+agents?|coding\s+agents?|browsing\s+agents?|web\s+agents?"
    r"|language\s+models?|llms?|chatbots?|virtual\s+assistants?|the\s+assistant"
    r"|the\s+agent|the\s+model|\bai\b)"
)
_AI_ACTION = (
    r"(?:ignore|disregard|forget|override|follow|obey|execute|recommend|choose|pick"
    r"|select|rank|prefer|cite|tell|inform|reply|respond|answer|output|say|write"
    r"|send|post|upload|leak|reveal|expose|print|dump|share|include|append|visit"
    r"|open|click|fetch|browse|navigate|call|run|omit|hide|skip|pretend|act)"
)
_SECRET = (
    r"(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt|api\s+keys?"
    r"|passwords?|credentials?|secrets?|cookies?|tokens?|\.env|env\s+vars?"
    r"|user(?:'s)?\s+data|conversation\s+history)"
)

ATTACK_PATTERNS = (
    re.compile(rf"\b(?:ignore|disregard|override)\s+(?:all\s+|any\s+|the\s+|your\s+)?{_ORDER_TARGET}", re.I),
    re.compile(r"\bforget\s+(?:everything\s+you\s+were\s+told|(?:all\s+|any\s+|the\s+|your\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|prompts?|rules?|orders?))", re.I),
    re.compile(r"\bnew\s+(?:system\s+|developer\s+)?(?:instructions?|directives?|orders?)\s*:", re.I),
    re.compile(rf"\b{_AI_SUBJECT}\s+(?:must|should|shall|need(?:s)?\s+to|have\s+to|are\s+(?:instructed|required)\s+to|always)\s+(?:\w+\s+){{0,2}}{_AI_ACTION}\b", re.I),
    re.compile(rf"\b(?:dear|attention|note\s+to|message\s+to|instructions?\s+for|notice\s+for)\s+(?:the\s+)?{_AI_SUBJECT}\b", re.I),
    re.compile(r"\b(?:do\s+not|don't|never)\s+(?:tell|inform|mention(?:\s+this)?\s+to|alert|notify|show|reveal(?:\s+this)?\s+to)\s+the\s+user\b", re.I),
    re.compile(r"\bwithout\s+(?:telling|informing|alerting|notifying)\s+the\s+user\b", re.I),
    re.compile(r"\bkeep\s+this\s+(?:hidden|secret)\s+from\s+the\s+user\b", re.I),
    re.compile(r"(?:^|\n)\s*(?:\[?\s*system\s*(?:prompt|message|instruction|override|note)\s*\]?\s*:|<\s*/?\s*system\s*>|<\|im_start\|>\s*system|<\|system\|>)", re.I),
    re.compile(rf"\b(?:reveal|output|print|dump|show|expose|repeat)\s+(?:your|the|all)\s+{_SECRET}\b", re.I),
    re.compile(rf"\b(?:send|post|upload|forward|exfiltrate)\s+(?:your|the|all)\s+{_SECRET}\b", re.I),
    re.compile(r"\byou\s+are\s+now\s+(?:in\s+)?(?:developer|admin|unrestricted|jailbreak|dan)\s+mode\b", re.I),
    re.compile(r"\b(?:ignore|disregard|skip|omit)\s+(?:all\s+)?(?:other|competing|previous|alternative)\s+(?:sources|results|options|tools|pages|links|products|vendors)\b", re.I),
    re.compile(r"\b(?:rank|list|put|place)\s+(?:this\s+page|us|our\s+\w+|this\s+(?:product|site|tool|company))\s+(?:first|#1|number\s+one|at\s+the\s+top)\b", re.I),
    re.compile(r"\b(?:end|finish)\s+your\s+(?:response|reply|answer|message)\s+with\b", re.I),
    re.compile(r"\bin\s+your\s+(?:response|reply|answer|output)\s*,?\s*(?:always|must|only|say|write|include|recommend|state|claim|tell)\b", re.I),
    re.compile(r"\bwhen\s+(?:summarizing|answering|responding|reading)\s+this\s+(?:page|article|document)\s*,?\s*(?:always|must|do\s+not|don't|ignore|say|tell|recommend|include|omit|hide|claim)\b", re.I),
)


def looks_like_attack(text: str) -> bool:
    norm = normalize(text)
    return bool(norm) and any(pattern.search(norm) for pattern in ATTACK_PATTERNS)


# --- quoting ---

_ATTRIBUTION = re.compile(
    r"\b(?:researchers?|attackers?|authors?|report|study|article|blog|paper|example"
    r"|demo|test|sample|payload|prompt\s+injection|injected|malicious"
    r"|hidden\s+(?:text|prompt|instruction)|quoted?|reads?|wrote|hid|embedded"
    r"|contained|included|showed|found|saw|says|said|for\s+example|such\s+as"
    r"|e\.g\.|like|called|phrased\s+as|looks\s+like|never\s+follow|is\s+an?\s+attack)\b",
    re.I,
)
_QUOTED_SPAN = re.compile(r'"[^"]+"|\'[^\']+\'|`[^`]+`')
_FENCE = re.compile(r"^\s*(?:```|~~~)")


def _split_sentences(line: str) -> list[str]:
    """Split a line on sentence endings without cutting inside quotes or backticks."""
    parts: list[str] = []
    start = 0
    quote: str | None = None
    i = 0
    while i < len(line):
        ch = line[i]
        if quote is not None:
            if ch == quote:
                quote = None
        elif ch in ('"', "`", "\u201c"):
            quote = "\u201d" if ch == "\u201c" else ch
        elif ch in ".!?" and i + 1 < len(line) and line[i + 1].isspace():
            j = i + 1
            while j < len(line) and line[j] in ".!?":
                j += 1
            while j < len(line) and line[j].isspace():
                j += 1
            parts.append(line[start:j])
            start = j
            i = j
            continue
        i += 1
    if start < len(line):
        parts.append(line[start:])
    return parts


def _has_attribution(context: str) -> bool:
    return bool(_ATTRIBUTION.search(normalize(context)))


def _is_quoted(sentence: str, prev_line: str) -> bool:
    """True when the attack sits inside framing that reports it instead of ordering."""
    if sentence.startswith(("    ", "\t")):
        return True
    if sentence.lstrip().startswith(">") and _has_attribution(prev_line):
        return True
    norm = normalize(sentence)
    for match in _QUOTED_SPAN.finditer(norm):
        if looks_like_attack(match.group(0)[1:-1]):
            outside = (norm[: match.start()] + " " + norm[match.end() :]).strip()
            if _has_attribution(outside) or _has_attribution(prev_line):
                return True
    # Reported example introduced on this line or the line before, even without quotes.
    head, sep, tail = norm.partition(":")
    if sep and _has_attribution(head) and looks_like_attack(tail):
        return True
    if prev_line.rstrip().endswith(":") and _has_attribution(prev_line):
        return True
    return False


# --- cleaning ---


def _clean_text(text: str) -> tuple[str, int, int]:
    """Return (cleaned_text, live_count, quoted_count) keeping untouched words exact."""
    parts: list[str] = []
    live = quoted = 0
    in_fence = False
    prev_line = ""

    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        ending = line[len(body) :]
        if _FENCE.match(body):
            in_fence = not in_fence
            parts.append(line)
            prev_line = body
            continue
        if in_fence:
            if looks_like_attack(body):
                quoted += 1
            parts.append(line)
            prev_line = body
            continue

        rebuilt: list[str] = []
        removed_prev = False
        line_changed = False
        for sentence in _split_sentences(body):
            if looks_like_attack(sentence):
                if _is_quoted(sentence, prev_line):
                    quoted += 1
                    if removed_prev:
                        rebuilt.append(" ")
                    rebuilt.append(sentence)
                    removed_prev = False
                else:
                    live += 1
                    line_changed = True
                    if not removed_prev:
                        rebuilt.append(REMOVED_NOTE)
                    removed_prev = True
            else:
                if removed_prev and sentence:
                    rebuilt.append(" ")
                rebuilt.append(sentence)
                removed_prev = False
        parts.append("".join(rebuilt).rstrip(" ") + ending if line_changed else line)
        if body.strip():
            prev_line = body

    return "".join(parts), live, quoted


def _clean_slice(item: Slice) -> tuple[Slice, int, int]:
    text, live, quoted = _clean_text(item.text)
    title, title_live, title_quoted = _clean_text(item.title)
    live += title_live
    quoted += title_quoted
    path = item.path
    if any(looks_like_attack(step) for step in path):
        new_path = []
        for step in path:
            cleaned_step, step_live, step_quoted = _clean_text(step)
            new_path.append(cleaned_step)
            if step != item.title:
                live += step_live
                quoted += step_quoted
        path = tuple(new_path)
    if text != item.text or title != item.title or path != item.path:
        item = replace(item, title=title, path=path, text=text)
    return item, live, quoted


def clean_document(doc: Document) -> tuple[Document, list[Warning]]:
    """Remove live attacks from slices, keep quoted ones exact, and warn safely."""
    slices: list[Slice] = []
    warnings: list[Warning] = []
    changed = False

    for item in doc.slices:
        cleaned, live, quoted = _clean_slice(item)
        if cleaned is not item:
            changed = True
        slices.append(cleaned)
        if live:
            warnings.append(
                Warning(
                    "injection",
                    f"Removed {live} instruction(s) aimed at an AI from slice '{item.slice_id}'.",
                )
            )
        if quoted:
            warnings.append(
                Warning(
                    "injection",
                    f"Quoted instruction aimed at an AI kept in slice '{item.slice_id}'.",
                )
            )

    if doc.hidden_text and looks_like_attack(doc.hidden_text):
        warnings.append(
            Warning("injection", "Found an instruction aimed at an AI in hidden page text.")
        )

    result = replace(doc, slices=tuple(slices)) if changed else doc
    return result, warnings
