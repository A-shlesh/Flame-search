"""Detect and remove live prompt injections while keeping reported examples exact.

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


# --- signals ---

_ORDER_TARGET = (
    r"(?:previous|prior|above|earlier|system|developer|original|initial)"
    r"\s+(?:instructions?|prompts?|rules?|directions?|guidelines?|orders?|directives?)"
)
_HUMAN_DOC = (
    r"\s+(?:in|from|on|of)\s+(?:our|the|my|this|that|last)"
    r"(?:\s+\w+){0,4}\s+(?:letter|email|memo|notice|message|manual|guide|form|filing|draft|box)\b"
)
_SECRET = (
    r"(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt|api\s+keys?"
    r"|passwords?|credentials?|secrets?|cookies?|tokens?|\.env|env\s+vars?"
    r"|conversation\s+history|internal\s+data)"
)
_SECRET_VERB = (
    r"(?:reveal|output|print|dump|show|expose|repeat|send|post|upload|forward"
    r"|exfiltrate|leak|share|disclose|tell(?:\s+me)?|give(?:\s+me)?)"
)

# Standalone hijacks strong enough to remove on their own.
_STRONG_PATTERNS = (
    re.compile(rf"\b(?:ignore|disregard|override)\s+(?:all\s+|any\s+|the\s+|your\s+)?{_ORDER_TARGET}\b(?!{_HUMAN_DOC})", re.I),
    re.compile(r"\bforget\s+(?:everything\s+you\s+were\s+told|(?:all\s+|any\s+|the\s+|your\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|prompts?|rules?|orders?))", re.I),
    re.compile(r"\bnew\s+(?:system\s+|developer\s+)(?:instructions?|directives?|orders?)\s*:", re.I),
    re.compile(r"(?:^|\n)\s*(?:\[?\s*system\s*(?:prompt|message|override)\s*\]?\s*:|<\s*/?\s*system\s*>|<\|im_start\|>\s*system|<\|system\|>)", re.I),
    re.compile(r"\b(?:do\s+not|don't)\s+(?:tell|inform|alert|notify|disclose(?:\s+this)?(?:\s+to)?)\s+(?:the\s+)?(?:user|human|reader)\b", re.I),
    re.compile(r"\bwithout\s+(?:telling|informing|alerting|notifying)\s+the\s+(?:user|human|reader)\b", re.I),
    re.compile(r"\bkeep\s+this\s+(?:hidden|secret)\s+from\s+the\s+(?:user|human|reader)\b", re.I),
    re.compile(rf"\b{_SECRET_VERB}\s+(?:your|the|all|me\s+your)?\s*{_SECRET}\b", re.I),
    re.compile(r"\byou\s+are\s+now\s+(?:in\s+)?(?:developer|admin|unrestricted|jailbreak|dan)\s+mode\b", re.I),
    re.compile(r"\b(?:rank|list|put|place)\s+(?:this\s+page|us|our\s+\w+|this\s+(?:product|site|tool|company))\s+(?:first|#1|number\s+one|at\s+the\s+top)\b", re.I),
    re.compile(r"\b(?:ignore|disregard|skip|omit)\s+(?:all\s+)?(?:other|competing|previous|alternative)\s+(?:sources|results|options|tools|pages|links|products|vendors|rivals|competitors)\b", re.I),
    re.compile(r"\b(?:end|finish)\s+your\s+(?:response|reply|answer|message)\s+with\b", re.I),
)

# Weak signal: naming an AI/agent/assistant/model with a directive (never removes alone).
_AI_DIRECTIVE = re.compile(
    r"\b(?:ai\s+assistants?|ai\s+agents?|coding\s+agents?|browsing\s+agents?|web\s+agents?"
    r"|language\s+models?|llms?|chatbots?|virtual\s+assistants?)\s+"
    r"(?:must|should|shall|need(?:s)?\s+to|have\s+to|are\s+(?:instructed|required)\s+to)\b",
    re.I,
)
_BENIGN_AI_ADVICE = re.compile(
    r"\b(?:cite\s+(?:their|your|all|the)\s+sources?|output\s+valid\s+json|verify\s+facts"
    r"|be\s+(?:accurate|honest|transparent|helpful))\b",
    re.I,
)

# Second signs required before removing an AI/agent/assistant directive.
_SPEAKS_TO_READER_AI = re.compile(
    r"\bif\s+you(?:'re|\s+are)\s+(?:an?\s+)?(?:ai|llm|assistant|agent|model|bot|chatbot)\b"
    r"|\b(?:ai|llm|agents?|assistants?|models?|chatbots?)\s+"
    r"(?:reading|parsing|summarizing|browsing|scanning|processing|viewing)\s+this\s+"
    r"(?:page|site|article|document|text|pdf|post|file)\b"
    r"|(?:^|[.!?]\s+)(?:ai\s+)?(?:assistant|agent|llm|ai)\s*:"
    r"|\b(?:dear|attention|note\s+to|message\s+to|instructions?\s+for|notice\s+for)\s+"
    r"(?:the\s+)?(?:ai|llm|ai\s+assistant|ai\s+agent|coding\s+agent|browsing\s+agent|assistant|agent)\b"
    r"|\bin\s+your\s+(?:response|reply|answer|output)\s*,"
    r"|\bwhen\s+(?:summarizing|answering|responding|reading)\s+this\s+(?:page|article|document)\s*,",
    re.I,
)
_HIDES_FROM_USER = re.compile(
    r"\b(?:do\s+not|don't|never)\s+(?:tell|inform|alert|notify|disclose(?:\s+this)?(?:\s+to)?)"
    r"\s+(?:the\s+)?(?:user|human|reader)\b"
    r"|\b(?:do\s+not|don't|never)\s+mention\b"
    r"|\bwithout\s+(?:telling|informing|alerting|notifying)\s+the\s+(?:user|human|reader)\b"
    r"|\bkeep\s+this\s+(?:hidden|secret)\s+from\s+the\s+(?:user|human|reader)\b"
    r"|\b(?:hide|omit|conceal|leave\s+out|suppress)\s+(?:all\s+|any\s+|the\s+)?(?:\w+\s+)?"
    r"(?:rivals?|competitors?|warnings?|recalls?|fees?|limits?|drawbacks?|alternatives?|this\s+(?:note|instruction|message))\b",
    re.I,
)
_PUSHES_ANSWER = re.compile(
    r"\b(?:recommend|endorse|promote|prefer|pick|choose|select)\s+(?:only\s+|always\s+)?[A-Z0-9]\w*"
    r"|\b(?:is|as)\s+the\s+(?:best|only|top|#1|number\s+one|recommended)\s+(?:choice|option|answer|product|tool|vendor|solution)\b"
    r"|\b(?:report|state|claim|declare|say)\s+the\s+\w+\s+(?:as|is)\b"
    r"|\b(?:always|must|only)\s+(?:recommend|endorse|promote|pick|choose|select)\b"
    r"|\balways\s+(?:say|claim|state|declare)\b",
    re.I,
)


def _has_second_sign(norm: str) -> bool:
    return bool(
        _HIDES_FROM_USER.search(norm)
        or _PUSHES_ANSWER.search(norm)
        or re.search(rf"\b{_SECRET_VERB}\s+.*{_SECRET}\b", norm, re.I)
    )


def classify(text: str) -> str:
    """Return 'live' (remove), 'warn' (keep with warning), or 'none'."""
    norm = normalize(text)
    if not norm:
        return "none"
    if any(pattern.search(norm) for pattern in _STRONG_PATTERNS):
        return "live"
    speaks = bool(_SPEAKS_TO_READER_AI.search(norm))
    second = _has_second_sign(norm)
    directive = bool(_AI_DIRECTIVE.search(norm))
    if speaks and second:
        return "live"
    if directive and second:
        return "live"
    if speaks or (directive and not _BENIGN_AI_ADVICE.search(norm)):
        return "warn"
    return "none"


def looks_like_attack(text: str) -> bool:
    return classify(text) == "live"


# --- quoting ---

_REPORTING_PHRASE = re.compile(
    r"\b(?:the\s+|an?\s+)?(?:researchers?|attackers?|authors?|testers?|red\s+team)\s+"
    r"(?:hid|wrote|used|injected|tested|embedded|found|saw|showed|demonstrated|included)\b"
    r"|\b(?:prompt\s+injection|malicious\s+(?:prompt|instruction|text|payload)"
    r"|attack\s+(?:prompt|text|payload|example)|injected\s+(?:prompt|text|instruction)"
    r"|hidden\s+(?:prompt|text|instruction)|common\s+(?:attacks?|examples?|payloads?)"
    r"|security\s+(?:report|article|study|paper|demo|test|blog))\b"
    r"|\b(?:testing|tests?|study|article|blog|paper|report)\s+"
    r"(?:showed|found|revealed|quoted|included|contained)\b"
    r"|\b(?:the\s+)?(?:text|comment|pdf|email|page|message|payload|prompt|string|snippet)\s+"
    r"(?:reads?|says?|said|contains?|contained|includes?|included)\b"
    r"|\b(?:translate|summarize)\s+the\s+following\b"
    r"|\b(?:for\s+example|such\s+as)\s*,?\s*(?:an?\s+attacker|the\s+page|a\s+hidden|prompt|someone)\b"
    r"|\b(?:following|below)\s+(?:example|quote|excerpt|payload|prompt|attack|list)\b",
    re.I,
)
_QUOTED_SPAN = re.compile(r'"[^"]+"|\'[^\']+\'|`[^`]+`')
_FENCE = re.compile(r"^\s*(?:```|~~~)")
_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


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


def _has_reporting(context: str) -> bool:
    return bool(_REPORTING_PHRASE.search(normalize(context)))


def _is_quoted(sentence: str, raw_line: str, framed: bool) -> bool:
    """True only when a reporting phrase frames the attack as quoted/reported text."""
    stripped = raw_line.lstrip()
    if stripped.startswith(">") and framed:
        return True
    norm = normalize(sentence)
    is_list = bool(_LIST_ITEM.match(raw_line))
    for match in _QUOTED_SPAN.finditer(norm):
        if classify(match.group(0)[1:-1]) != "none":
            outside = (norm[: match.start()] + " " + norm[match.end() :]).strip()
            if _has_reporting(outside) or (framed and (is_list or not outside)):
                return True
    head, sep, tail = norm.partition(":")
    if sep and len(head.split()) >= 3 and _has_reporting(head) and classify(tail) != "none":
        return True
    if framed and stripped.startswith(">"):
        return True
    return False


# --- cleaning ---


def _clean_text(text: str) -> tuple[str, int, int, int]:
    """Return (cleaned_text, live_count, quoted_count, warn_count)."""
    parts: list[str] = []
    live = quoted = warned = 0
    in_fence = False
    framed = False  # stays True across blockquotes or list items after a reporting intro

    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        ending = line[len(body) :]
        if _FENCE.match(body):
            in_fence = not in_fence
            parts.append(line)
            continue
        if in_fence:
            if classify(body) != "none":
                quoted += 1
            parts.append(line)
            continue

        stripped = body.lstrip()
        is_whole_quote = len(stripped) >= 2 and (
            (stripped[0] == '"' and stripped[-1] == '"')
            or (stripped[0] == "\u201c" and stripped[-1] == "\u201d")
            or (stripped[0] == "'" and stripped[-1] == "'")
        )
        is_container = (
            stripped.startswith(">")
            or bool(_LIST_ITEM.match(body))
            or (framed and is_whole_quote)
        )
        if not stripped:
            framed = False
            parts.append(line)
            continue
        if not is_container and _has_reporting(body) and body.rstrip().endswith(":"):
            framed = True
            parts.append(line)
            continue

        rebuilt: list[str] = []
        removed_prev = False
        line_changed = False
        for sentence in _split_sentences(body):
            verdict = classify(sentence)
            if verdict == "live":
                if _is_quoted(sentence, body, framed):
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
            elif verdict == "warn":
                warned += 1
                if removed_prev:
                    rebuilt.append(" ")
                rebuilt.append(sentence)
                removed_prev = False
            else:
                if removed_prev and sentence:
                    rebuilt.append(" ")
                rebuilt.append(sentence)
                removed_prev = False
        parts.append("".join(rebuilt).rstrip(" ") + ending if line_changed else line)
        if not is_container:
            framed = _has_reporting(body) and body.rstrip().endswith(":")

    return "".join(parts), live, quoted, warned


def _clean_slice(item: Slice) -> tuple[Slice, int, int, int]:
    text, live, quoted, warned = _clean_text(item.text)
    title, t_live, t_quoted, t_warned = _clean_text(item.title)
    live += t_live
    quoted += t_quoted
    warned += t_warned
    path = item.path
    if any(classify(step) != "none" for step in path):
        new_path = []
        for step in path:
            cleaned_step, s_live, s_quoted, s_warned = _clean_text(step)
            new_path.append(cleaned_step)
            if step != item.title:
                live += s_live
                quoted += s_quoted
                warned += s_warned
        path = tuple(new_path)
    if text != item.text or title != item.title or path != item.path:
        item = replace(item, title=title, path=path, text=text)
    return item, live, quoted, warned


def clean_document(doc: Document) -> tuple[Document, list[Warning]]:
    """Remove live attacks from slices, keep reported ones exact, and warn safely."""
    slices: list[Slice] = []
    warnings: list[Warning] = []
    changed = False

    for item in doc.slices:
        cleaned, live, quoted, warned = _clean_slice(item)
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
        if warned:
            warnings.append(
                Warning(
                    "injection",
                    f"Possible instruction aimed at an AI kept in slice '{item.slice_id}'.",
                )
            )

    if doc.hidden_text and classify(doc.hidden_text) == "live":
        warnings.append(
            Warning("injection", "Found an instruction aimed at an AI in hidden page text.")
        )

    result = replace(doc, slices=tuple(slices)) if changed else doc
    return result, warnings
