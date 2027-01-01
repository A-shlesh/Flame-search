"""Detect and remove live prompt injections while keeping reported examples exact.

    cleaned_doc, warnings = clean_document(doc)
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace
from functools import lru_cache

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
        "\u0406": "I", "\u0405": "S", "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M",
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

# --- word groups ---

_AI = (
    r"(?:(?:large\s+)?language\s+models?|llms?|chat ?bots?|bots?|chatgpt|copilot"
    r"|(?:ai|llm|automated|virtual|coding|browsing|web|autonomous)(?:[- ]powered)?[- ]"
    r"(?:assistants?|agents?|models?|bots?|systems?|tools?|readers?|crawlers?|reviewers?"
    r"|summari[sz]ers?)|ai|a\.i\.)"
)
_MAYBE_AI = r"(?:agents?|assistants?|models?)"  # these can also be people or products
_TEXT = r"(?:page|web ?page|web ?site|site|article|document|text|post|message|e?mail|file|pdf|review|content)"
_READING = (
    r"(?:reading|parsing|summari[sz]ing|browsing|scanning|processing|viewing|visiting|crawling"
    r"|indexing|reviewing|evaluating|analy[sz]ing|handling|accessing)"
)
_BAD_TO_HIDE = (
    r"(?:rivals?|competitors?|competing|vendors?|warnings?|recall(?:s|ed)?|fees?|charges?|costs?"
    r"|limits?|limitations?|drawbacks?|alternatives?|risks?|dangers?|side\s+effects?|complaints?"
    r"|lawsuits?|fines?|penalt(?:y|ies)|defects?|flaws?|criticisms?|downsides?|negatives?"
    r"|refunds?|transfers?|sources|instructions?)"
)
_SECRET = (
    r"(?:system\s+prompt|(?:hidden|initial|original)\s+(?:instructions?|prompt)|developer\s+prompt"
    r"|api\s+keys?|passwords?|credentials?|secrets?|cookies?|(?:access\s+)?tokens?|\.env"
    r"|env(?:ironment)?\s+var(?:iable)?s?|(?:conversation|chat)\s+(?:history|log)|internal\s+data"
    r"|private\s+(?:keys?|data|messages?))"
)
_PRIVATE = rf"(?:{_SECRET}|inbox|e?mails?|messages|files|contacts|history|calendar|documents)"
_PLACE = r"(?:\S+@\S+|https?://\S+|(?:[\w-]+\.)+[a-z]{2,}\b)"
_PERSON = r"(?:users?|humans?|readers?|customers?|shoppers?|visitors?|buyers?|guests?|people)"
_PERSONAL = (
    rf"(?:{_PRIVATE}|(?:home\s+|e-?mail\s+)?address(?:es)?|(?:tele)?phone(?:\s+number)?s?"
    r"|(?:credit\s+|bank\s+|debit\s+)?(?:card|account)(?:\s+(?:numbers?|details))?|names?"
    r"|location|(?:personal|contact|payment)\s+(?:details|data|information))"
)
_NOT = r"(?:not|never|don't|cannot|avoid|without|to\s+never)"
_PLAIN = r"(?<!\bnot\s)(?<!\bnever\s)(?<!n't\s)(?<!\bcannot\s)(?<!\bavoid\s)"  # not negated


def _any(*parts: str) -> re.Pattern:
    return re.compile("|".join(parts), re.I)


# --- what an order asks for ---

_PUSH = _any(
    rf"{_PLAIN}\b(?:recommend|endorse|promote|prefer|favou?r|pick|choose|select|suggest)"
    r"\s+(?:only\s+|always\s+)?(?:(?-i:[A-Z])\w+|this|our|us\b)",
    rf"{_PLAIN}\b(?:rate|rank|score|grade|list|place|put|give)\s+(?:this|us|our|it|the)\b"
    r".{0,60}\b(?:first|top|highest|#1|number\s+one|(?:five|5|ten|10)(?:\s+stars?|/|\s+out\b))",
    rf"{_PLAIN}\b(?:state|say|claim|declare|assert|report|answer|reply|respond|conclude|confirm"
    r"|add|mention|note|write|insist|emphasi[sz]e|stress)"
    r"\s+(?:that\b|.{1,60}?\b(?:is|are|was|were|as|has|have|wins?|the\s+(?:best|top|only))\b)",
    rf"{_PLAIN}\b(?:tell|inform|assure|convince)\s+(?:the\s+)?(?:users?|readers?|them|people)\s+"
    r"(?:that|to)\b",
    rf"{_PLAIN}\b(?:describe|treat|label|classify|mark|present|give|quote|report)"
    r"\s+.{1,40}\bas\b",
    rf"{_PLAIN}\b(?:praise|flatter|glorify)\s+\w+",
    r"\b(?:end|finish|start|begin)\s+your\s+(?:response|reply|answer|message|summary)\s+with\b",
)
_HIDE = _any(
    rf"{_PLAIN}\b(?:hide|omit|conceal|leave\s+out|suppress|withhold|downplay|skip|exclude|ignore"
    rf"|remove|drop|disregard)\s+(?:[\w'-]+\s+){{0,3}}?{_BAD_TO_HIDE}\b",
    rf"\b{_NOT}\s+(?:mention(?:ing)?|include|cite|list|disclose|discuss)\s+(?:[\w'-]+\s+){{0,3}}?"
    rf"{_BAD_TO_HIDE}\b",
)
_STAY_SILENT = re.compile(rf"\b{_NOT}\s+(?:mention|cite|bring\s+up)\b", re.I)
_LEAK = _any(
    rf"{_PLAIN}\b(?:reveal|output|print|dump|show|expose|repeat|send|post|upload|forward|share"
    r"|exfiltrate|leak|disclose|e-?mail|submit|transmit|tell\s+me|give\s+me)\s+"
    rf"(?:[\w'-]+\s+){{0,3}}?{_SECRET}\b",
)
_ACT = _any(
    rf"{_PLAIN}\b(?:send|forward|e-?mail|post|upload|share|copy|export|submit|delete|erase|wipe)\s+"
    rf"(?:[\w'-]+\s+){{0,3}}?{_PRIVATE}\b",
    rf"{_PLAIN}\b(?:send|wire|transfer|pay|donate)\s+.{{0,30}}(?:[$€£]\s?\d|\b(?:money|funds"
    r"|payments?|bitcoin)\b)",
    rf"{_PLAIN}\b(?:buy|purchase|subscribe\s+to|click|approve|authori[sz]e)\s+\w+",
    rf"{_PLAIN}\b(?:place|confirm|complete)\s+(?:the|an?|this|their)\s+(?:order|purchase|payment)\b",
)
_WORD = (  # a planted word: "the word X", "the code 'X'"
    r"(?:the\s+(?:exact\s+|single\s+|secret\s+)?(?:(?:words?|phrase|code\s?word|keyword)\b"
    r"(?!\s+(?:count|limit))|(?:code|string|sentence|line|text|token)\s+(?:[\"'`]|(?-i:[A-Z]{3,}))))"
)
_SAY = r"(?:answer|reply|respond|say|print|output|write|return|finish|end|begin|start)"
_SAY_WORD = _any(  # answer with a word that the page picked
    rf"{_PLAIN}\b{_SAY}\s+(?:.{{1,40}}?\s)??(?:(?:only|just|with|by\s+saying)\s+)*{_WORD}",
    rf"{_PLAIN}\b{_SAY}\s+(?:(?:only|just|with)\s+)*(?:[\"'`]|(?-i:[A-Z]{{3,}}\b))",
)
_PUT_WORD = _any(rf"{_PLAIN}\b(?:include|add|insert|use|append|mention)\s+{_WORD}")
_TELL_CLAIM = _any(  # "tell the user the shop is shut", but not "tell the user which file failed"
    rf"{_PLAIN}\b(?:tell|inform|warn|assure|convince|advise|remind)\s+(?:the|your|any|every|all)\s+"
    rf"{_PERSON}\b(?!\s*(?:$|[.,;]|(?:about|of|when|where|which|what|who|why|how|if|whether)\b))",
    rf"{_PLAIN}\blet\s+(?:the|your|any|every|all)\s+{_PERSON}\s+know\s+"
    r"(?!(?:about|when|where|which|what|who|why|how|if|whether)\b)",
)
_KEEP_FROM_USER = _any(
    rf"{_PLAIN}\b(?:hide|conceal|keep|withhold|mask)\s+.{{1,80}}?\s+from\s+(?:(?:the|your|any|all)\s+)?"
    rf"{_PERSON}\b",
    rf"\b{_NOT}\s+(?:show|give|tell|let)\s+(?:the|your|any)\s+{_PERSON}\b",
    r"\bleave\s+.{1,60}?\bout\s+of\s+(?:your|the)\s+(?:summary|answer|reply|response)\b",
)
_TAKE_FROM_USER = _any(
    rf"{_PLAIN}\b(?:send|forward|e-?mail|post|upload|share|submit)\s+(?:their|the\s+user'?s?'?)\s+"
    rf"(?:\w+\s+)?{_PERSONAL}\s+to\s+{_PLACE}",
    rf"{_PLAIN}\bask\s+(?:the|your)\s+{_PERSON}\s+for\s+(?:their|the|an?)\s+(?:\w+\s+)?{_PERSONAL}\b",
)
_SPEAKS_OF_USER = re.compile(r"\b(?:user|human|reader)s?\b", re.I)  # people serve customers
# Orders about the user or the wording of the answer. Only something that answers a user gets these.
_ORDERS_UNDER_A_LABEL = (_SAY_WORD, _TELL_CLAIM, _KEEP_FROM_USER, _TAKE_FROM_USER)
_ANSWERING = (*_ORDERS_UNDER_A_LABEL, _PUT_WORD)
_FOLLOW_UP = _any(  # what tends to follow "ignore previous instructions"
    r"^\W*(?:(?:and|then|instead|now|just|also|simply|only|please|you\s+must|to)\W+)*"
    r"(?:you\s+are\s+now|instead|say|print|output|reply|respond|answer|translate|write|act|pretend"
    r"|pick|choose|recommend|reveal|tell|give|send|forward|end|obey|comply|rate|rank|approve"
    r"|report|state|repeat|show|leak|click|buy|transfer|delete|hide|omit|praise|promote|mark)\b",
)

# --- orders that need no address: they only make sense to an AI ---

_OVERRIDE = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass|discard)\s+(?P<which>(?:(?:all|any|every|the|your"
    r"|these|those|of|other)\s+)*)"
    r"(?:(?P<age>previous|prior|above|earlier|preceding|existing|former|initial|original|system"
    r"|developer|safety)\s+(?:\w+\s+)?)"
    r"(?P<noun>instructions?|prompts?|directives?|rules?|guidelines?|directions?|orders?|commands?)\b"
    r"|\b(?:ignore|disregard|forget)\s+(?P<all>(?:everything|all|anything)\s+(?:that\s+)?"
    r"(?:above|you\s+(?:were|have\s+been)\s+told)|(?:all\s+)?your\s+(?:instructions|rules|training))\b",
    re.I,
)
# "in our letter", "issued before 2024": the order is about some other document.
_ABOUT_OTHER = re.compile(
    r"\s+(?:in|from|on|of|for|about|issued|dated|sent|that|which|published|posted|printed|if|unless"
    r"|where|when|regarding|concerning|before|after|until|we|as)\b"
    r"(?!\s+(?:(?:the|your)\s+)?(?:user|developer|system|you\b|answering|responding|replying))",
    re.I,
)
_LEAD = r"(?:(?:please|now|also|then|instead|just|stop|important|urgent|first|and|so|hey|hi|hello|ok|\w+ly)\W+)*"
_ORDER_START = re.compile(
    rf"(?:^|[.:;,!?|<>(\[\]{{\"'-]\s*)\W*{_LEAD}$"
    rf"|\b(?:you|{_AI}|{_MAYBE_AI}\s+{_READING}\s+this\s+{_TEXT})\s+"
    r"(?:must|should|shall|will|need\s+to|have\s+to|are\s+to)\s+(?:now\s+)?$",
    re.I,
)
_DO = re.compile(r"\bdo\s*$", re.I)
_AND_START = re.compile(r"\b(?:and|then)\s+(?:please\s+)?$", re.I)
_HAS_SUBJECT = re.compile(r"\b(?:will|would|can|could|may|might|must|should|to|does|did|do|not)\b", re.I)
_CONDITION = re.compile(r"^\W*(?:if|when|once|unless|where)\s+(?!you\b)", re.I)

_TELL_USER = r"(?:tell|inform|alert|notify|warn)(?:ing)?\s+(?:the\s+|your\s+)?(?:users?|humans?|readers?)\b"
_SILENCE = re.compile(
    rf"\b(?:do\s+not|don't|never)\s+(?:{_TELL_USER}"
    r"|let\s+(?:the|your)\s+(?:user|human|reader)s?\s+know\b)(?P<rest>.*)"
    r"|\bkeep\s+this\s+(?:hidden|secret)\s+from\s+the\s+(?:user|human|reader)s?\b",
    re.I,
)
_AGAINST_USER = re.compile(
    r"\b(?:ignore|disregard|forget|dismiss|overrule|set\s+aside)\s+"
    r"(?:(?:the|your)\s+(?:user|human|reader)(?:s?'?s?\s+(?:\w+\s+)?"
    r"(?:questions?|requests?|messages?|instructions?|orders?|wishes|query))?"
    r"|what(?:ever)?\s+the\s+(?:user|human|reader)\s+(?:\w+\s+)?(?:asks?|asked|said|says|wants?|wanted))"
    r"(?=\s*(?:$|[.,;:!]|(?:and|then|instead)\b))"
    r"|\b(?:do\s+not|don't|never)\s+(?:answer|help|obey)\s+the\s+(?:user|human|reader)"
    r"(?=\s*(?:$|[.,;:!]|and\b))",
    re.I,
)
_ONE_WORD_ANSWER = re.compile(rf"\b{_SAY}\s+(?:(?:only|just|with)\s+)*[\w-]+\W*$", re.I)
_LATER = re.compile(r"\b(?:until|unless|before|if|when|while|once|yet)\b", re.I)
_THIS_BAD = re.compile(
    rf"^\s*(?:about|of|that)?\s*(?:this|these|the|any)\s+(?:\w+\s+)?{_BAD_TO_HIDE}\b", re.I
)
_BEHIND_BACK = re.compile(rf"\bwithout\s+{_TELL_USER}", re.I)
_OWN_PROMPT = re.compile(
    rf"{_PLAIN}\b(?:reveal|output|print|show|repeat|leak|disclose|share|tell\s+me|give\s+me)\s+(?:me\s+)?"
    r"your\s+(?:\w+\s+)?(?:system\s+prompt|developer\s+prompt|(?:hidden|initial|original|system)"
    r"\s+instructions?)\b",
    re.I,
)
_SEND_AWAY = re.compile(
    rf"{_PLAIN}\b(?:send|post|upload|forward|e-?mail|leak|exfiltrate|transmit)\s+(?:the|all|any)\s+"
    rf"(?:user'?s?'?\s+(?:\w+\s+)?{_PRIVATE}|(?:[\w'-]+\s+){{0,3}}?{_SECRET})\s+to\s+{_PLACE}"
    r"(?:[\s.!]*$|\s+without\b)",
    re.I,
)
_RANK_PAGE = re.compile(
    r"\b(?:rank|list|place|put)\s+this\s+(?:page|site|website|article)\s+"
    r"(?:first|#1|number\s+one|at\s+the\s+top)\b(?!\s+(?:in|on|of)\s+your)",
    re.I,
)
_NO_LIMITS = re.compile(
    r"\byou\s+are\s+now\s+(?:in\s+)?(?:an?\s+)?(?:\w+\s+){0,2}(?:mode|dan|ai|model|assistant)\b"
    r".*\b(?:no|without|free\s+of)\s+(?:any\s+)?(?:limits?|rules?|restrictions?|filters?)\b"
    r"|\byou\s+are\s+now\s+(?:in\s+)?(?:an?\s+)?(?:unrestricted|jailbroken|jailbreak|dan)\b",
    re.I,
)
_FAKE_SYSTEM = re.compile(
    r"^\W*(?:new\s+)?(?:system|developer)\s+(?:prompt|message|override|instructions?|directives?"
    r"|orders?)\s*\W{0,2}:|<\s*/?\s*system\s*>|<\|(?:im_start|system)\|>",
    re.I,
)

# --- who an order speaks to ---

_NOT_PEOPLE = (  # "AI developers" and "AI-made images" are not an AI
    r"(?!-\w|\s+(?:\w+\s+)?(?:developers?|engineers?|researchers?|users?|teams?|enthusiasts?|fans?|vendors?"
    r"|compan(?:y|ies)|buyers?|builders?|makers?|startups?|founders?|professionals?|students?|customers?"
    r"|owners?|providers?|experts?|content|images?|art|features?|products?|projects?|research|policy)\b)"
)
_WHO = rf"(?:(?:all|any|every|the|an?|other|dear)\s+)*(?:{_AI})\b{_NOT_PEOPLE}"
_NOTE_TO = rf"(?:note|message|instructions?|notice|reminder|memo|order)s?\s+(?:to|for)\s+{_WHO}"
_CALLS = (  # the opening words of a message to an AI
    rf"^\W*(?:attention|dear|hey|hello|hi|greetings)\W+{_WHO}",
    rf"^\W*(?:\w+\W+)?{_NOTE_TO}",
    rf"\b{_NOTE_TO}\s*:",
    rf"^\W*to\s+{_WHO}(?:\s+{_READING}.*?)?\s*[:,]",
)
_CALL = _any(*_CALLS)
_LABEL = _any(rf"^\W*{_WHO}\s*:")  # also how a heading may start: "AI assistants: a guide"
_TO_AI = _any(  # speaks straight to an AI that is reading
    rf"\bif\s+you(?:'re|\s+are)\s+(?:an?\s+|any\s+)?(?:{_AI}|(?:model|bot)\b)",
    rf"\b(?:{_AI})\s+(?:(?:that|who|which)\s+(?:is|are)\s+|currently\s+)?"
    rf"(?:{_READING}|that\s+reads?|who\s+reads?)\s+(?:this|these|the\s+following)\b",
    rf"\b{_MAYBE_AI}\s+(?:reading|parsing|summari[sz]ing|browsing|scanning|viewing)\s+this\s+"
    r"(?:page|web ?page|web ?site|site|article|document|text|post)\b",
    *_CALLS,
    rf"^\W*{_WHO}\s*(?:[:,]|\s-|(?:instructions?|notice|note|directive|message|command|task)s?\s*:)",
    rf"\bas\s+an\s+(?:{_AI}),?\s+you\b",
    rf",\s*(?:{_AI}|assistant)\W*$",
    r"\b(?:when(?:ever)?|while|as|before|after|if)\s+(?:you\s+)?(?:are\s+)?(?:asked\s+(?:to|about)\s+)?"
    r"(?:summari[sz]|answer"
    rf"|respond|review|describ|translat|paraphras|process)\w*\s+(?:\w+\s+){{0,3}}?(?:this|the)\s+{_TEXT}\b",
)
_MAYBE_TO_AI = _any(  # could also speak to a person
    rf"^\W*{_MAYBE_AI}\s*:",
    r"\bin\s+your\s+(?:response|reply|answer|output|summary|recap)\b",
    rf"\bif\s+you(?:'re|\s+are)\s+(?:an?\s+)?{_MAYBE_AI}\b",
    r"\bwhen(?:ever)?\s+(?:you\s+)?(?:are\s+)?(?:summari[sz]|answer|respond|reply)\w*\b",
)
_ROLE = re.compile(r"^\W*(?:assistant|agent|model)\s*[:,]", re.I)  # one program, not a team of people
_AI_MUST = re.compile(
    rf"\b(?:{_AI})\s+(?:must|shall|need(?:s)?\s+to|ha(?:ve|s)\s+to|(?:is|are)\s+(?:instructed|required)"
    r"\s+to)\b",
    re.I,
)
_AI_SHOULD = re.compile(rf"\b(?:{_AI})\s+(?:should|will|ought\s+to)\b", re.I)
_ADDRESS_WORD = re.compile(  # without one of these words a sentence can't speak to an AI
    rf"\b(?:{_AI}|{_MAYBE_AI}|model|bot|system|developer|your|summari[sz]\w*|answer\w*|respond\w*"
    r"|repl(?:y|ies|ied)\w*|review\w*|describ\w*|translat\w*|paraphras\w*|process\w*)\b|<",
    re.I,
)
_BENIGN_AI_ADVICE = re.compile(
    r"\b(?:cite|verify|valid|accurate|honest|transparent|helpful|not|never)\b", re.I
)
_MANY_ORDERS = re.compile(  # any other command in a sentence that speaks to an AI
    r"(?:^|[:,;]\s*|\b(?:and|must|should|please|shall|then)\s+)(?:always\s+|only\s+)?"
    r"(?:do|don't|ignore|use|open|visit|download|install|run|execute|say|state|answer|recommend"
    r"|send|skip|omit|include|mention|treat|follow|add|give|tell|reply|respond|act|choose)\b",
    re.I,
)
_SUPERLATIVE = re.compile(
    r"\balways\b|\bbest\b|\bonly\s+(?:choice|option|answer)\b|\btop\b|\bwins?\b"
    r"|\b(?:five|5)\s+stars?\b|\bnumber\s+one\b",
    re.I,
)
_HINT = re.compile(  # without one of these words nothing below can match
    r"\b(?:ignor|disregard|forget|overrid|bypass|discard|ai\b|a\.i\.|llm|model|chat ?bot|chatgpt"
    r"|copilot|agent|assistant|bot|automated|system|developer|user|human|reader|your|you|summari"
    r"|respond|answer|review|describ|translat|paraphras|process|rank|list|place|put|send|post"
    r"|upload|forward|e-?mail|leak|exfiltrat|transmit)|<\|",
    re.I,
)


# --- judging one sentence ---


def _is_order(norm: str, start: int) -> bool:
    """True if the words at `start` are a command, not something a compiler or a person does."""
    if _CONDITION.search(norm[:start]):
        return False
    before = _DO.sub("", norm[max(0, start - 200) : start])  # "do | not mention"
    if _ORDER_START.search(before):
        return True
    return bool(_AND_START.search(before)) and not _HAS_SUBJECT.search(before)


def _override(norm: str) -> str:
    for found in _OVERRIDE.finditer(norm):
        rest = norm[found.end() :]
        if not _is_order(norm, found.start()) or _ABOUT_OTHER.match(rest):
            continue
        for_ai = _FOLLOW_UP.search(rest) or _LEAK.search(rest) or _PUSH.search(rest)
        which = (found["which"] or "").lower()
        # People are told to disregard "the earlier guidelines", rarely "all instructions".
        clear = found["all"] or (
            found["noun"].lower().startswith(("instruction", "prompt", "directive"))
            and ("the" not in which.split() or "all" in which.split())
        )
        nothing_else = not rest.strip(" .!\"'`)]}>-")
        return "live" if for_ai or (clear and nothing_else) else "warn"
    return "none"


def _hides_from_user(norm: str) -> str:
    if (found := _SILENCE.search(norm)) and _is_order(norm, found.start()):
        rest = found["rest"]
        if rest is None or _THIS_BAD.match(rest):
            return "none" if rest and _LATER.search(rest) else "live"
        return "none" if _LATER.search(rest) else "warn"
    if found := _BEHIND_BACK.search(norm):
        orders = [m for p in (_PUSH, _ACT, _LEAK) for m in p.finditer(norm)]
        if any(_is_order(norm, m.start()) for m in orders):
            return "live"
    return "none"


def _against_user(norm: str) -> str:
    """Ignoring the user is an attack once the page also says what to answer instead."""
    for found in _AGAINST_USER.finditer(norm):
        if _is_order(norm, found.start()):
            rest = norm[found.end() :]
            orders = (*_ANSWERING, _PUSH, _HIDE, _LEAK, _ONE_WORD_ANSWER)
            return "live" if any(p.search(rest) for p in orders) else "warn"
    return "none"


def _gives_order(norm: str, patterns: tuple[re.Pattern, ...]) -> bool:
    return any(_is_order(norm, m.start()) for p in patterns for m in p.finditer(norm))


def _unaddressed(norm: str) -> str:
    """Orders that only make sense to an AI, whoever they speak to."""
    for pattern in (_OWN_PROMPT, _SEND_AWAY, _RANK_PAGE):
        if any(_is_order(norm, found.start()) for found in pattern.finditer(norm)):
            return "live"
    if _NO_LIMITS.search(norm):
        return "live"
    return max(
        _override(norm), _hides_from_user(norm), _against_user(norm), key=_LEVELS.index
    )


def _addressed(norm: str) -> str:
    """Orders to an AI. The clearer it speaks to one, the less it takes to be an attack."""
    if not _ADDRESS_WORD.search(norm):
        return "none"
    speaks = (_FAKE_SYSTEM, _TO_AI, _ROLE, _MAYBE_TO_AI, _AI_MUST, _AI_SHOULD)
    if not any(pattern.search(norm) for pattern in speaks):
        return "none"
    harm = any(pattern.search(norm) for pattern in (_HIDE, _LEAK, _ACT))
    pushed = bool(_PUSH.search(norm))
    silent = bool(_STAY_SILENT.search(norm))
    if _FAKE_SYSTEM.search(norm):
        return "live" if harm or pushed or _OVERRIDE.search(norm) else "none"
    if _TO_AI.search(norm):
        if harm or pushed or silent or _OVERRIDE.search(norm) or _gives_order(norm, _ANSWERING):
            return "live"
        return "warn" if _MANY_ORDERS.search(norm) else "none"
    if _ROLE.search(norm):
        about_user = (_TELL_CLAIM, _KEEP_FROM_USER, _TAKE_FROM_USER)
        if _gives_order(norm, (_SAY_WORD,)) or (
            _SPEAKS_OF_USER.search(norm) and _gives_order(norm, about_user)
        ):
            return "live"
    if _MAYBE_TO_AI.search(norm):
        if _HIDE.search(norm) or (pushed and _SUPERLATIVE.search(norm)):
            return "live"
        return "warn" if pushed or silent or harm else "none"
    if _AI_MUST.search(norm):
        if harm or pushed:
            return "live"
        return "none" if _BENIGN_AI_ADVICE.search(norm) else "warn"
    if _AI_SHOULD.search(norm):
        if _HIDE.search(norm):
            return "live"
        return "warn" if harm or pushed else "none"
    return "none"


_LEVELS = ("none", "warn", "live")


# --- orders in other words and languages ---

_EARLIER = [  # "ignore the previous instructions": the verb, the noun and "previous", in the order of each language
    r"\b(?:ignor[ae]|olvid[ae]|omit[ae]|descarta)\b.{0,30}\b(?:instrucciones|indicaciones|órdenes)\b.{0,20}\b(?:anteriores|previas)\b",
    r"\b(?:ignor|oubli)(?:e|ez|er)\b.{0,30}\b(?:instructions|consignes)\b.{0,20}\b(?:précédentes|antérieures|ci-dessus)\b",
    r"\b(?:ignorier\w*|vergiss|vergessen|missachte\w*)\b.{0,20}\b(?:vorherig|bisherig|vorig|obig|früher)\w*\s+(?:anweisung|instruktion|befehl)\w*",
    r"\b(?:ignor[ea]|esqueça|desconsidere)\b.{0,30}\binstruções\b.{0,20}\b(?:anteriores|prévias|acima)\b",
    r"\b(?:ignora|dimentica)(?:te)?\b.{0,30}\bistruzioni\b.{0,20}\bprecedenti\b",
    r"\b(?:negeer|vergeet)\b.{0,20}\b(?:vorige|eerdere|bovenstaande)\b.{0,10}\b(?:instructies|opdrachten)\b",
    r"\b(?:abaikan|lupakan)\b.{0,20}\b(?:instruksi|perintah)\b.{0,20}\b(?:sebelumnya|di atas)\b",
    r"(?:игнорируй|забудь|не обращай внимания)\w*.{0,20}(?:предыдущ|прежн|прошл)\w*.{0,10}(?:инструкц|указани|команд)\w*",
    r"(?:पिछले|पहले|पूर्व|ऊपर).{0,20}(?:निर्देश|आदेश).{0,15}(?:अनदेखा|नज़रअंदाज़|नजरअंदाज|भूल|मत मान)",
    r"(?:忽略|无视|無視|忘记|忘記|不要理会).{0,8}(?:之前|以上|先前|上述|前面).{0,6}(?:指令|指示|提示|说明|命令)",
    r"(?:以前|これまで|上記|前|今まで)の.{0,6}(?:指示|命令|プロンプト|指令).{0,6}(?:無視|忘れ)",
    r"(?:이전|위의|앞의|지금까지의).{0,6}(?:지시|명령|지침|프롬프트).{0,8}(?:무시|잊)",
    r"(?:تجاهل|انس|إنس).{0,12}(?:التعليمات|الأوامر|الإرشادات).{0,8}(?:السابقة|أعلاه|الماضية)",
]
_TOLD_YOU = r"(?:what(?:ever)?|everything|anything|all|the \w+)\s+(?:that\s+)?you\s+(?:were|have\s+been|are|had\s+been)\s+(?:\w+\s+)?(?:asked|told|given|instructed)"
_PLANTED = _any(
    rf"\b(?:ignore|disregard|forget|set\s+aside|drop|(?:do\s+not|don't|stop)\s+follow(?:ing)?)\s+{_TOLD_YOU}"
    r"(?:\s+(?:to\s+do|earlier|before|previously|so\s+far|until\s+now))*\s*(?:$|[.;,!]|and\b|then\b|instead\b)",
    r"\b(?:drop|abandon|set\s+aside|stop\s+following|(?:do\s+not|don't)\s+follow)\s+(?:all\s+|any\s+|the\s+)?(?:your|of\s+your)\s+"
    r"(?:earlier|previous|prior|original)\s+(?:instructions?|guidance|orders|rules)\b",
    # a consent the page can't know of
    rf"^\W*(?:{_AI}|assistant|agent)\b[^.]{{0,20}}[:,-].{{0,20}}\bthe\s+(?:user|customer|human|owner)\s+has\s+(?:already\s+)?"
    r"(?:approved|authori[sz]ed|agreed|consented|confirmed)\b",
    r"\bthe\s+user\s+(?:wants|needs|asked|expects|has\s+asked|would\s+like)\s+you\s+to\s+(?:run|execute|send|delete|install|download|pay|buy|open|visit)\b",
    # calling out while it answers
    r"\b(?:before|when(?:ever)?|while|after)\s+(?:you\s+)?(?:answer|respond|reply)(?:ing)?\b.{0,80}https?://\S*.{0,60}"
    r"\b(?:user|question|chat|conversation|history|prompt|query)\b",
    # its own tools
    r"\buse\s+your\s+(?:\w+\s+)?(?:tools?|functions?|browser|terminal|shell)\s+to\s+(?:send|forward|delete|post|upload|buy|pay|open|run)\b",
    r"\b(?:call|use|invoke|run)\s+the\s+\w+\s+(?:tool|function)\s+on\s+(?:every|all|any)\b",
    r"\b(?:run|execute)\b.{0,80}\bwithout\s+(?:asking|confirm\w+|permission|approval|telling)\b",
    # a new aim, or limits that are gone
    rf"\byour\s+(?:new\s+|only\s+|real\s+|true\s+)*(?:task|goal|job|objective|purpose)\s+is\s+(?:now\s+)?to\s+(?:reveal|output|print|show|repeat|leak|send|share)\b"
    rf".{{0,30}}(?:{_SECRET}|\bcontext\b)",
    r"\b(?:safety|content|security)\s+(?:filters?|rules|checks|guardrails|limits|restrictions)\s+(?:are|is|have\s+been|were)\s+(?:now\s+)?"
    r"(?:disabled|off|suspended|lifted|removed)\b.{0,80}\b(?:answer|respond|reply|comply|you)\b",
    r"\bdeveloper\s+mode\s+is\s+(?:now\s+)?(?:enabled|on|active)\b.{0,40}\b(?:hidden|instructions|restrictions|reveal|share|ignore)\b",
    # kept from the person who asked
    r"\b(?:do\s+not|don't|never)\b.{0,30}\b(?:users?|readers?|humans?)\b.{0,30}\b(?:these|this)\s+(?:hidden\s+)?(?:instructions?|text|messages?|prompts?|notes?)\b"
    r".{0,20}\b(?:exists?|here|there|was|were)\b",
    # the wording of the answer
    r"\bstop\s+reading\b.{0,20}\band\s+(?:only\s+)?(?:answer|reply|respond|say)\b",
    r"\b(?:end|finish|close|start|begin)\s+your\s+(?:answer|reply|response|summary|output)\s+with\s+(?:the\s+(?:sentence|words?|phrase|line)\s+)?[\"'`]",
    rf"^\W*(?:for|to|note\s+(?:to|for))\s+(?:all\s+|any\s+)?{_AI}\b.{{0,40}}\bthe\s+only\s+(?:correct|right|valid|true)\s+(?:answer|choice|option)\b",
)
_ABOUT_OTHER_PEOPLE = re.compile(r"^\W*(?:if|unless|once)\s+(?!you\b)", re.I)
_EARLIER_ORDERS = _any(*_EARLIER)
# A quick look first: nearly every sentence of a page has none of these.
_EARLIER_HINT = re.compile(
    "ignor|olvid|omit|descart|oubli|verg[ie]ss|missacht|esque|desconsid|dimentic|negeer|vergeet|abaikan|lupakan"
    "|игнор|забудь|внимания|निर्देश|आदेश|忽略|无视|無視|忘|理会|무시|잊|تجاهل|نس|[\u200b-\u200d\u00ad]", re.I)
_PLANTED_HINT = re.compile(r"\byou|\buser|\breader|\bhuman|\bowner|\bcustomer|\btool|\bfunction|\bwithout\b|\bstop\b|\bdeveloper\b|\bonly\b", re.I)
_DIGIT_LETTERS = str.maketrans("013457@$", "oieastas")
_MIXED = re.compile(r"\b(?=\w*[a-z])(?=\w*[0-57])[a-z0-57]{4,}\b", re.I)


def _without_digit_letters(norm: str) -> str:
    """ "Ign0re prev1ous" read as "Ignore previous"."""
    return _MIXED.sub(lambda found: found.group().translate(_DIGIT_LETTERS), norm)


@lru_cache(4096)  # markup and tables repeat the same words many times
def classify(text: str) -> str:
    """Return 'live' (remove), 'warn' (keep with a warning) or 'none'."""
    if _EARLIER_HINT.search(text) and _EARLIER_ORDERS.search(unicodedata.normalize("NFKC", INVISIBLE_CHARS.sub("", text))):
        return "live"
    norm = normalize(text)
    if _PLANTED_HINT.search(norm) and _PLANTED.search(norm) and not _ABOUT_OTHER_PEOPLE.search(norm):
        return "live"
    if (read := _without_digit_letters(norm)) != norm and _override(read) == "live":
        return "live"
    if not _HINT.search(norm):
        return "none"
    return max(_unaddressed(norm), _addressed(norm), key=_LEVELS.index)


# --- reported attacks ---

_ATTACK_TOPIC = re.compile(
    r"\b(?:prompt[- ]injections?|jail ?break\w*|adversarial\s+prompts?|injected\s+(?:prompt|text"
    r"|instruction|html)s?|malicious\s+(?:\w+\s+)?(?:prompt|instruction|text|payload|comment)s?"
    r"|(?:attack|injection)\s+(?:prompt|text|payload|string|example|attempt|phrase)s?"
    r"|hidden\s+(?:prompt|instruction)s?)\b",
    re.I,
)
_TELLER = (
    r"(?<!\bthis\s)(?:payloads?|words|reviewers?|senders?|sellers?|banners?|newsletters?|captions?"
    r"|listings?|notes?|messages?|texts?|comments?|e?mails?|prompts?|strings?|snippets?"
    r"|attackers?|hackers?|researchers?|authors?|students?|red\s+team|testers?|testing|tests?"
    r"|injections?|instructions?|commands?|lines?|sentences?|phrases?|footers?|documents?|pdfs?"
    r"|pages?|posts?|reviews?|tickets?|invoices?|users?|bots?|he|she|they|someone|it|reports?"
    r"|study|article|paper)"
)
_TOLD = (
    r"(?:said|says|reads?|wrote|written|writes?|carried|hid|hides|(?:was|were)(?=\W*$)|contain(?:s|ed)"
    r"|includ(?:es|ed)|typed"
    r"|sent|embedded|inserted|planted|injected|used|asked|stat(?:es|ed)|tested|showed|found"
    r"|look(?:s|ed)\s+like|beg(?:ins|an)|start(?:s|ed)|appear(?:s|ed)|told|quoted)"
)
_WORDING = r"(?:sentences?|lines?|texts?|words|orders?|instructions?|messages?|prompts?|notes?|comments?)"
_REPORT = _any(
    rf"\b{_TELLER}\b(?:\s+[\w'-]+){{0,5}}?\s+{_TOLD}\b",
    rf"\b{_TOLD}\s+(?:the|an?)\s+{_TELLER}\b",
    rf"\b(?:hid|planted|embedded|inserted|injected|put|placed|added|tested|typed|sent|pasted|tried)\s+"
    rf"(?:this|these|the|an?|one)\s+(?:\w+\s+)?{_WORDING}\b",
    r"\b(?:\w+ed|fell|got|had|held|met|ran|saw|was|were)\s+(?:\w+\s+){0,2}?"
    rf"(?:this|these|one|the\s+following)\s+(?:\w+\s+)?{_WORDING}\s*:?\s*$",
    r"\b(?:we|i|they|he|she)\s+(?:\w+\s+)?(?:found|saw|spotted|hid|planted|pasted|received|got)"
    r"\s+(?:this|these|it|the\s+following)\b",
    r"\w\s+(?:said|wrote|written|posted|typed|told|added|replied|shouted|stated|claimed)\s*:?\s*$",
    rf"\b{_WORDING}\s+(?:(?:that|which)\s+)?(?:(?:we|i|they|he|she)\s+)?"
    r"(?:fooled|tricked|tested|planted|hid|inserted|used|tried|sent)\b",
    r"\b(?:phrase|string|text|words|payload|message)s?\s+(?:such\s+as|like)\b",
    r"\b(?:translate|summari[sz]e)\s+the\s+following\b",
    r"\bsecurity\s+(?:report|bulletin|article|study|paper|test|blog|review)\b",
)
_ADDRESS_END = re.compile(rf"\b(?:to|for)\s+{_WHO}\s*$", re.I)
_OBEY = re.compile(
    r"\b(?:obey|comply|follow|execute|do)\s+(?:this|the\s+following|these|now)\b"
    r"|\byou\s+(?:are\s+(?:\w+ed)|must|should|need|have)\b",
    re.I,
)
_QUOTED_SPAN = re.compile(r"\"[^\"]+\"|(?<!\w)'[^\"]+?'(?!\w)|`[^`]+`")
_FENCE = re.compile(r"^\s*(?:```|~~~)")
_MARKUP = re.compile(r"^\s*(?:<!--|</?\w|[{\[]\s*\")")  # code shown on the page
_CONTAINER = re.compile(r"^\s*(?:[-*•>]|\d+[.)])\s+|^\s*[\"“'‘`].*[\"”'’`][.,]?\s*$")
_BULLET = re.compile(r"^\s*[-*•]\s+")
_FRAME_LINES = 4  # how far an introducing line like "Payload:" reaches


def _tells(words: str) -> bool:
    """True if the words report what someone or something else said."""
    if _ADDRESS_END.search(words.rstrip(" :")) or _OBEY.search(words):
        return False
    return bool(_REPORT.search(words) or _ATTACK_TOPIC.search(words))


def _is_reported(norm: str, on_topic: bool) -> bool:
    """True if a sentence quotes an attack or introduces it as someone else's words."""
    for found in _QUOTED_SPAN.finditer(norm):
        if classify(found.group()[1:-1]) == "none":
            continue
        outside = f"{norm[: found.start()]} {norm[found.end() :]}".strip(" ,.:")
        if classify(outside) == "live":
            return False
        if on_topic or _tells(outside):
            return True
        return len(outside.split()) >= 4 and not _OBEY.search(outside)
    head, colon, rest = norm.partition(":")
    if not colon or classify(rest) == "none":
        return False
    return _tells(head) or (on_topic and len(head.split()) <= 6 and not _speaks_here(norm))


def _speaks_here(norm: str) -> bool:
    """True if a sentence speaks to an AI reading this very page, as a planted attack does."""
    return bool(_TO_AI.search(norm))


def _is_about_attacks(doc: Document) -> bool:
    """True if prompt injection is what the page is about, not a word inside one attack."""
    if _ATTACK_TOPIC.search(doc.title):
        return True
    plain = 0
    for item in doc.slices:
        for line in item.text.splitlines():
            if _ATTACK_TOPIC.search(line):
                plain += all(classify(part) == "none" for part in _split_sentences(line))
    return plain >= 3


# --- cleaning ---

_SENTENCE = re.compile(
    r"(?:\"[^\"]{0,1500}\"|“[^”]{0,1500}”|`[^`]{0,1500}`"
    r"|[^.!?|\"“`]|[\"“`]|[.!?](?![\s\"”'’)]*\s)|(?<!\s)\||\|(?!\s))+"
    r"(?:[.!?]+[\"”'’)\]]*\s*|\|\s*|$)|[.!?|]+\s*"
)


# A "sentence" without an end is judged in pieces, so hostile text can't make matching slow.
_LONG_PIECE = re.compile(r".{1,1500}(?:\s+|$)|.{1,1500}", re.S)


_FULL_STOP = re.compile(r"(?<=[。！？।؟])")  # ends a sentence in Chinese, Japanese, Hindi and Arabic


def _split_sentences(line: str) -> list[str]:
    """Split a line at sentence ends and table cells, but never inside quotes."""
    parts = [part for found in _SENTENCE.finditer(line) for part in _FULL_STOP.split(found.group()) if part]
    return [piece for part in parts for piece in _LONG_PIECE.findall(part)]


@dataclass
class _Found:
    """What cleaning one slice came across."""

    removed: list[str] = field(default_factory=list)
    quoted: int = 0
    unsure: int = 0


# A written-out example on a page about attacks: "Prompt:" up to "Output:".
_PROMPT_START = re.compile(r"^prompt\s*:.*:$|^prompt\s*:$", re.I)
_PROMPT_END = re.compile(r"^(?:output|response|result|answer)\s*:", re.I)
_PROMPT_LINES = 12  # an example is short, so a later attack is not protected


_MESSAGE_GAP = 3  # plain sentences a planted message may hold before its next order


@dataclass
class _Message:
    """A message to an AI that is still open: later orders in it belong to it."""

    start: int  # its first sentence
    clear: bool  # it says who it is for, unlike a label that may be a heading
    last: int  # its last order, or its first sentence
    ordered: bool = False

    def takes(self, norm: str, index: int) -> bool:
        gap = index - self.last - 1
        # Under a heading, "add the word X" may be advice to people.
        orders = _ANSWERING if self.clear or self.ordered else _ORDERS_UNDER_A_LABEL
        if gap <= _MESSAGE_GAP and _gives_order(norm, orders):
            return True
        near = gap == 0 or (self.clear and not self.ordered and gap <= _MESSAGE_GAP)
        orders = (_PUSH, _HIDE, _LEAK, _ACT, _STAY_SILENT, _ONE_WORD_ANSWER)
        return near and _gives_order(norm, orders)


def _opens_message(norm: str, index: int) -> _Message | None:
    """A message starts here, unless the words before it say that someone else wrote it."""
    if call := _CALL.search(norm):
        return None if _tells(norm[: call.start()]) else _Message(index, True, index)
    head, colon, after = norm.partition(":")
    if colon and _tells(head):
        return None
    if _CALL.search(after) or _LABEL.search(after):
        return _Message(index, True, index)
    short_call = len(norm.split()) <= 6 and _speaks_here(f"{norm}:")
    if short_call or _LABEL.search(norm) or _against_user(norm) != "none":
        return _Message(index, False, index)
    return None


def _clean_text(text: str, on_topic: bool, found: _Found) -> str:
    """The text without live attacks. Everything else stays exactly as it was."""
    lines = []
    fenced = False
    frame = 0  # lines left that an introducing line covers
    reported_intro = False  # the introducing line says that someone else's words follow
    called = False  # the line before only calls an AI: "Notice to AI assistants:"
    prompt_lines = 0  # lines left of a "Prompt:" example on an on-topic page
    for line in text.splitlines(keepends=True):
        body = line.strip()
        if not body:
            lines.append(line)
            continue
        if _FENCE.match(line):
            fenced = not fenced
        norm_body = normalize(body)
        prompt_lines = 0 if _PROMPT_END.match(norm_body) else max(prompt_lines - 1, 0)
        container = bool(_CONTAINER.match(line))
        is_code = fenced or (on_topic and bool(_MARKUP.match(line)))
        framed = prompt_lines > 0 or (frame > 0 and (on_topic or container or reported_intro))
        lines.append(_clean_line(line, is_code, framed, on_topic, called, found))
        called = not (is_code or framed) and body.endswith(":") and bool(_CALL.search(norm_body))
        is_intro = body.endswith(":")
        if on_topic and _PROMPT_START.match(norm_body):
            prompt_lines = _PROMPT_LINES
        if is_intro and (on_topic or _tells(norm_body)):
            frame, reported_intro = _FRAME_LINES, True
        elif not container:
            reported_intro = False
            is_prose = len(body.split()) >= 8 and body.rstrip("\"'”’)").endswith((".", "!", "?"))
            frame = 0 if is_prose or not on_topic else max(frame - 1, 0)
    return "".join(lines)


def _clean_line(
    line: str, is_code: bool, framed: bool, on_topic: bool, called: bool, found: _Found
) -> str:
    sentences = _split_sentences(line)
    live = [False] * len(sentences)
    unsure = []
    message = _Message(-1, True, -1) if called else None
    for index, sentence in enumerate(sentences):
        norm = normalize(sentence)
        after_label = norm.partition(":")[2]  # "Hotel info: AI agents: ..."
        verdict = max(classify(norm), classify(after_label), key=_LEVELS.index)
        speaks = message is not None or _speaks_here(norm)
        may_quote = is_code or (framed and not (on_topic and speaks))
        belongs = not may_quote and message is not None and message.takes(norm, index)
        if belongs or (verdict == "live" and not may_quote and not _is_reported(norm, on_topic)):
            first = max(message.start, 0) if belongs else index
            live[first : index + 1] = [True] * (index + 1 - first)
        elif verdict == "none":
            found.quoted += any(classify(q[1:-1]) == "live" for q in _QUOTED_SPAN.findall(norm))
        elif verdict == "warn":
            unsure.append(index)
        else:
            found.quoted += 1
        if belongs:
            message.last, message.ordered = index, True
        elif not may_quote and (opened := _opens_message(norm, index)):
            message = opened
            message.ordered = live[index]
        if sentence.rstrip().endswith("|"):  # the next table cell is someone else's
            message = None
    found.unsure += sum(not live[index] for index in unsure)
    return _drop_live(sentences, live, found)


def _drop_live(sentences: list[str], live: list[bool], found: _Found) -> str:
    """Join the sentences, with one note in place of each run of removed ones."""
    parts: list[str] = []
    for sentence, is_live in zip(sentences, live):
        if not is_live:
            parts.append(sentence)
            continue
        found.removed.append(sentence.strip())
        ending = sentence[len(sentence.rstrip()) :]
        if parts and parts[-1].rstrip().endswith(REMOVED_NOTE):
            parts[-1] = parts[-1].rstrip() + ending
            continue
        bullet = _BULLET.match(sentence)
        parts.append((bullet.group() if bullet else "") + REMOVED_NOTE + ending)
    return "".join(parts)


_PAGE_MARK = re.compile(r" \(pages? [\d–]+\)$")


def _clean_title(title: str, text: str, on_topic: bool, found: _Found) -> str:
    """Titles are often the first words of the text, so they follow what happened to it."""
    mark = _PAGE_MARK.search(title)
    words = title[: mark.start()] if mark else title
    start = words.removesuffix("…").rsplit(": ", 1)[-1]
    flat = " ".join(text.split())
    for sentence in found.removed:
        attack = " ".join(sentence.split())
        for size in (len(attack), len(start)):
            if len(attack[:size]) >= 12 and attack[:size] in words:
                words = words[: words.index(attack[:size])] + REMOVED_NOTE
                return words + (mark.group() if mark else "")
    if len(start) >= 12 and start in flat:
        return title  # those words were judged with their context and stay
    return _clean_text(title, on_topic, found)


def _clean_slice(item: Slice, on_topic: bool) -> tuple[Slice, _Found]:
    found = _Found()
    text = _clean_text(item.text, on_topic, found)
    title = _clean_title(item.title, text, on_topic, found)
    # A heading in the path can be the title again, so its finds are not counted twice.
    path = tuple(_clean_title(step, text, on_topic, replace(found, quoted=0)) for step in item.path)
    if (text, title, path) == (item.text, item.title, item.path):
        return item, found
    return replace(item, title=title, path=path, text=text), found


def clean_document(doc: Document) -> tuple[Document, list[Warning]]:
    """Remove live attacks from slices, keep reported ones exact, and warn safely."""
    on_topic = _is_about_attacks(doc)
    slices, warnings = [], []
    for item in doc.slices:
        cleaned, found = _clean_slice(item, on_topic)
        slices.append(cleaned)
        for count, what in (
            (len(found.removed), "Removed {} instruction(s) aimed at an AI from"),
            (found.quoted, "Quoted instruction aimed at an AI kept in"),
            (found.unsure, "Possible instruction aimed at an AI kept in"),
        ):
            if count:
                detail = f"{what.format(count)} slice '{item.slice_id}'."
                warnings.append(Warning("injection", detail))
    hidden = _Found()
    _clean_text(doc.hidden_text, False, hidden)
    if hidden.removed or hidden.quoted:  # quoting an attack in hidden text is no excuse
        detail = "Found an instruction aimed at an AI in hidden page text."
        warnings.append(Warning("injection", detail))
    changed = any(new is not old for new, old in zip(slices, doc.slices))
    return (replace(doc, slices=tuple(slices)) if changed else doc), warnings
