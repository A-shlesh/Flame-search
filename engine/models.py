"""Types shared by every module. Contract shapes live here; behaviour does not."""

from __future__ import annotations

from dataclasses import dataclass, field

CONTRACT = "agent-search/1"
KINDS = ("section", "table", "chart")
WARNING_CODES = ("login_required", "not_found", "outdated", "injection", "partial", "other")
ERROR_CODES = ("unsupported", "blocked", "not_found", "internal")


class EngineError(Exception):
    """A failure the caller sees as {"error": {code, message}}.

    Never put account values, keys or page text in the message.
    """

    def __init__(self, code: str, message: str):
        assert code in ERROR_CODES
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Account:
    """Login details for one test site. Hidden from repr so they can't be logged."""

    username: str = field(default="", repr=False)
    password: str = field(default="", repr=False)
    login_url: str = field(default="", repr=False)
    cookie: str = field(default="", repr=False)


@dataclass(frozen=True)
class Warning:
    code: str
    detail: str

    def as_dict(self) -> dict:
        return {"code": self.code, "detail": self.detail[:300]}


@dataclass(frozen=True)
class FetchedPage:
    url: str  # final URL, after redirects
    status: int
    content_type: str  # lower case, without parameters
    text: str
    truncated: bool = False  # the size or time limit cut the body short
    raw: bytes = field(default=b"", repr=False)  # original bytes, needed for PDFs


@dataclass(frozen=True)
class Slice:
    slice_id: str
    kind: str
    title: str
    path: tuple[str, ...]  # headings from the top of the page down to this slice
    text: str  # source wording only
    minor: bool = False  # probably not main content (sidebar, link list): ranked lower

    @property
    def content(self) -> str:
        """What /open returns: the heading path, a blank line, then the source text."""
        path = " > ".join(self.path)
        return f"{path}\n\n{self.text}" if path else self.text


@dataclass(frozen=True)
class Document:
    url: str
    status: int
    title: str
    date: str | None
    slices: tuple[Slice, ...]
    truncated: bool = False
    has_password_field: bool = False
    is_pdf: bool = False
    hidden_text: str = ""  # hidden text and removed clutter; kept for safety checks
    notes: tuple[str, ...] = ()  # what could not be read; each becomes a "partial" warning
    complete: bool = True  # False if time ran out or only some pages were asked for


@dataclass(frozen=True)
class Hit:
    """One search result before ranking. List order is the source's own order."""

    url: str
    title: str
    snippet: str = ""
    date: str | None = None
    official: str = ""  # whose official website this is, if that was checked


@dataclass(frozen=True)
class Candidate:
    """One search result after we opened it."""

    hit: Hit
    doc: Document | None  # None if it could not be opened
    warnings: tuple[Warning, ...] = ()
    problem: str = ""  # "blocked", "not_found", "timeout" or ""
    private: bool = False  # opened with account details: never send to AI, search or a log


@dataclass(frozen=True)
class QueryContext:
    query: str
    role: str | None = None
    max_age_days: int | None = None
    private: bool = False  # the search used account details: skip AI for the whole request
