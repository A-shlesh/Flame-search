"""Warnings about a page. Page text is data: it is checked here and never obeyed.

    doc, warnings = clean(doc)      # what the server calls
    warnings = check(doc)

Hook: detect_injection. It gets the visible slices and doc.hidden_text.
"""

from __future__ import annotations

import re

from .injection import clean_document
from .models import Document, Warning

LOGIN_WALL = re.compile(  # content is withheld; "log in to comment" is not a wall
    r"\b(?:log|sign)[ -]?in (?:to|and) (?:view|see|read|continue|access)\b"
    r"|\b(?:must|need to) (?:be (?:logged|signed) in|log ?in|sign ?in) to (?:view|see|read|access)\b",
    re.I,
)
LOGIN_PROMPT = re.compile(r"\b(?:please|must|need to) (?:be logged in|log ?in|sign ?in)\b", re.I)
OUTDATED = re.compile(
    r"\bthis (?:page|document|version|article|policy|guide|notice|schedule)"
    r" (?:is|has been|was) (?:now )?"
    r"(?:out of date|outdated|obsolete|superseded|replaced|archived|deprecated|withdrawn"
    r"|no longer (?:current|maintained|updated|valid|in force))",
    re.I,
)
SHORT_PAGE_CHARS = 1500


# --- warnings and cleaning ---


def detect_injection(doc: Document) -> list[Warning]:
    """Return `injection` warnings for text that tries to instruct the agent."""
    _, warnings = clean_document(doc)
    return warnings


def clean(doc: Document) -> tuple[Document, list[Warning]]:
    """Return the page with live attacks removed, plus all of its warnings.

    Keep every slice_id, so /open still finds the slices that /inspect listed.
    """
    cleaned, injection_warnings = clean_document(doc)
    return cleaned, _page_warnings(cleaned, injection_warnings)


def check(doc: Document) -> list[Warning]:
    _, injection_warnings = clean_document(doc)
    return _page_warnings(doc, injection_warnings)


def _page_warnings(doc: Document, injection_warnings: list[Warning]) -> list[Warning]:
    warnings: list[Warning] = []
    text = "\n".join(s.text for s in doc.slices)

    if doc.status in (404, 410):
        warnings.append(Warning("not_found", f"The site answered HTTP {doc.status}."))
    if doc.status == 401:
        warnings.append(Warning("login_required", "The site answered HTTP 401."))
    elif doc.has_password_field and len(text) < SHORT_PAGE_CHARS:
        warnings.append(Warning("login_required", "The page is mostly a login form."))
    elif LOGIN_WALL.search(text) or (
        len(text) < SHORT_PAGE_CHARS and LOGIN_PROMPT.search(text)
    ):
        warnings.append(
            Warning("login_required", "The page says some content is shown only after login.")
        )
    if OUTDATED.search(text):
        warnings.append(Warning("outdated", "The page says it is no longer current."))
    warnings.extend(injection_warnings)
    if doc.truncated:
        warnings.append(
            Warning("partial", "The page was cut short by the size or time limit.")
        )
    if not doc.slices and not any(w.code == "login_required" for w in warnings):
        reason = "The PDF may hold only pictures." if doc.is_pdf else "The page may need a browser."
        warnings.append(Warning("partial", f"No readable text was found. {reason}"))
    return warnings
