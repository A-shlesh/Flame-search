"""Shape a page's slices so that the first one an agent opens can hold the answer.

    doc = tidy(doc)

Site headers move to hidden_text, a short page becomes one section, and tiny neighbours are joined.
A joined slice keeps the ID of its first part, so /open can rebuild it after a restart.
"""

from __future__ import annotations

from dataclasses import replace

from .extract import NOTICE, SLICE_CHARS, count_tokens
from .models import Document, Slice

SHORT_PAGE = 600  # tokens
TINY = 80  # tokens
HEADER_WORDS = 20  # more loose words than this may be content


def tidy(doc: Document) -> Document:
    headers = [item for item in doc.slices if _is_site_header(item, doc)]
    if len(headers) == len(doc.slices):
        headers = []
    slices = [item for item in doc.slices if item not in headers]
    if not doc.is_pdf:  # /open reads a PDF only in part, so it could not repeat the joining
        slices = _join_all(slices)
    hidden = "\n".join(filter(None, (doc.hidden_text, *(item.text for item in headers))))
    return replace(doc, slices=tuple(slices), hidden_text=hidden)


# --- site headers ---


def _is_site_header(item: Slice, doc: Document) -> bool:
    """True for a few loose words around the main content, such as "Shop" and "Sign in"."""
    before_content = item is doc.slices[0] and item.path in ((), (doc.title,))
    if item.kind != "section" or not (item.minor or before_content) or NOTICE.search(item.text):
        return False
    lines = item.text.splitlines()
    return len(item.text.split()) <= HEADER_WORDS and all(
        len(line.split()) <= 4 and not line.endswith((".", "!", "?", ":"))
        and not any(char.isdigit() for char in line.split()[0])
        for line in lines
    )


# --- joining ---


def _size(item: Slice) -> int:
    """Tokens of a slice with its own heading, which joining writes into the text."""
    return count_tokens("\n".join((*item.path[-1:], item.text)))


def _join_all(slices: list[Slice]) -> list[Slice]:
    main = [item for item in slices if not item.minor]
    if sum(map(_size, main)) < SHORT_PAGE:
        whole = [_join(main)] if main else []
        return whole + [item for item in slices if item.minor]
    groups: list[list[Slice]] = []
    for item in slices:
        if groups and _belong_together(groups[-1], item):
            groups[-1].append(item)
        else:
            groups.append([item])
    return [_join(group) for group in groups]


def _belong_together(group: list[Slice], item: Slice) -> bool:
    """True if a group or its neighbour is tiny and both stand under the same heading."""
    last = group[-1]
    if last.kind != "section" or item.kind != "section" or last.minor or item.minor:
        return False
    size = sum(map(_size, group))
    added = _size(item)
    if min(size, added) >= TINY or 4 * (size + added) > SLICE_CHARS:
        return False
    parent = last.path[:-1]
    return item.path[:-1] == parent or item.path == parent or item.path[:-1] == last.path


def _join(group: list[Slice]) -> Slice:
    """One slice with every part in page order, each under the headings it had."""
    first = group[0]
    if len(group) == 1:
        return first
    path = first.path
    while any(item.path[: len(path)] != path for item in group):
        path = path[:-1]
    lines: list[str] = []
    shown = path
    for item in group:
        same = 0
        while same < min(len(shown), len(item.path)) and shown[same] == item.path[same]:
            same += 1
        if len(path) < same == len(item.path) < len(shown):
            same -= 1  # back from a deeper heading, so name this one again
        lines.extend(item.path[same:])
        lines.append(item.text)
        shown = item.path
    names = list(dict.fromkeys(item.path[-1] if item.path else item.title for item in group))
    title = ", ".join(names[:3]) + ("…" if len(names) > 3 else "")
    if path and (path[-1] in names or len(names) > 3):
        title = path[-1]
    kind = first.kind if len({item.kind for item in group}) == 1 else "section"
    return replace(first, kind=kind, title=title[:200], path=path, text="\n".join(lines))
