import random
from itertools import permutations

import pytest

from conftest import Site
from engine.copycat import group_pages, shingles
from engine.models import Document, Slice


def words(seed):
    return [f"w{i}" for i in random.Random(seed).sample(range(100000), 100)]


def fingerprint(text):
    part = Slice("a", "section", "", (), text)
    return shingles(Document("", 200, "", None, (part,)))


def test_edits_case_punctuation_and_unrelated_pages():
    for seed in range(100):
        text = words(seed)
        edited = text.copy()
        edited[32:34] = ["different"]
        pages = {"a": fingerprint(" ".join(text)), "b": fingerprint(", ".join(edited).upper()),
                 "c": fingerprint(" ".join(words(seed + 100)))}
        assert group_pages(pages) == [["a", "b"], ["c"]]


def test_bridge_cannot_join_independent_endpoints():
    pages = {str(i): set(range(offset, offset + 100)) for i, offset in enumerate([0, 15, 30])}
    for order in permutations(pages):
        assert group_pages({url: pages[url] for url in order}) == [["0", "1"], ["2"]]


def test_local_pages_count_once_and_ignore_shared_navigation(call, site, monkeypatch):
    text = " ".join(words(1))
    nav = "<nav>" + " ".join(words(2)) + "</nav>"

    def serve(handler):
        path = handler.path
        if path == "/missing":
            return handler.reply("Missing", status=404)
        body = {"a": text, "b": text.upper(), "c": text + " new words",
                "d": " ".join(words(3)), "short": "One sentence."}[path[1:]]
        handler.reply(f"{nav}<main><p>{body}</p></main>{nav}")

    monkeypatch.setattr(Site, "do_GET", serve)
    urls = [site.url + "/" + name for name in ("a", "b", "c", "d", "short", "missing")]
    response = call.http.post("/copycat", json={"urls": urls + [urls[0] + "#section"]})
    assert response.status_code == 200
    assert response.json() == {"source_count": 2, "groups": [urls[:3], [urls[3]]],
                               "uncompared": urls[4:]}


@pytest.mark.parametrize("body", [{"urls": []}, {"urls": ["https://example.test"] * 13},
                                  {"urls": ["https://example.test"], "account": {}}])
def test_input_limits(call, body):
    assert call.http.post("/copycat", json=body).status_code >= 400


def test_sidebar_and_repeated_fragments_cannot_supply_evidence():
    sidebar = Slice("links", "list", "", (), " ".join(words(9)), minor=True)
    repeated = Slice("body", "section", "", (), "open the full page " * 100)
    doc = Document("", 200, "", None, (sidebar, repeated))
    assert len(shingles(doc)) < 12


def test_large_text_is_left_uncompared_instead_of_matching_only_the_intro():
    assert not fingerprint("word " * 41000)


def test_same_article_split_across_short_paragraphs():
    tokens = words(7)
    parts = tuple(Slice(str(i), "section", "", (), " ".join(tokens[i:i+3]))
                  for i in range(0, len(tokens), 3))
    assert shingles(Document("", 200, "", None, parts)) == fingerprint(" ".join(tokens))


@pytest.mark.parametrize("shared, expected", [(62, 2), (63, 1), (64, 1)])
def test_seventy_percent_boundary(shared, expected):
    pages = {"first": set(range(shared)), "second": set(range(90))}
    assert len(group_pages(pages)) == expected


@pytest.mark.parametrize("status", [206, 301, 304])
def test_incomplete_responses_are_uncompared(call, monkeypatch, status):
    async def load(url, account):
        part = Slice("a", "section", "", (), " ".join(words(1)))
        return Document(url, status, "", None, (part,)), ()

    monkeypatch.setattr(call.http.app.state, "load", load)
    url = "https://example.test/article"
    assert call.http.post("/copycat", json={"urls": [url]}).json() == {
        "source_count": 0, "groups": [], "uncompared": [url]}
