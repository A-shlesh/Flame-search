"""Whose official website is it? Answered by proof, never by what a site calls itself.

    is_government("isro.gov.in")                   # the ending is given out by the state only
    hits = await Owners(client).mark(query, hits)  # official websites as listed in Wikidata

A site named after something in the question, such as "fern.org" for Fern, is looked up: Wikidata must have
an entry of exactly that name whose "official website" is this site. Anyone can register "fern-docs.com".
"""

from __future__ import annotations

import asyncio
import re
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import replace
from urllib.parse import urlsplit

import httpx

from .models import Hit

# Endings only a government or treaty organisation can get, in any country: .gov, .gov.in, .go.jp, .gouv.fr
STATE = re.compile(
    r"(?:^|\.)(?:gov|mil|int|(?:gov|govt|gob|gub|gouv|go|gv|mil)\.[a-z]{2}"
    r"|nic\.in|gc\.ca|gouv\.qc\.ca|europa\.eu|admin\.ch|bund\.de|bundesregierung\.de|overheid\.nl|regeringen\.se)$"
)
SHARED = frozenset(  # anyone can have a page here, so the site's owner says nothing about the page
    "github.com github.io gitlab.com gitlab.io readthedocs.io blogspot.com wordpress.com medium.com substack.com "
    "vercel.app netlify.app pages.dev web.app herokuapp.com sites.google.com facebook.com x.com twitter.com "
    "instagram.com youtube.com linkedin.com".split()
)
SECOND = {"co", "com", "org", "net", "ac", "edu", "or", "ne"}  # in "example.co.in"
LOOKUP_S, WAIT_S, MOST = 3.0, 0.8, 4
SAME_NAME = 4  # entries of one name that are looked at, such as the language and the snake


def is_government(host: str) -> bool:
    return bool(STATE.search(host.lower()))


def site(host: str) -> str:
    """The part of a host that someone registered: "example.co.in" of "docs.example.co.in"."""
    labels = host.lower().split(".")
    size = 3 if len(labels) > 2 and len(labels[-1]) == 2 and labels[-2] in SECOND else 2
    return ".".join(labels[-size:])


def claims(query: str, hits: Sequence[Hit]) -> list[str]:
    """Names in the question that a result's host bears too, as they stand in the question."""
    words = re.findall(r"[^\W_][\w+#-]*", query)
    names = {re.sub(r"\W", "", word).lower(): word for word in words}
    names |= {re.sub(r"\W", "", a + b).lower(): f"{a} {b}" for a, b in zip(words, words[1:])}
    found = {}
    for hit in hits:
        host = (urlsplit(hit.url).hostname or "").lower()
        for label in host.split(".")[:-1]:
            for part in (label.replace("-", ""), *label.split("-")):
                name = names.get(part)
                if name and (len(part) > 2 or name.isupper()) and not is_government(host):
                    found.setdefault(name)
    return list(found)[:MOST]


class Owners:
    URL = "https://www.wikidata.org/w/api.php"

    def __init__(self, client: httpx.AsyncClient):
        self._client = client
        self._known: OrderedDict[str, frozenset[str]] = OrderedDict()
        self._asking: dict[str, asyncio.Task] = {}

    def prepare(self, query: str) -> None:
        """Start looking up the names in a question while the web search runs."""
        for name in list(dict.fromkeys(re.findall(r"(?<!^)\b[A-Z][\w+#-]+|\b[A-Z]{2,}\b", query)))[:MOST]:
            self._ask(name)

    def _ask(self, name: str) -> asyncio.Task:
        key = name.lower()
        if key not in self._asking:
            task = self._asking[key] = asyncio.create_task(self._sites(name))
            task.add_done_callback(lambda _: self._asking.pop(key, None))
        return self._asking[key]

    async def aclose(self) -> None:
        for task in list(self._asking.values()):
            task.cancel()

    async def mark(self, query: str, hits: Sequence[Hit]) -> list[Hit]:
        """The same results, with `official` set where the owner is known. Never raises."""
        names = claims(query, hits)
        asked = {name: self._ask(name) for name in names}
        if asked:
            await asyncio.wait(asked.values(), timeout=WAIT_S)  # a late reply is there for the next question
        owned = {name: task.result() for name, task in asked.items() if task.done() and not task.cancelled()}
        found = []
        for hit in hits:
            host = (urlsplit(hit.url).hostname or "").lower()
            owner = next((name for name, sites in owned.items() if any(f".{host}".endswith(f".{s}") for s in sites)), "")
            found.append(replace(hit, official=owner) if owner else hit)
        return found

    async def _sites(self, name: str) -> frozenset[str]:
        """The official websites of everything that has exactly this name."""
        key = name.lower()
        if key in self._known:
            return self._known[key]
        try:
            async with asyncio.timeout(LOOKUP_S):
                asked = {"action": "wbsearchentities", "search": name, "language": "en", "format": "json", "limit": 10}
                items = (await self._client.get(self.URL, params=asked)).json()["search"]
                ids = [item["id"] for item in items
                       if key in (item.get("label", "").lower(), item.get("match", {}).get("text", "").lower())][:SAME_NAME]
                # Only the websites: a whole entry can be over a megabyte.
                replies = await asyncio.gather(*(self._client.get(self.URL, params={
                    "action": "wbgetclaims", "entity": one, "property": "P856", "format": "json"}) for one in ids))
            hosts = {
                (urlsplit(claim["mainsnak"]["datavalue"]["value"]).hostname or "").removeprefix("www.")
                for reply in replies for claim in reply.json()["claims"].get("P856", [])
                if claim.get("rank") != "deprecated" and "datavalue" in claim["mainsnak"]
            }
        except (TimeoutError, httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            return frozenset()  # not kept: the next question may have more luck
        found = frozenset(h for h in hosts if "." in h and site(h) not in SHARED and h not in SHARED)
        if not found:
            return found
        self._known[key] = found
        if len(self._known) > 2000:
            self._known.popitem(last=False)
        return found
