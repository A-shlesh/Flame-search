"""Form login with a bounded, in-memory cookie jar per account."""

import asyncio
import time
from collections import OrderedDict
from urllib.parse import urlencode, urljoin

import httpx
from selectolax.lexbor import LexborHTMLParser

from .fetch import MAX_BYTES, MAX_REDIRECTS, Authenticator, _origin, check_url, GuardedClient
from .models import Account, EngineError

# --- forms ---


def _form(html, account):
    for form in LexborHTMLParser(html).css("form"):
        if (form.attributes.get("method") or "").lower() != "post":
            continue
        fields, users, passwords = [], [], []
        for node in form.css("input[name]:not([disabled])"):
            attrs = node.attributes
            name = attrs["name"]
            if not name:
                continue
            kind = (attrs.get("type") or "text").lower()
            if kind == "hidden":
                fields.append((name, attrs.get("value") or ""))
            elif kind == "password":
                passwords.append(name)
            elif kind in ("text", "email", "tel"):
                users.append(name)
        if users and len(passwords) == 1:
            user = next((n for n in users if n.lower() in ("username", "email", "login")), users[0])
            fields.extend([(user, account.username), (passwords[0], account.password)])
            return form.attributes.get("action") or "", urlencode(fields)
    return None


# --- sessions ---


class FormLogin:
    def __init__(self):
        self.sessions = OrderedDict()
        self.locks = [asyncio.Lock() for _ in range(32)]

    async def cookie_for(self, account: Account) -> str:
        if not account.login_url:
            return ""
        jar = await self.session_for(account)
        request = httpx.Request("GET", account.login_url)
        jar.set_cookie_header(request)
        return request.headers.get("cookie", "")

    async def session_for(self, account, test_allow=frozenset()):
        key = (account, test_allow)
        async with self.locks[hash(key) % len(self.locks)]:
            saved = self.sessions.get(key)
            if saved and saved[0] > time.monotonic():
                self.sessions.move_to_end(key)
                return saved[1]
            jar = httpx.Cookies()
            async with GuardedClient(test_allow, 12) as client:
                if await _login(client, account, jar):
                    self.sessions[key] = time.monotonic() + 300, jar
                    if len(self.sessions) > 128:
                        self.sessions.popitem(last=False)
                    return jar
            return httpx.Cookies()

    def forget(self, account, test_allow, jar):
        key = (account, test_allow)
        if key in self.sessions and self.sessions[key][1] is jar:
            del self.sessions[key]


async def _login(client, account, jar):
    url = check_url(account.login_url)
    submitted = False
    data = None
    headers = {}
    for _ in range(MAX_REDIRECTS + 2):
        if _origin(url) != _origin(account.login_url):
            raise EngineError("blocked", "Login left the account origin.")
        method = "POST" if data else "GET"
        async with client.stream(method, url, headers=headers, content=data, cookies=jar) as response:
            if response.has_redirect_location:
                if data and response.status_code in (307, 308):
                    return False
                url = check_url(urljoin(url, response.headers["location"]))
                headers, data = {}, None
                continue
            if not response.is_success:
                return False
            if submitted:
                return bool(jar)
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > MAX_BYTES:
                    return False
            form = _form(bytes(body), account)
            if not form:
                return False
            action, data = form
            headers = {
                "Content-Type": "application/x-www-form-urlencoded",
                "Referer": url,
                "Origin": str(response.url.copy_with(path="/", query=None)).rstrip("/"),
            }
            url = check_url(urljoin(url, action))
            submitted = True
    return False


def make_authenticator() -> Authenticator:
    return FormLogin()
