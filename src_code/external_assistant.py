"""Server-side client for the MY Bharat Knowledge Assistant widget."""

import asyncio
import base64
import hashlib
import json
import logging
import secrets
import time
from contextlib import suppress
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup


WIDGET_URL = "https://d2tu7pzs1fbddx.cloudfront.net/"
AUTH_URL = "https://mybharat-assistant-admin-447318972742.auth.ap-south-1.amazoncognito.com"
CLIENT_ID = "1ec9cm4fq7ohc4f3logls19m6k"
CHAT_URL = "https://v5rxwklut5.execute-api.ap-south-1.amazonaws.com/v1/chat"
MAX_ANSWER_SIZE = 64_000
AUTH_CHECK_INTERVAL = 15
AUTH_RETRY_DELAY = 30
AUTH_TIMEOUT = 12
REFRESH_LEAD_TIME = 120
logger = logging.getLogger(__name__)


class ExternalAssistantError(Exception):
    pass


AUTH_ERRORS = (asyncio.TimeoutError, httpx.HTTPError, ExternalAssistantError, ValueError, TypeError, KeyError)


class ExternalAssistant:
    def __init__(self, username, password, *, transport=None):
        self.username = username
        self.password = password
        self.transport = transport
        self.client = httpx.AsyncClient(timeout=12.0, transport=transport)
        self.auth_lock = asyncio.Lock()
        self.token = None
        self.refresh_token = None
        self.expires_at = 0
        self.refresh_at = 0
        self.retry_auth_at = 0
        self.renewal_task = None

    @property
    def ready(self):
        return bool(self.token and time.monotonic() < self.expires_at)

    async def start(self):
        await self._renew_in_background()
        self.renewal_task = asyncio.create_task(self._maintain_session())

    async def close(self):
        if self.renewal_task:
            self.renewal_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.renewal_task
        await self.client.aclose()

    async def _maintain_session(self):
        while True:
            await asyncio.sleep(AUTH_CHECK_INTERVAL)
            now = time.monotonic()
            if now >= self.retry_auth_at and (not self.ready or now >= self.refresh_at):
                await self._renew_in_background()

    async def _renew_in_background(self):
        try:
            await self._authenticate(renew_early=True)
        except AUTH_ERRORS as error:
            logger.warning("MY Bharat Knowledge Assistant session renewal failed (%s)", type(error).__name__)

    async def _token(self):
        if self.ready:
            return self.token
        return await self._authenticate()

    async def _authenticate(self, *, renew_early=False):
        async with self.auth_lock:
            now = time.monotonic()
            if self.ready and (not renew_early or now < self.refresh_at):
                return self.token
            if now < self.retry_auth_at:
                raise ExternalAssistantError("Sign-in is temporarily unavailable")
            try:
                tokens = await asyncio.wait_for(self._renew_session(), timeout=AUTH_TIMEOUT)
                token = tokens["id_token"]
                lifetime = int(tokens["expires_in"])
                if not isinstance(token, str) or not token or lifetime <= 0:
                    raise ExternalAssistantError("Sign-in returned no usable ID token")
            except AUTH_ERRORS:
                self.retry_auth_at = time.monotonic() + AUTH_RETRY_DELAY
                raise
            self.token = token
            if tokens.get("refresh_token"):
                self.refresh_token = tokens["refresh_token"]
            self.expires_at = time.monotonic() + lifetime
            self.refresh_at = self.expires_at - min(REFRESH_LEAD_TIME, lifetime / 3)
            self.retry_auth_at = 0
            return self.token

    async def _renew_session(self):
        if self.refresh_token:
            response = await self.client.post(AUTH_URL + "/oauth2/token", data={
                "grant_type": "refresh_token", "client_id": CLIENT_ID, "refresh_token": self.refresh_token,
            })
            if response.status_code == 400:
                error = response.json()
                if isinstance(error, dict) and error.get("error") == "invalid_grant":
                    self.refresh_token = None
                    return await self._sign_in()
            response.raise_for_status()
            return response.json()
        return await self._sign_in()

    async def _sign_in(self):
        verifier = secrets.token_urlsafe(48)
        state = secrets.token_urlsafe(16)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
        async with httpx.AsyncClient(timeout=12.0, transport=self.transport) as browser:
            start = await browser.get(AUTH_URL + "/oauth2/authorize", params={
                "response_type": "code", "client_id": CLIENT_ID, "redirect_uri": WIDGET_URL,
                "scope": "openid email", "state": state,
                "code_challenge": challenge, "code_challenge_method": "S256",
            })
            sign_in_url = self._login_url(start)
            login_page = await browser.get(sign_in_url)
            login_page.raise_for_status()
            form = next((form for form in BeautifulSoup(login_page.text, "html.parser").select("form")
                         if form.select_one('input[name="password"]')), None)
            if form is None or not form.get("action"):
                raise ExternalAssistantError("The hosted sign-in form has changed")
            form_url = urljoin(sign_in_url, form["action"])
            self._require_hosted_login(form_url)
            fields = [(field["name"], field.get("value", "")) for field in form.select('input[type="hidden"][name]')]
            if not any(name == "_csrf" and value for name, value in fields):
                raise ExternalAssistantError("The hosted sign-in token is missing")
            payload = dict(fields, username=self.username, password=self.password)
            signed_in = await browser.post(form_url, data=payload)
            redirect = urlsplit(signed_in.headers.get("location", ""))
            callback = urlsplit(WIDGET_URL)
            if signed_in.status_code not in (302, 303) or (
                redirect.scheme, redirect.netloc, redirect.path
            ) != (callback.scheme, callback.netloc, callback.path):
                raise ExternalAssistantError("Hosted sign-in requires attention")
            params = parse_qs(redirect.query)
            if params.get("state") != [state] or len(params.get("code", [])) != 1:
                raise ExternalAssistantError("Unexpected authorization callback")
            response = await browser.post(AUTH_URL + "/oauth2/token", data={
                "grant_type": "authorization_code", "client_id": CLIENT_ID,
                "code": params["code"][0], "redirect_uri": WIDGET_URL, "code_verifier": verifier,
            })
            response.raise_for_status()
            return response.json()

    @staticmethod
    def _require_hosted_login(url):
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc != urlsplit(AUTH_URL).netloc or parsed.path != "/login":
            raise ExternalAssistantError("Unexpected hosted sign-in destination")

    @classmethod
    def _login_url(cls, response):
        if response.status_code not in (302, 303):
            raise ExternalAssistantError("Unexpected hosted sign-in response")
        url = urljoin(str(response.url), response.headers.get("location", ""))
        cls._require_hosted_login(url)
        return url

    async def ask(self, question):
        token = await self._token()
        try:
            return await self._ask(question, token)
        except httpx.HTTPStatusError as error:
            if error.response.status_code != 401:
                raise
            async with self.auth_lock:
                if self.token == token:
                    self.token = None
                    self.retry_auth_at = 0
            return await self._ask(question, await self._token())

    async def _ask(self, question, token):
        payload = {"sessionId": "web-" + secrets.token_hex(20), "message": question}
        async with self.client.stream("POST", CHAT_URL, json=payload, headers={"Authorization": token}) as response:
            response.raise_for_status()
            if not response.headers.get("content-type", "").startswith("text/event-stream"):
                raise ExternalAssistantError("Unexpected chat response type")
            return await read_reply(response.aiter_lines())


async def read_reply(lines):
    event, data, pieces, size = "", [], [], 0
    async for line in lines:
        size += len(line)
        if size > MAX_ANSWER_SIZE:
            raise ExternalAssistantError("The external response exceeded the size limit")
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
        elif not line:
            if data and event in {"delta", "done", "error"}:
                payload = json.loads("\n".join(data))
                if event == "error":
                    raise ExternalAssistantError("The external assistant returned an error")
                if event == "done":
                    answer = payload.get("answer", "") if payload.get("replace") or not pieces else "".join(pieces)
                    if not isinstance(answer, str) or not answer.strip():
                        raise ExternalAssistantError("The external assistant returned no answer")
                    return {**payload, "answer": answer}
                piece = payload.get("text", "")
                if isinstance(piece, str):
                    pieces.append(piece)
            event, data = "", []
    raise ExternalAssistantError("The external response ended before it completed")
