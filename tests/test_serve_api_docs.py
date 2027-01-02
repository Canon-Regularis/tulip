"""Tests for the ``/docs`` page and the security policy it is sent with."""

from __future__ import annotations

import base64
import hashlib
import re
from html.parser import HTMLParser
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin

import pytest

fastapi = pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from tulip.serve.settings import ServeSettings  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

_POLICY = "content-security-policy"

#: The policy of every page except ``/docs``, written out so that a change to it
#: has to be made here too.
_DEFAULT_POLICY = (
    "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
    "script-src 'self' 'unsafe-inline'; base-uri 'none'; form-action 'self'"
)

#: An npm file on jsDelivr at one exact version, such as ``.../name@1.2.3/file.js``.
_EXACT_VERSION = re.compile(r"https://cdn\.jsdelivr\.net/npm/[a-z-]+@\d+\.\d+\.\d+/[a-z.-]+")

#: A sha384 checksum: 48 bytes are 64 base64 characters, without padding.
_SHA384 = re.compile(r"sha384-[A-Za-z0-9+/]{64}")


class _Page(HTMLParser):
    """Collects what a page loads and the scripts written into it."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.scripts: list[dict[str, str | None]] = []
        self.styles: list[dict[str, str | None]] = []
        self.inline_scripts: list[str] = []
        self._in_inline_script = False
        self.feed(text)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "script" and "src" in attributes:
            self.scripts.append(attributes)
        elif tag == "script":
            self._in_inline_script = True
        elif tag == "link" and attributes.get("rel") == "stylesheet":
            self.styles.append(attributes)

    def handle_data(self, data: str) -> None:
        if self._in_inline_script:
            self.inline_scripts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_inline_script = False


def _directives(policy: str) -> dict[str, list[str]]:
    """Split a policy into ``{directive: sources}``."""
    parts = [directive.split() for directive in policy.split(";")]
    return {name: sources for name, *sources in parts}


def _client(artifact: Path, **settings: Any) -> TestClient:
    from tulip.serve.app import create_app

    return TestClient(create_app(artifact, settings=ServeSettings(**settings)))


@pytest.fixture(scope="module")
def client(trained_text_artifact: Path) -> TestClient:
    return _client(trained_text_artifact)


class TestThePageAndItsPolicy:
    def test_the_policy_allows_what_the_page_loads_and_nothing_else(
        self, client: TestClient
    ) -> None:
        response = client.get("/docs")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        page = _Page(response.text)
        (script,), (style,), (inline_script,) = page.scripts, page.styles, page.inline_scripts
        digest = hashlib.sha256(inline_script.encode("utf-8")).digest()

        assert _directives(response.headers[_POLICY]) == {
            "default-src": ["'none'"],
            "script-src": [script["src"], f"'sha256-{base64.b64encode(digest).decode()}'"],
            "style-src": [style["href"], "'unsafe-inline'"],
            # The icons in the style sheet are data: images.
            "img-src": ["'self'", "data:"],
            # The API description and "Try it out".
            "connect-src": ["'self'"],
            "base-uri": ["'none'"],
            "form-action": ["'self'"],
        }

    def test_outside_files_have_an_exact_version_and_a_checksum(self, client: TestClient) -> None:
        page = _Page(client.get("/docs").text)
        loaded = [(tag["src"], tag) for tag in page.scripts]
        loaded += [(tag["href"], tag) for tag in page.styles]
        for address, tag in loaded:
            assert _EXACT_VERSION.fullmatch(address or ""), address
            assert _SHA384.fullmatch(tag["integrity"] or ""), address
            # Without this the browser cannot check a file from another site.
            assert tag["crossorigin"] == "anonymous"

    def test_swagger_ui_does_not_contact_its_validator(self, client: TestClient) -> None:
        (script,) = _Page(client.get("/docs").text).inline_scripts
        assert "validatorUrl: null" in script

    def test_the_page_says_what_it_needs_when_swagger_ui_does_not_load(
        self, client: TestClient
    ) -> None:
        text = client.get("/docs").text
        assert "internet access" in text
        assert '<a href="openapi.json">' in text


class TestTheDescriptionItLoads:
    @pytest.mark.parametrize("prefix", ["", "/dialects"])
    def test_its_address_is_right_behind_a_path_prefix(
        self, trained_text_artifact: Path, prefix: str
    ) -> None:
        outer = fastapi.FastAPI(docs_url=None, openapi_url=None)
        outer.mount(prefix, _client(trained_text_artifact).app)
        client = TestClient(outer)
        (script,) = _Page(client.get(f"{prefix}/docs").text).inline_scripts
        match = re.search(r'url: "([^"]+)"', script)
        assert match

        address = urljoin(f"{prefix}/docs", match[1])
        assert address == f"{prefix}/openapi.json"
        assert "/predict/text" in client.get(address).json()["paths"]

    def test_it_does_not_list_the_page_itself(self, client: TestClient) -> None:
        assert "/docs" not in client.get("/openapi.json").json()["paths"]


class TestTheOtherPages:
    @pytest.mark.parametrize("path", ["/", "/health", "/openapi.json", "/no-such-page"])
    def test_keep_the_default_policy(self, client: TestClient, path: str) -> None:
        assert client.get(path).headers.get_list(_POLICY) == [_DEFAULT_POLICY]

    @pytest.mark.parametrize("path", ["/redoc", "/docs/oauth2-redirect"])
    def test_fastapis_own_pages_are_gone(self, client: TestClient, path: str) -> None:
        assert client.get(path).status_code == 404


class TestSettings:
    def test_docs_carries_one_policy_and_the_other_security_headers(
        self, trained_text_artifact: Path
    ) -> None:
        client = _client(trained_text_artifact, hsts=True)
        docs, health = client.get("/docs").headers, client.get("/health").headers
        assert len(docs.get_list(_POLICY)) == 1
        for name in (
            "x-content-type-options",
            "x-frame-options",
            "referrer-policy",
            "strict-transport-security",
        ):
            assert docs[name] == health[name]

    def test_docs_sends_no_policy_when_security_headers_are_off(
        self, trained_text_artifact: Path
    ) -> None:
        response = _client(trained_text_artifact, security_headers=False).get("/docs")
        assert response.status_code == 200
        assert _POLICY not in response.headers

    @pytest.mark.parametrize("path", ["/docs", "/openapi.json"])
    def test_an_api_token_covers_it(self, trained_text_artifact: Path, path: str) -> None:
        client = _client(trained_text_artifact, api_token="secret")
        assert client.get(path).status_code == 401
        allowed = client.get(path, headers={"Authorization": "Bearer secret"})
        assert allowed.status_code == 200
