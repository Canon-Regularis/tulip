"""Tests for the serving guards (auth, rate limit, concurrency, body size, headers)."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import pytest

fastapi = pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from tulip.serve._guards import (  # noqa: E402
    BodySizeLimitMiddleware,
    ConcurrencyLimitMiddleware,
)
from tulip.serve.settings import MAX_TEXT_CHARS_CEILING, ServeSettings  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

_TEXT = "Hej, baca się pyto, kaj się owce pasą na holi."


def _client(artifact: Path, **settings: Any) -> TestClient:
    from tulip.serve.app import create_app

    return TestClient(create_app(artifact, settings=ServeSettings(**settings)))


class TestSecurityHeaders:
    def test_present_by_default(self, trained_text_artifact: Path) -> None:
        response = _client(trained_text_artifact).get("/health")
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert "content-security-policy" in response.headers

    def test_can_be_disabled(self, trained_text_artifact: Path) -> None:
        response = _client(trained_text_artifact, security_headers=False).get("/health")
        assert "x-content-type-options" not in response.headers


class TestAuth:
    def test_rejects_without_token(self, trained_text_artifact: Path) -> None:
        response = _client(trained_text_artifact, api_token="secret").post(
            "/predict/text", json={"text": _TEXT}
        )
        assert response.status_code == 401

    def test_accepts_valid_token(self, trained_text_artifact: Path) -> None:
        response = _client(trained_text_artifact, api_token="secret").post(
            "/predict/text", json={"text": _TEXT}, headers={"Authorization": "Bearer secret"}
        )
        assert response.status_code == 200

    def test_health_is_exempt(self, trained_text_artifact: Path) -> None:
        response = _client(trained_text_artifact, api_token="secret").get("/health")
        assert response.status_code == 200


class TestBodySizeLimit:
    def test_oversized_content_length_is_413(self, trained_text_artifact: Path) -> None:
        response = _client(trained_text_artifact, max_body_bytes=10).post(
            "/predict/text",
            json={"text": _TEXT},  # body is well over 10 bytes
        )
        assert response.status_code == 413

    def test_within_limit_passes(self, trained_text_artifact: Path) -> None:
        response = _client(trained_text_artifact, max_body_bytes=10_000).post(
            "/predict/text", json={"text": _TEXT}
        )
        assert response.status_code == 200


def _post_text(client: TestClient, text: str) -> Any:
    return client.post("/predict/text", json={"text": text})


def _post_batch(client: TestClient, text: str) -> Any:
    """Send ``text`` last in a batch whose other texts are fine."""
    return client.post("/predict/text/batch", json={"texts": [_TEXT, _TEXT, text]})


@pytest.mark.parametrize("post", [_post_text, _post_batch])
class TestTextLengthLimit:
    """A text over the cap never reaches the classifier, on either text endpoint."""

    @pytest.fixture
    def classifier_must_not_run(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from tulip.pipeline import DialectClassifier

        def _fail(self: object, raw: object) -> object:
            pytest.fail("the classifier ran on a request that should have been rejected")

        monkeypatch.setattr(DialectClassifier, "predict", _fail)
        monkeypatch.setattr(DialectClassifier, "predict_batch", _fail)

    @pytest.mark.usefixtures("classifier_must_not_run")
    def test_over_the_default_cap_is_a_400(self, trained_text_artifact: Path, post: Any) -> None:
        response = post(_client(trained_text_artifact), "x" * 10_001)
        assert response.status_code == 400
        assert "longer than 10000 characters" in response.json()["detail"]

    @pytest.mark.usefixtures("classifier_must_not_run")
    def test_over_a_configured_cap_is_a_400_naming_the_field(
        self, trained_text_artifact: Path, post: Any
    ) -> None:
        response = post(_client(trained_text_artifact, max_text_chars=60), "x" * 61)
        field = "text" if post is _post_text else "texts[2]"
        assert response.status_code == 400
        assert response.json()["detail"] == (
            f"{field} is longer than 60 characters (configured limit)"
        )

    @pytest.mark.usefixtures("classifier_must_not_run")
    def test_over_the_ceiling_is_a_422_without_the_text(
        self, trained_text_artifact: Path, post: Any
    ) -> None:
        client = _client(trained_text_artifact, max_text_chars=MAX_TEXT_CHARS_CEILING)
        response = post(client, "x" * (MAX_TEXT_CHARS_CEILING + 1))
        assert response.status_code == 422
        assert response.json()["detail"][0]["type"] == "string_too_long"
        assert "xxx" not in response.text

    def test_a_text_at_the_cap_passes(self, trained_text_artifact: Path, post: Any) -> None:
        """The cap counts characters: these are 60 characters but 120 bytes."""
        response = post(_client(trained_text_artifact, max_text_chars=60), "ż" * 60)
        assert response.status_code == 200


class TestCors:
    def test_allowed_origin_is_reflected(self, trained_text_artifact: Path) -> None:
        response = _client(trained_text_artifact, cors_allow_origins=("http://a.test",)).get(
            "/health", headers={"Origin": "http://a.test"}
        )
        assert response.headers.get("access-control-allow-origin") == "http://a.test"


class TestRateLimit:
    def test_second_request_is_throttled(self, trained_text_artifact: Path) -> None:
        client = _client(trained_text_artifact, rate_limit_per_minute=1)
        assert client.get("/health").status_code == 200
        assert client.get("/health").status_code == 429  # bucket empty within the minute


class TestRateLimitBehindProxy:
    """The proxy setup in ``docs/guide/serving.md``, through uvicorn's own header handling."""

    PROXY = "10.0.0.5"

    @staticmethod
    def _statuses(
        artifact: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        trusted: str | None,
        peer: str,
        forwarded: list[str],
    ) -> list[int]:
        """Send one request per ``X-Forwarded-For`` value from ``peer``, at one per minute."""
        uvicorn = pytest.importorskip("uvicorn")
        from tulip.serve.app import create_app

        if trusted is None:
            monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
        else:
            monkeypatch.setenv("FORWARDED_ALLOW_IPS", trusted)
        app = create_app(artifact, settings=ServeSettings(rate_limit_per_minute=1))
        config = uvicorn.Config(app, log_config=None)
        config.load()
        client = TestClient(config.loaded_app, client=(peer, 50000))
        return [
            client.get("/health", headers={"X-Forwarded-For": value}).status_code
            for value in forwarded
        ]

    @pytest.mark.parametrize("trusted", [PROXY, "10.0.0.0/24", f"192.0.2.1, {PROXY}"])
    def test_clients_of_a_trusted_proxy_get_separate_limits(
        self, trained_text_artifact: Path, monkeypatch: pytest.MonkeyPatch, trusted: str
    ) -> None:
        statuses = self._statuses(
            trained_text_artifact,
            monkeypatch,
            trusted=trusted,
            peer=self.PROXY,
            forwarded=["198.51.100.1", "198.51.100.2", "198.51.100.1"],
        )
        assert statuses == [200, 200, 429]

    def test_an_untrusted_peer_cannot_spoof_the_header(
        self, trained_text_artifact: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        statuses = self._statuses(
            trained_text_artifact,
            monkeypatch,
            trusted=self.PROXY,
            peer="198.51.100.9",
            forwarded=["198.51.100.1", "198.51.100.2"],
        )
        assert statuses == [200, 429]

    def test_clients_share_one_limit_when_the_proxy_is_not_trusted(
        self, trained_text_artifact: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        statuses = self._statuses(
            trained_text_artifact,
            monkeypatch,
            trusted=None,
            peer=self.PROXY,
            forwarded=["198.51.100.1", "198.51.100.2"],
        )
        assert statuses == [200, 429]

    @pytest.mark.parametrize(
        ("trusted", "expected"),
        [
            pytest.param(PROXY, [200, 429], id="address-holds"),
            # Why the guide says to avoid `*`. If this row fails because uvicorn
            # changed, update the warning in the guide.
            pytest.param("*", [200, 200], id="star-is-spoofable"),
        ],
    )
    def test_a_forged_address_ahead_of_the_real_one(
        self,
        trained_text_artifact: Path,
        monkeypatch: pytest.MonkeyPatch,
        trusted: str,
        expected: list[int],
    ) -> None:
        """One client forges the header, and the proxy adds the real address after it."""
        statuses = self._statuses(
            trained_text_artifact,
            monkeypatch,
            trusted=trusted,
            peer=self.PROXY,
            forwarded=["203.0.113.1, 198.51.100.1", "203.0.113.2, 198.51.100.1"],
        )
        assert statuses == expected


class TestObservabilityStillCountsRejects:
    def test_a_rejected_request_is_metered(self, trained_text_artifact: Path) -> None:
        client = _client(trained_text_artifact, api_token="secret")
        client.post("/predict/text", json={"text": _TEXT})  # 401, inner to observability
        metrics = client.get("/metrics").text
        assert 'status="401"' in metrics  # the reject was counted


class TestModelIdentityHeaders:
    def test_version_and_digest_headers_when_provided(self, trained_text_artifact: Path) -> None:
        from tulip.serve.app import create_app

        client = TestClient(
            create_app(trained_text_artifact, model_version="3", model_digest="abc123")
        )
        response = client.post("/predict/text", json={"text": _TEXT})
        assert response.headers["x-model-version"] == "3"
        assert response.headers["x-model-digest"] == "abc123"


# ----------------------------- ASGI-level unit tests -----------------------------


async def _drive(middleware: Any, scope: dict[str, Any], body: bytes = b"") -> list[dict[str, Any]]:
    """Drive an ASGI middleware once and return the messages it sent."""
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    await middleware(scope, receive, send)
    return sent


async def _ok_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
    await receive()  # read the body (this is what triggers body-size counting)
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


def _status(sent: list[dict[str, Any]]) -> int:
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


def test_concurrency_rejects_when_full() -> None:
    middleware = ConcurrencyLimitMiddleware(_ok_app, max_concurrency=1)
    middleware._in_flight = 1  # simulate one request already in flight
    sent = asyncio.run(_drive(middleware, {"type": "http", "path": "/x"}))
    assert _status(sent) == 503


def test_streamed_body_over_limit_is_413() -> None:
    # No Content-Length header: the guard must still stop an oversized stream.
    middleware = BodySizeLimitMiddleware(_ok_app, max_bytes=4)
    sent = asyncio.run(_drive(middleware, {"type": "http", "headers": []}, body=b"0123456789"))
    assert _status(sent) == 413
