"""Environment-driven configuration for the serving guards.

The HTTP service is safe to bind to loopback out of the box, but before it faces
a network it needs the usual guards: authentication, rate limiting, a
concurrency cap, a request-body ceiling, batch and text-length caps, CORS, and
security headers. Those are operational choices, not part of an experiment, so
they are read from ``TULIP_SERVE_*`` environment variables into this frozen
:class:`ServeSettings` rather than bolted onto the frozen
:class:`~tulip.config.schemas.ExperimentConfig`.

Defaults are chosen so the box is *safe by default without breaking loopback
use*: the body-size, batch and text-length caps and security headers are on;
auth, rate limiting, concurrency limiting, and CORS are opt-in (a token/limit
must be set to enable them). No heavy import lives here, so ``import
tulip.serve`` never requires FastAPI just to read settings.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tulip.core.exceptions import ConfigurationError

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["ENV_PREFIX", "ServeSettings"]

#: Prefix for every environment variable this reads (``TULIP_SERVE_API_TOKEN`` …).
ENV_PREFIX = "TULIP_SERVE_"

#: Default request-body ceiling (32 MiB): comfortably above any real audio clip,
#: far below what a memory-exhaustion upload would need.
_DEFAULT_MAX_BODY_BYTES = 32 * 1024 * 1024

#: Hard ceiling on the per-call batch size, enforced at the request-schema level
#: so an oversized list is rejected before the handler runs. The configurable
#: ``max_batch`` cannot exceed it, so the schema cap and the configured limit
#: never drift. This is the single source of truth for both.
MAX_BATCH_CEILING = 512

#: Default per-call batch cap (matches the historical hard-coded value).
_DEFAULT_MAX_BATCH = MAX_BATCH_CEILING

#: Hard ceiling on the length of one text, in characters. Like
#: :data:`MAX_BATCH_CEILING` it is enforced by the request schema, and the
#: configurable ``max_text_chars`` cannot exceed it. Feature extraction needs
#: memory in proportion to the text: the default character n-grams peak at about
#: 20 MB for a text of this length, and would need gigabytes for one that filled
#: the request body.
MAX_TEXT_CHARS_CEILING = 100_000

#: Default length cap for one text: several pages, well above a typical utterance
#: or paragraph.
_DEFAULT_MAX_TEXT_CHARS = 10_000

#: Paths exempt from authentication so liveness and scraping never need a token.
_AUTH_EXEMPT_PATHS = ("/health", "/metrics")

_TRUTHY = frozenset({"1", "true", "yes", "on"})


class ServeSettings(BaseModel):
    """Guard configuration for :func:`tulip.serve.app.create_app`.

    Attributes:
        api_token: Bearer token required on every request (except
            :attr:`auth_exempt_paths`) when set; ``None`` disables auth.
        rate_limit_per_minute: Per-client request ceiling per minute; ``None``
            disables rate limiting.
        max_concurrency: Maximum in-flight requests; ``None`` disables the cap.
        max_body_bytes: Request-body ceiling, enforced *before* buffering;
            ``None`` disables it.
        max_batch: Maximum texts per batch prediction call; at most
            :data:`MAX_BATCH_CEILING`, the schema-level hard cap.
        max_text_chars: Maximum characters in one text, alone or in a batch; at
            most :data:`MAX_TEXT_CHARS_CEILING`, the schema-level hard cap.
        cors_allow_origins: Allowed CORS origins; empty disables CORS.
        security_headers: Whether to add ``X-Content-Type-Options`` etc.
        hsts: Whether to add ``Strict-Transport-Security`` (HTTPS deployments).
    """

    model_config = ConfigDict(frozen=True)

    api_token: str | None = None
    rate_limit_per_minute: int | None = Field(default=None, gt=0)
    max_concurrency: int | None = Field(default=None, gt=0)
    max_body_bytes: int | None = Field(default=_DEFAULT_MAX_BODY_BYTES, gt=0)
    max_batch: int = Field(default=_DEFAULT_MAX_BATCH, gt=0, le=MAX_BATCH_CEILING)
    max_text_chars: int = Field(default=_DEFAULT_MAX_TEXT_CHARS, gt=0, le=MAX_TEXT_CHARS_CEILING)
    cors_allow_origins: tuple[str, ...] = ()
    security_headers: bool = True
    hsts: bool = False

    @property
    def auth_exempt_paths(self) -> tuple[str, ...]:
        """Paths that never require the bearer token (liveness, metrics)."""
        return _AUTH_EXEMPT_PATHS

    @property
    def auth_enabled(self) -> bool:
        return self.api_token is not None

    @property
    def cors_enabled(self) -> bool:
        return bool(self.cors_allow_origins)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> ServeSettings:
        """Build settings from ``TULIP_SERVE_*`` variables (``os.environ`` by default).

        Unset variables fall back to the field defaults. A body-size or limit
        variable set to a non-positive value disables that guard (becomes
        ``None``), except the batch and text-length caps, which fall back to
        their defaults; booleans accept ``1/true/yes/on`` (case-insensitive).

        Args:
            environ: Variable source; defaults to :data:`os.environ`. Injectable
                for testing.

        Returns:
            The parsed, validated settings.
        """
        env = os.environ if environ is None else environ
        try:
            return cls(
                api_token=env.get(f"{ENV_PREFIX}API_TOKEN") or None,
                rate_limit_per_minute=_positive_or_none(
                    env.get(f"{ENV_PREFIX}RATE_LIMIT"), f"{ENV_PREFIX}RATE_LIMIT"
                ),
                max_concurrency=_positive_or_none(
                    env.get(f"{ENV_PREFIX}MAX_CONCURRENCY"), f"{ENV_PREFIX}MAX_CONCURRENCY"
                ),
                max_body_bytes=_positive_or_none(
                    env.get(f"{ENV_PREFIX}MAX_BODY_BYTES"),
                    f"{ENV_PREFIX}MAX_BODY_BYTES",
                    default=_DEFAULT_MAX_BODY_BYTES,
                ),
                max_batch=_positive_or_default(
                    env.get(f"{ENV_PREFIX}MAX_BATCH"), f"{ENV_PREFIX}MAX_BATCH", _DEFAULT_MAX_BATCH
                ),
                max_text_chars=_positive_or_default(
                    env.get(f"{ENV_PREFIX}MAX_TEXT_CHARS"),
                    f"{ENV_PREFIX}MAX_TEXT_CHARS",
                    _DEFAULT_MAX_TEXT_CHARS,
                ),
                cors_allow_origins=_csv(env.get(f"{ENV_PREFIX}CORS_ORIGINS")),
                security_headers=_flag(env.get(f"{ENV_PREFIX}SECURITY_HEADERS"), default=True),
                hsts=_flag(env.get(f"{ENV_PREFIX}HSTS"), default=False),
            )
        except ValidationError as exc:
            raise ConfigurationError(f"invalid {ENV_PREFIX}* server configuration: {exc}") from exc


def _env_int(value: str | None, name: str) -> int | None:
    """Parse an environment integer, or raise a clean error naming the variable."""
    if value is None or not value.strip():
        return None
    try:
        return int(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer, got {value!r}") from exc


def _positive_or_none(value: str | None, name: str, *, default: int | None = None) -> int | None:
    """Parse a positive int; a missing value yields ``default``, ``<= 0`` yields ``None``."""
    parsed = _env_int(value, name)
    if parsed is None:
        return default
    return parsed if parsed > 0 else None


def _positive_or_default(value: str | None, name: str, default: int) -> int:
    """Parse a positive int, falling back to ``default`` when unset/non-positive."""
    parsed = _env_int(value, name)
    if parsed is None:
        return default
    return parsed if parsed > 0 else default


def _csv(value: str | None) -> tuple[str, ...]:
    """Split a comma-separated variable into a tuple of trimmed, non-empty items."""
    if not value:
        return ()
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _flag(value: str | None, *, default: bool) -> bool:
    """Parse a boolean flag (``1/true/yes/on``); unset yields ``default``."""
    if value is None or not value.strip():
        return default
    return value.strip().lower() in _TRUTHY
