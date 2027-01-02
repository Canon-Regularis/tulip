"""Tell users that something public is going away.

docs/public-api.md is the policy: what is public, and how long a deprecation lasts.
docs/development.md has the steps. Python names use :func:`warn_deprecated`. Flags,
config keys and component names log :func:`deprecation_message` as a warning, because
Python hides a ``DeprecationWarning`` that does not come from the user's own script.
"""

from __future__ import annotations

import warnings

__all__ = ["deprecation_message", "warn_deprecated"]


def deprecation_message(
    name: str, *, since: str, removed_in: str, instead: str | None = None
) -> str:
    """The one wording for every deprecation.

    Args:
        name: What is deprecated, as the user writes it, e.g. ``"tulip.data.old_name"``
            or ``"--old-flag"``.
        since: The release that deprecates it, e.g. ``"0.3"``.
        removed_in: The first release without it, at least one minor release later.
        instead: What to use now; leave it out when nothing replaces it.
    """
    message = f"{name} is deprecated since tulip {since} and will be removed in tulip {removed_in}."
    return message if instead is None else f"{message} Use {instead} instead."


def warn_deprecated(
    name: str, *, since: str, removed_in: str, instead: str | None = None, stacklevel: int = 2
) -> None:
    """Raise a ``DeprecationWarning`` that points at the code using ``name``.

    Call it first thing in the deprecated function, constructor or module
    ``__getattr__``, or where a deprecated argument is found to be set.

    Args:
        name: What is deprecated, as the user writes it.
        since: The release that deprecates it.
        removed_in: The first release without it.
        instead: What to use now, if anything replaces it.
        stacklevel: As in :func:`warnings.warn`, counted from the function that calls
            this one: 2 is that function's caller. Add one for each tulip function in
            between, such as a decorator's wrapper.
    """
    warnings.warn(
        deprecation_message(name, since=since, removed_in=removed_in, instead=instead),
        DeprecationWarning,
        stacklevel=stacklevel + 1,
    )
