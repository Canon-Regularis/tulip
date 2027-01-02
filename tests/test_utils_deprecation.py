"""The wording of a deprecation, and the line of code it points at."""

from __future__ import annotations

import sys
import types
import warnings
from typing import TYPE_CHECKING, Any

import pytest

from tulip.utils.deprecation import deprecation_message, warn_deprecated

if TYPE_CHECKING:
    from collections.abc import Callable


def _old_function() -> None:
    warn_deprecated("old_function", since="0.3", removed_in="0.5")


class _OldClass:
    def __init__(self) -> None:
        warn_deprecated("OldClass", since="0.3", removed_in="0.5")


def _function(*, old: int | None = None) -> None:
    if old is not None:
        warn_deprecated("the old argument", since="0.3", removed_in="0.5")


# What a user would write. Each uses the deprecated name on its first line, which is the
# line the warning has to point at.
def _call() -> None:
    _old_function()


def _construct() -> None:
    _OldClass()


def _pass_argument() -> None:
    _function(old=1)


def _from_import() -> None:
    from tulip_test_old_names import old_name  # noqa: F401


def _attribute() -> Any:
    return sys.modules["tulip_test_old_names"].old_name


def _reported(use: Callable[[], object]) -> warnings.WarningMessage:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        use()
    assert caught
    return caught[0]


def test_the_message_says_when_and_what_to_use_instead() -> None:
    message = deprecation_message("--old", since="0.3", removed_in="0.5", instead="--new")
    assert message == (
        "--old is deprecated since tulip 0.3 and will be removed in tulip 0.5. Use --new instead."
    )


def test_the_message_ends_early_when_nothing_replaces_the_name() -> None:
    message = deprecation_message("--old", since="0.3", removed_in="0.5")
    assert message == "--old is deprecated since tulip 0.3 and will be removed in tulip 0.5."


def test_the_warning_is_a_deprecation_warning_with_that_message() -> None:
    wanted = deprecation_message("x", since="0.3", removed_in="0.5", instead="y")
    with pytest.warns(DeprecationWarning) as caught:
        warn_deprecated("x", since="0.3", removed_in="0.5", instead="y")
    assert str(caught[0].message) == wanted


@pytest.mark.parametrize("use", [_call, _construct, _pass_argument])
def test_the_warning_points_at_the_code_that_uses_the_name(use: Callable[[], object]) -> None:
    reported = _reported(use)
    assert reported.filename == __file__
    assert reported.lineno == use.__code__.co_firstlineno + 1


@pytest.mark.parametrize("use", [_from_import, _attribute])
def test_a_deprecated_module_attribute_points_at_its_user(
    use: Callable[[], object], monkeypatch: pytest.MonkeyPatch
) -> None:
    module = types.ModuleType("tulip_test_old_names")

    def module_getattr(name: str) -> object:
        if name != "old_name":
            raise AttributeError(name)
        warn_deprecated("old_name", since="0.3", removed_in="0.5")
        return object()

    # A package, like those of tulip: only then does a "from" import go through importlib.
    monkeypatch.setattr(module, "__path__", [], raising=False)
    monkeypatch.setattr(module, "__getattr__", module_getattr, raising=False)
    monkeypatch.setitem(sys.modules, "tulip_test_old_names", module)

    reported = _reported(use)
    # Python skips the importlib frames by itself.
    assert reported.filename == __file__
    assert reported.lineno == use.__code__.co_firstlineno + 1


def test_a_wrapper_can_name_the_caller_further_out() -> None:
    def wrapper() -> None:
        _inner()

    def _inner() -> None:
        warn_deprecated("x", since="0.3", removed_in="0.5", stacklevel=3)

    def use() -> None:
        wrapper()

    assert _reported(use).lineno == use.__code__.co_firstlineno + 1
