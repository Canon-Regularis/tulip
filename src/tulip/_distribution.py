"""The one place that names tulip's PyPI distribution.

The import package is ``tulip``, but PyPI already has an unrelated ``tulip``, so
the distribution is published as ``tulip-dialect``. The two names differ, and
code that reads installed metadata or tells a user what to ``pip install`` must
use the distribution name. Reading the version under the import name finds
nothing in a clean install, so every install used to report the fallback
version. Keeping the name here means the version lookup and the install hints
cannot drift apart again.

This lives at the package root beside ``_serialize.py`` and imports nothing from
``tulip``, so any layer can use it without a dependency cycle.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

__all__ = ["DISTRIBUTION", "UNINSTALLED_VERSION", "install_command", "installed_version"]

#: The name tulip is published under on PyPI.
DISTRIBUTION = "tulip-dialect"

#: The version reported when tulip runs from a source checkout that was never
#: installed, so there is no distribution metadata to read.
UNINSTALLED_VERSION = "0.0.0.dev0"


def installed_version() -> str:
    """Return the installed distribution's version.

    Returns:
        The version recorded in the ``tulip-dialect`` metadata, or
        :data:`UNINSTALLED_VERSION` when tulip is not installed.
    """
    try:
        return version(DISTRIBUTION)
    except PackageNotFoundError:
        return UNINSTALLED_VERSION


def install_command(extra: str | None = None) -> str:
    """Return the ``pip install`` command for tulip, optionally with one extra.

    The requirement is wrapped in double quotes, which every common shell
    accepts. Single quotes break the brackets of an extra in Windows cmd.exe.

    Args:
        extra: The optional extra to install, for example ``"hf"``.

    Returns:
        For example ``pip install "tulip-dialect[hf]"``.
    """
    requirement = DISTRIBUTION if extra is None else f"{DISTRIBUTION}[{extra}]"
    return f'pip install "{requirement}"'
