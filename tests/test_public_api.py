"""The public API: what it is, and that nothing joins or leaves it by accident.

docs/public-api.md defines it. A Python name is public once the reference has an entry
for it, so ``tests/public_api.txt`` lists every entry and the names ``tulip`` exports.
Changing that file is how a change to the public API gets noticed in review.
"""

from __future__ import annotations

import importlib
import pkgutil
import re
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

import tulip

_ROOT = Path(__file__).resolve().parents[1]
_REFERENCE = _ROOT / "docs" / "reference"
_LIST = _ROOT / "tests" / "public_api.txt"

#: Packages that are not public, as docs/public-api.md says. Commands are public, but
#: not the code behind them.
_PRIVATE = ("tulip.cli", "tulip.utils")

#: Public modules that no package exports in full, so their names are found by looking.
_MODULES = ("tulip.core.interfaces", "tulip.core.types", "tulip.labels.geo")

#: Where the reference lists the names of each kind of component.
_COMPONENT_PAGES = {
    "tulip.data.DATASETS": "data.md",
    "tulip.explain.EXPLAINERS": "explain.md",
    "tulip.features.AUDIO_FEATURES": "features.md",
    "tulip.features.TEXT_FEATURES": "features.md",
    "tulip.models.MODELS": "models.md",
    "tulip.pipeline.STRATEGIES": "pipeline.md",
    "tulip.pipeline.fusion.strategies._STRATEGY_REGISTRY": "pipeline.md",
    "tulip.robustness.PERTURBATIONS": "robustness.md",
}


def _entries() -> dict[str, str]:
    """Every name with a reference entry, and the page it is on.

    An entry for a function that shares its name with its module, such as
    ``tulip.pipeline.distill``, has to point into the module. Its ``heading`` then shows
    the public name.
    """
    found: dict[str, str] = {}
    for page in sorted(_REFERENCE.glob("*.md")):
        text = page.read_text(encoding="utf-8")
        for target, options in re.findall(r"^::: (\S+)\n((?: +\S.*\n)*)", text, re.MULTILINE):
            heading = re.search(r"^ +heading: (\S+)$", options, re.MULTILINE)
            name = heading[1] if heading else target
            assert name not in found, f"{name} has two entries: {found[name]} and {page.name}"
            assert _resolve(target) is _resolve(name), f"{page.name}: {target} is not {name}"
            found[name] = page.name
    return found


def _public_packages() -> list[str]:
    names = [m.name for m in pkgutil.walk_packages(tulip.__path__, "tulip.") if m.ispkg]
    return [
        name
        for name in names
        if not any(part.startswith("_") for part in name.split("."))
        and not any(name == private or name.startswith(f"{private}.") for private in _PRIVATE)
    ]


def _resolve(path: str) -> Any:
    """What ``path`` gives after an import, as the user sees it.

    A package attribute hides a module of the same name, as in
    ``from tulip.pipeline import distill``.
    """
    parent, _, name = path.rpartition(".")
    if not parent:
        return importlib.import_module(path)
    holder = _resolve(parent)
    if isinstance(holder, types.FunctionType):
        # ``path`` goes into the module that the function hides.
        holder = importlib.import_module(parent)
    if not hasattr(holder, name):
        importlib.import_module(path)
    return getattr(holder, name)


def _defined_names(module: types.ModuleType) -> list[str]:
    """The public names a module defines itself, without what it imports."""
    return [
        name
        for name, value in vars(module).items()
        if not name.startswith("_")
        and name not in {"TYPE_CHECKING", "annotations"}
        and not isinstance(value, types.ModuleType)
        and getattr(value, "__module__", module.__name__) == module.__name__
    ]


def _has_entry(package: str, name: str, entries: dict[str, str]) -> bool:
    """Whether ``name`` has an entry, under ``package`` or one above or below it."""
    return any(
        entry_name == name
        and (f"{package}.".startswith(f"{home}.") or f"{home}.".startswith(f"{package}."))
        for home, _, entry_name in (entry.rpartition(".") for entry in entries)
    )


def _nav_pages(nav: object) -> set[str]:
    if isinstance(nav, str):
        return {nav}
    children = nav.values() if isinstance(nav, dict) else nav
    assert not isinstance(children, (str, type(None)))
    return {page for child in children for page in _nav_pages(child)}


def test_the_public_names_match_the_committed_list() -> None:
    listed = [
        line
        for line in _LIST.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert listed == sorted(set(listed)), f"{_LIST.name} must be sorted, without repeats"

    public = {*_entries(), *(f"tulip.{name}" for name in tulip.__all__)}
    added, gone = sorted(public - set(listed)), sorted(set(listed) - public)
    assert not added, f"new public names; add them to tests/{_LIST.name}: {added}"
    assert not gone, (
        f"public names are gone: {gone}. They need a deprecation first, see "
        f"docs/public-api.md. If that is done, remove them from tests/{_LIST.name}"
    )


def test_no_entry_is_a_module() -> None:
    """A module entry would publish every name in it without listing them."""
    modules = [name for name in _entries() if isinstance(_resolve(name), types.ModuleType)]
    assert not modules, f"give each public name in these an entry of its own: {modules}"


@pytest.mark.parametrize("package", _public_packages())
def test_every_exported_name_has_a_reference_entry(package: str) -> None:
    exported = getattr(importlib.import_module(package), "__all__", None)
    assert exported, f"{package} exports nothing; give it an __all__"
    entries = _entries()
    missing = [name for name in exported if not _has_entry(package, name, entries)]
    assert not missing, f"add '::: {package}.NAME' to a page in docs/reference/ for: {missing}"

    documented = {name for home, _, name in (e.rpartition(".") for e in entries) if home == package}
    dropped = sorted(documented - set(exported))
    assert not dropped, f"the reference has these, but {package}.__all__ does not: {dropped}"


@pytest.mark.parametrize("module", _MODULES)
def test_every_name_of_a_public_module_has_a_reference_entry(module: str) -> None:
    names = _defined_names(importlib.import_module(module))
    assert names
    missing = sorted({f"{module}.{name}" for name in names} - set(_entries()))
    assert not missing, f"add these to a page in docs/reference/: {missing}"


def test_every_reference_page_is_in_the_nav() -> None:
    config = yaml.safe_load((_ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    nav = _nav_pages(config["nav"])
    pages = {f"reference/{page.name}" for page in _REFERENCE.glob("*.md")}
    assert pages <= nav, f"add to the nav in mkdocs.yml: {sorted(pages - nav)}"
    assert "public-api.md" in nav


@pytest.mark.parametrize(("registry", "page"), _COMPONENT_PAGES.items())
def test_every_component_name_is_on_its_page(registry: str, page: str) -> None:
    components = _resolve(registry)
    names = components.names() if hasattr(components, "names") else list(components)
    assert names
    text = (_REFERENCE / page).read_text(encoding="utf-8")
    missing = [name for name in names if f"`{name}`" not in text]
    assert not missing, f"add to docs/reference/{page}: {missing}"


def test_the_models_table_matches_the_registry() -> None:
    """The checkpoint and the extra of every model are as the code has them."""
    from tulip.models import MODELS

    text = (_REFERENCE / "models.md").read_text(encoding="utf-8")
    documented = {}
    for line in text.splitlines():
        if line.startswith("| `"):
            name, _, checkpoint, extra = (cell.strip(" `") for cell in line.strip("|").split("|"))
            documented[name] = (checkpoint, extra)
    actual = {}
    for name in MODELS.names():
        extra = MODELS.metadata(name).get("extra", "")
        # Only models that download a checkpoint have one to name.
        downloads = extra in {"transformers", "speech"}
        checkpoint = MODELS.create(name).checkpoint if downloads else ""
        actual[name] = (checkpoint, extra)
    assert documented == actual


def test_the_dialect_table_matches_the_taxonomy() -> None:
    from tulip.labels import REGION_TO_FAMILY

    lines = (_REFERENCE / "labels.md").read_text(encoding="utf-8").splitlines()
    rows = [line.replace("`", "").strip("| ").split(" | ") for line in lines if line[:3] == "| `"]
    assert rows == [[dialect.value, family.value] for dialect, family in REGION_TO_FAMILY.items()]


def test_the_policy_names_everything_tulip_exports() -> None:
    policy = (_ROOT / "docs" / "public-api.md").read_text(encoding="utf-8")
    missing = [name for name in tulip.__all__ if f"`{name}`" not in policy]
    assert not missing, f"name these in docs/public-api.md: {missing}"


def test_contributors_are_told_about_the_policy() -> None:
    assert "](docs/public-api.md)" in (_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
