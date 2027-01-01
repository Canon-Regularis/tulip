"""The config reference lists every key, with its real default and allowed values."""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

import pytest
import yaml
from pydantic import BaseModel

from tulip import config as config_package
from tulip.config import ExperimentConfig, load_experiment_config
from tulip.core import types as core_types
from tulip.core.types import TaskType
from tulip.labels import DialectFamily, LabelLevel

if TYPE_CHECKING:
    import enum
    from collections.abc import Iterator

_PAGE = Path(__file__).resolve().parents[1] / "docs" / "reference" / "configuration.md"

#: The example shows a model that needs features; the page says there are none by default.
_NOT_THE_DEFAULT = {"features"}


def _example() -> str:
    blocks = re.findall(r"^```yaml\n(.*?)^```$", _PAGE.read_text(encoding="utf-8"), re.M | re.S)
    assert len(blocks) == 1
    return str(blocks[0])


def _nested_model(annotation: object) -> type[BaseModel] | None:
    """The config class a field holds, directly or in a list."""
    for candidate in (annotation, *get_args(annotation)):
        if inspect.isclass(candidate) and issubclass(candidate, BaseModel):
            return candidate
    return None


def _walk(
    model: type[BaseModel], node: yaml.MappingNode, prefix: str = ""
) -> Iterator[tuple[str, Any, yaml.ScalarNode | None]]:
    """Every field of ``model`` and the classes inside it, with its key in the example."""
    keys = {key.value: (key, value) for key, value in node.value}
    assert not set(keys) - set(model.model_fields)
    for name, field in model.model_fields.items():
        key, value = keys.get(name, (None, None))
        yield prefix + name, field, key
        nested = _nested_model(field.annotation)
        if nested is not None and value is not None:
            child = value.value[0] if isinstance(value, yaml.SequenceNode) else value
            yield from _walk(nested, child, f"{prefix}{name}.")


def _fields() -> list[tuple[str, Any, yaml.ScalarNode | None]]:
    root = yaml.compose(_example())
    assert isinstance(root, yaml.MappingNode)
    return list(_walk(ExperimentConfig, root))


def test_the_example_loads(tmp_path: Path) -> None:
    path = tmp_path / "experiment.yaml"
    path.write_text(_example(), encoding="utf-8")
    config = load_experiment_config(path)
    for name, field in ExperimentConfig.model_fields.items():
        if not field.is_required() and name not in _NOT_THE_DEFAULT:
            default = field.get_default(call_default_factory=True)
            assert getattr(config, name) == default, f"{name} defaults to {default!r}"
    for part in (config.data, *config.data.datasets, *config.features, config.model):
        for name, field in type(part).model_fields.items():
            if not field.is_required():
                default = field.get_default(call_default_factory=True)
                assert getattr(part, name) == default, f"{name} defaults to {default!r}"


def test_the_example_has_every_key_and_marks_the_required_ones() -> None:
    lines = _example().splitlines()
    for path, field, key in _fields():
        assert key is not None, f"add {path} to the example in docs/reference/configuration.md"
        _, _, comment = lines[key.start_mark.line].partition("#")
        says_required = comment.strip().startswith("required")
        assert says_required == field.is_required(), f"{path}: {comment!r}"


@pytest.mark.parametrize(
    ("key", "values"), [("task", TaskType), ("target", LabelLevel)], ids=["task", "target"]
)
def test_the_example_lists_the_allowed_values(key: str, values: type[enum.Enum]) -> None:
    (line,) = [line for line in _example().splitlines() if line.startswith(f"{key}:")]
    comment = line.partition("#")[2]
    assert set(re.findall(r"\w+", comment)) - {"or"} == {value.value for value in values}


@pytest.mark.parametrize("values", [TaskType, LabelLevel, DialectFamily])
def test_the_docstring_lists_every_value(values: type[enum.Enum]) -> None:
    documented = inspect.getdoc(values) or ""
    assert [value.value for value in values if f"``{value.value}``" not in documented] == []


def _documented_models() -> list[type[BaseModel]]:
    return [
        value
        for module in (config_package, core_types)
        for value in vars(module).values()
        if inspect.isclass(value) and issubclass(value, BaseModel) and value is not BaseModel
    ]


@pytest.mark.parametrize("model", _documented_models(), ids=lambda model: model.__name__)
def test_every_field_is_described(model: type[BaseModel]) -> None:
    _, _, attributes = (inspect.getdoc(model) or "").partition("Attributes:\n")
    described = re.findall(r"^    (\w+): \S", attributes, re.MULTILINE)
    assert described == list(model.model_fields), f"fix the Attributes of {model.__name__}"
