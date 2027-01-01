"""The panels that group the top-level commands in ``tulip --help``.

``PANELS`` is the one place that says where a command belongs and in what order it
appears. The CLI reference page in the docs uses the same table.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Final

from typer.core import TyperCommand, TyperGroup

#: Panel title to its commands and command groups, both in display order.
PANELS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "Workflow": ("data", "train", "evaluate", "predict", "benchmark"),
        "Evaluation and analysis": (
            "leaderboard",
            "crossval",
            "analyze",
            "learning-curve",
            "transfer",
            "robustness",
            "isogloss-diagnostics",
            "fusion-compare",
        ),
        "Explainability": ("explain", "explain-global", "contrast"),
        "Uncertainty and open set": ("conformal", "openset"),
        "Training with fewer labels": ("acquire", "active-loop", "selftrain"),
        "Deployment": ("serve", "registry", "distill", "efficiency"),
        "Reports and reproducibility": ("card", "repro", "cite"),
        "Setup and components": ("doctor", "models", "features", "explainers"),
    }
)

_PANEL_OF: Final = {name: panel for panel, names in PANELS.items() for name in names}
_POSITION: Final = {name: position for position, name in enumerate(_PANEL_OF)}


class PanelGroup(TyperGroup):
    """A command group that sorts its commands into ``PANELS``.

    Typer orders panels by their first command, and lists plain commands before command
    groups. Sorting here keeps the order of the table instead. A command missing from
    the table comes last, in typer's own "Commands" panel.
    """

    def __init__(self, **attrs: Any) -> None:
        super().__init__(**attrs)
        self.commands = dict(
            sorted(self.commands.items(), key=lambda item: _POSITION.get(item[0], len(_POSITION)))
        )
        for name, command in self.commands.items():
            if name in _PANEL_OF and isinstance(command, TyperCommand | TyperGroup):
                command.rich_help_panel = _PANEL_OF[name]
