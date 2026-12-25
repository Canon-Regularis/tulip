"""What the dialect maps are drawn on: a bundled outline, or a caller's tiles.

By default a map shows ``outline.geojson``, which ships with tulip: the land of
Europe, the borders between countries, and the borders between Poland's 16
voivodeships. It needs no API key and contacts no tile server, so a saved map
keeps its background whatever a provider decides. The data comes from Natural
Earth, which is in the public domain; ``.github/scripts/build_map_outline.py``
builds the file.

:class:`Basemap` describes tiles to use instead. Importing this module never
requires folium.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from importlib import resources
from typing import Any

from tulip.core.exceptions import ConfigurationError

__all__ = ["OUTLINE_BOUNDS", "Basemap", "load_outline"]

#: (south, west, north, east) of the outline, in the order of
#: :data:`~tulip.labels.geo.POLAND_BOUNDS`. Beyond it there is nothing to draw.
OUTLINE_BOUNDS = (34.0, -23.0, 67.0, 63.0)

_OUTLINE_FILE = "outline.geojson"

#: The placeholders Leaflet fills in by itself: tile position, server and scale.
_KNOWN_PLACEHOLDERS = frozenset({"x", "y", "-y", "z", "s", "r"})


@dataclass(frozen=True)
class Basemap:
    """Map tiles to draw predictions on, instead of the bundled outline.

    The URL is written into the saved HTML as it is. If it holds an API key,
    anyone who gets the file gets the key.

    Check the provider's terms first, and that it serves maps opened from disk.
    A browser sends no ``Referer`` for such a file, and OpenStreetMap's own tile
    server refuses requests without one.

    Attributes:
        url: Leaflet tile URL with ``{x}``, ``{y}`` (or ``{-y}``) and ``{z}``,
            such as ``https://tiles.example.org/{z}/{x}/{y}.png``. ``{s}`` and
            ``{r}`` may appear too; put a real value in place of any other.
        attribution: The credit the provider asks for, shown in the corner of
            the map. It may contain HTML links.

    Raises:
        ConfigurationError: If the URL lacks a placeholder or has an unknown one,
            or the attribution is blank.
    """

    url: str
    attribution: str

    def __post_init__(self) -> None:
        found = set(re.findall(r"\{([^{}]*)\}", self.url))
        missing = {"x", "y", "z"} - {name.removeprefix("-") for name in found}
        if missing:
            raise ConfigurationError(
                f"basemap URL {self.url!r} lacks {_braced(missing)}; pass a tile URL "
                "such as https://tiles.example.org/{z}/{x}/{y}.png"
            )
        # Leaflet stops at a placeholder it cannot fill, and draws no prediction.
        unknown = found - _KNOWN_PLACEHOLDERS
        if unknown:
            raise ConfigurationError(
                f"basemap URL {self.url!r} still holds {_braced(unknown)}; put the real value there"
            )
        if not self.attribution.strip():
            raise ConfigurationError("a basemap needs the attribution its provider asks for")


def _braced(names: set[str]) -> str:
    return ", ".join(f"{{{name}}}" for name in sorted(names))


def load_outline() -> dict[str, Any]:
    """Return the bundled outline as a GeoJSON feature collection.

    Each feature has a ``kind`` property: ``land``, ``border`` or
    ``voivodeship``. Every call returns a new object, so a caller may change it.
    """
    resource = resources.files("tulip.viz").joinpath(_OUTLINE_FILE)
    outline: dict[str, Any] = json.loads(resource.read_text(encoding="utf-8"))
    return outline
