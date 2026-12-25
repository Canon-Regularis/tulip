# /// script
# requires-python = ">=3.11"
# dependencies = ["shapely==2.2.0"]
# ///
"""Build ``src/tulip/viz/outline.geojson``, the background of tulip's dialect maps.

The outline comes from Natural Earth 5.1.2, which is in the public domain
(https://www.naturalearthdata.com/about/terms-of-use/). It holds three features,
told apart by their ``kind`` property:

- ``land``: Europe as one filled shape, so the sea shows as the map background;
- ``border``: the land borders between countries;
- ``voivodeship``: the borders between Poland's 16 voivodeships.

Every saved map carries a copy of the file, so it is kept small: Poland is drawn
in more detail than the rest, and small islands far from it are left out. It holds
no place names, because those would end up in every map too. Lakes are not drawn.
The one exception is the Vistula Lagoon, which Natural Earth counts as land in its
country shapes and lists among the lakes, unlike the other Baltic lagoons.

Countries come from Natural Earth's Polish point-of-view file. The default one
follows de facto control, and draws Crimea as part of Russia.

Run it with ``uv run .github/scripts/build_map_outline.py``, which installs
shapely for this script only. The same shapely version always writes the same
bytes. ``--source DIR`` reads the source files from a folder instead of
downloading them (about 59 MB). They must match the pinned checksums either way.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from shapely.geometry import box, shape

_ROOT = Path(__file__).resolve().parents[2]
_TARGET = _ROOT / "src" / "tulip" / "viz" / "outline.geojson"

_BASE_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/"
_COUNTRIES = "ne_10m_admin_0_countries_pol.geojson"
_PROVINCES = "ne_10m_admin_1_states_provinces.geojson"
_LAKES = "ne_10m_lakes.geojson"
_SHA256 = {
    _COUNTRIES: "4d8ef44ed174a06d678dc751bd0a29a4f36da310c3719a54dad88ad68855ed8f",
    _PROVINCES: "22d0e3ad85eb3e27f17cabf8ba2d50e554fbc27a87796ff891d958185da62fb5",
    _LAKES: "2d036f53dedec578001c5c30c2959ee7d4eebc1306900fa4367c49929ec8f2d9",
}

#: The Polish and the Russian part of the Vistula Lagoon, by their lake names.
_LAGOON = ("Zalew Wislany", "Kaliningradskiy Zaliv")

#: (west, south, east, north) of the data, with Poland in the middle. Wide enough
#: to fill a 1920 pixel screen at the furthest zoom the maps allow.
_WINDOW = (-23.0, 34.0, 63.0, 67.0)

#: How closely each line is followed: (distance from Poland, tolerance), both in
#: degrees, nearest first. A pixel is about 0.003 degrees at the closest zoom the
#: maps allow, and 0.01 to 0.02 when a map opens.
_DETAIL = ((0.5, 0.01), (6.0, 0.03), (np.inf, 0.15))

#: Islands smaller than this, in square degrees, are left out unless they lie
#: within the first distance above. Only land that touches no other land counts
#: as an island, so small countries and enclaves stay.
_MIN_ISLAND = 0.05

#: Gaps narrower than this, in degrees, are where the two source files disagree
#: by a hair, not water.
_MAX_GAP = 1e-3

#: Distance in degrees below which a point counts as lying on a line.
_TOUCHING = 1e-6

#: Three decimals are about 100 m.
_DECIMALS = 3


def _read(name: str, source: Path | None) -> list[dict[str, Any]]:
    """Return the features of one source file, checked against its checksum."""
    if source is not None:
        raw = (source / name).read_bytes()
    else:
        with urllib.request.urlopen(_BASE_URL + name, timeout=60) as response:  # noqa: S310 - https
            raw = response.read()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != _SHA256[name]:
        raise SystemExit(f"error: {name} has SHA-256 {digest}, expected {_SHA256[name]}")
    features: list[dict[str, Any]] = json.loads(raw)["features"]
    return features


def _without_small_islands(countries: list[Any], poland: Any) -> list[Any]:
    """Return the countries without the small islands far from Poland."""
    masses = shapely.get_parts(shapely.union_all([poland, *countries]))
    near = shapely.distance(masses, poland) < _DETAIL[0][0]
    small = shapely.union_all(masses[~near & (shapely.area(masses) < _MIN_ISLAND)])
    shapely.prepare(small)
    kept = []
    for country in countries:
        parts = shapely.get_parts(country)
        parts = parts[~shapely.intersects(small, shapely.point_on_surface(parts))]
        if len(parts):
            kept.append(shapely.multipolygons(parts))
    return kept


def _outline(
    countries: list[dict[str, Any]], provinces: list[dict[str, Any]], lakes: list[dict[str, Any]]
) -> dict[str, Any]:
    """Return ``{kind: geometry}`` for the three features."""
    window = box(*_WINDOW)
    voivodeships = [shape(f["geometry"]) for f in provinces if f["properties"]["adm0_a3"] == "POL"]
    poland = shapely.union_all(voivodeships)
    others = [shape(f["geometry"]) for f in countries if f["properties"]["ADM0_A3"] != "POL"]
    others = _without_small_islands([c for c in others if c.intersects(window)], poland)
    lagoon = [shape(f["geometry"]) for f in lakes if f["properties"]["name"] in _LAGOON]
    if len(lagoon) != len(_LAGOON):
        raise SystemExit(f"error: expected the lakes {_LAGOON}, found {len(lagoon)} of them")
    shapes = shapely.difference(np.array([*voivodeships, *others]), shapely.union_all(lagoon))
    shapes = shapely.coverage_clean(shapes, gap_width=_MAX_GAP)
    poland = shapely.union_all(shapes[: len(voivodeships)])
    land = shapely.union_all(shapes)

    # Cut every outline into lines that run from one junction to the next, and
    # simplify each line once. A border shared by two shapes is one line, so no
    # gap can open along it.
    outlines = shapely.union_all(shapely.boundary(shapes))
    lines = shapely.get_parts(shapely.line_merge(outlines))
    middles = shapely.line_interpolate_point(lines, 0.5, normalized=True)
    inside_land = shapely.distance(middles, shapely.boundary(land)) > _TOUCHING
    inside_poland = shapely.distance(middles, poland) < _TOUCHING
    inside_poland &= shapely.distance(middles, shapely.boundary(poland)) > _TOUCHING
    reaches, tolerances = np.transpose(_DETAIL)
    tier = np.searchsorted(reaches, shapely.distance(lines, poland), side="right")
    lines = shapely.simplify(lines, tolerances[tier])

    faces = shapely.get_parts(shapely.polygonize([shapely.union_all(lines)]))
    faces = faces[shapely.intersects(land, shapely.point_on_surface(faces))]
    return {
        "land": shapely.union_all(faces).intersection(window),
        "border": shapely.multilinestrings(lines[inside_land & ~inside_poland]).intersection(
            window
        ),
        "voivodeship": shapely.multilinestrings(lines[inside_poland]),
    }


def _feature(kind: str, geometry: Any) -> dict[str, Any]:
    """Return one GeoJSON feature with rounded coordinates in a stable order."""
    # Snapping to the grid also drops what would round to a single point.
    snapped = shapely.normalize(shapely.set_precision(geometry, 10**-_DECIMALS))
    mapping = shapely.geometry.mapping(snapped)

    def rounded(value: Any) -> Any:
        if isinstance(value, float):
            return round(value, _DECIMALS)
        return [rounded(item) for item in value]

    return {
        "type": "Feature",
        "id": kind,
        "properties": {"kind": kind},
        "geometry": {"type": mapping["type"], "coordinates": rounded(mapping["coordinates"])},
    }


def main(argv: list[str] | None = None) -> int:
    """Write the outline and report its size."""
    parser = argparse.ArgumentParser(description="Build the outline behind tulip's dialect maps.")
    parser.add_argument("--source", type=Path, help="folder holding the source files")
    parser.add_argument("--out", type=Path, default=_TARGET, help="file to write")
    args = parser.parse_args(argv)
    outline = _outline(*(_read(name, args.source) for name in (_COUNTRIES, _PROVINCES, _LAKES)))
    features = [_feature(kind, geometry) for kind, geometry in outline.items()]
    text = json.dumps({"type": "FeatureCollection", "features": features}, separators=(",", ":"))
    args.out.write_bytes(text.encode() + b"\n")
    print(f"wrote {args.out} ({len(text) / 1000:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
