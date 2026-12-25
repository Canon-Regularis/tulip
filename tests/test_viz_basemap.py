"""Tests for tulip.viz.basemap: custom tiles and the bundled outline (no folium needed)."""

from __future__ import annotations

from importlib import resources
from itertools import combinations, pairwise
from typing import TYPE_CHECKING, Any

import pytest

from tulip.core.exceptions import ConfigurationError
from tulip.labels.geo import POLAND_BOUNDS, REGION_CENTROIDS, VOIVODESHIP_CENTROIDS, GeoPoint
from tulip.viz.basemap import OUTLINE_BOUNDS, Basemap, load_outline

if TYPE_CHECKING:
    from collections.abc import Iterator

_URL = "https://tiles.example.org/{z}/{x}/{y}.png"


def _points(coordinates: Any) -> Iterator[tuple[float, float]]:
    """Yield every (lon, lat) pair in nested GeoJSON coordinates."""
    if isinstance(coordinates[0], (int, float)):
        yield coordinates[0], coordinates[1]
        return
    for item in coordinates:
        yield from _points(item)


def _geometry(kind: str) -> dict[str, Any]:
    (feature,) = [f for f in load_outline()["features"] if f["properties"]["kind"] == kind]
    geometry: dict[str, Any] = feature["geometry"]
    return geometry


def _inside(ring: list[list[float]], lon: float, lat: float) -> bool:
    """Even-odd test of a point against one closed ring."""
    inside = False
    for (x1, y1), (x2, y2) in pairwise(ring):
        if (y1 > lat) != (y2 > lat) and lon < (x2 - x1) * (lat - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _crosses(kind: str, start: GeoPoint, end: GeoPoint) -> bool:
    """Tell whether the straight line between two places meets a line of this kind."""

    def side(a: list[float], b: list[float], p: list[float]) -> bool:
        return (b[0] - a[0]) * (p[1] - a[1]) > (b[1] - a[1]) * (p[0] - a[0])

    p, q = [start.lon, start.lat], [end.lon, end.lat]
    return any(
        side(p, q, a) != side(p, q, b) and side(a, b, p) != side(a, b, q)
        for line in _geometry(kind)["coordinates"]
        for a, b in pairwise(line)
    )


def _on_land(lon: float, lat: float) -> bool:
    return any(
        _inside(polygon[0], lon, lat) and not any(_inside(hole, lon, lat) for hole in polygon[1:])
        for polygon in _geometry("land")["coordinates"]
    )


class TestBasemap:
    @pytest.mark.parametrize("url", [_URL, "https://tiles.example.org/{z}/{x}/{-y}.png"])
    def test_accepts_a_tile_url_with_its_credit(self, url: str) -> None:
        basemap = Basemap(url, "Example Maps")
        assert (basemap.url, basemap.attribution) == (url, "Example Maps")

    @pytest.mark.parametrize("placeholder", ["{x}", "{y}", "{z}"])
    def test_a_url_without_a_placeholder_is_rejected(self, placeholder: str) -> None:
        with pytest.raises(ConfigurationError, match=rf"lacks \{placeholder};"):
            Basemap(_URL.replace(placeholder, "0"), "Example Maps")

    def test_the_placeholders_leaflet_fills_in_are_accepted(self) -> None:
        url = "https://{s}.tiles.example.org/{z}/{x}/{y}{r}.png"
        assert Basemap(url, "Example Maps").url == url

    @pytest.mark.parametrize("template", ["{api_key}", "{accessToken}", "{-x}", "{}"])
    def test_a_placeholder_left_unfilled_is_rejected(self, template: str) -> None:
        """Leaflet raises on it in the browser, which leaves a map without its circles."""
        with pytest.raises(ConfigurationError, match="real value") as error:
            Basemap(f"{_URL}?key={template}", "Example Maps")
        assert template in str(error.value)

    def test_a_provider_name_is_not_a_url(self) -> None:
        with pytest.raises(ConfigurationError, match="cartodbpositron"):
            Basemap("cartodbpositron", "CARTO")

    @pytest.mark.parametrize("attribution", ["", "  \n"])
    def test_a_blank_attribution_is_rejected(self, attribution: str) -> None:
        with pytest.raises(ConfigurationError, match="attribution"):
            Basemap(_URL, attribution)


class TestOutline:
    def test_holds_the_three_kinds_and_no_names(self) -> None:
        """Every saved map embeds the file, so a name in it would show up in all of them."""
        features = load_outline()["features"]
        kinds = [feature["properties"]["kind"] for feature in features]
        assert kinds == ["land", "border", "voivodeship"]
        for feature in features:
            assert set(feature) == {"type", "id", "properties", "geometry"}
            assert set(feature["properties"]) == {"kind"}

    def test_stays_small_enough_to_embed_in_every_map(self) -> None:
        size = len(resources.files("tulip.viz").joinpath("outline.geojson").read_bytes())
        assert size <= 100_000

    def test_lies_within_its_stated_bounds(self) -> None:
        south, west, north, east = OUTLINE_BOUNDS
        points = [
            point
            for kind in ("land", "border", "voivodeship")
            for point in _points(_geometry(kind)["coordinates"])
        ]
        lons, lats = zip(*points, strict=True)
        assert west <= min(lons) and max(lons) <= east
        assert south <= min(lats) and max(lats) <= north

    def test_voivodeship_borders_stay_inside_poland(self) -> None:
        south, west, north, east = POLAND_BOUNDS
        points = list(_points(_geometry("voivodeship")["coordinates"]))
        assert all(west < lon < east and south < lat < north for lon, lat in points)

    def test_a_border_separates_every_two_voivodeships(self) -> None:
        joined = [
            (a, b)
            for (a, start), (b, end) in combinations(VOIVODESHIP_CENTROIDS.items(), 2)
            if not _crosses("voivodeship", start, end)
        ]
        assert joined == []

    @pytest.mark.parametrize(
        "neighbour",
        [
            pytest.param(GeoPoint(52.5, 13.4), id="Berlin"),
            pytest.param(GeoPoint(50.1, 14.4), id="Prague"),
            pytest.param(GeoPoint(48.7, 19.1), id="Banska Bystrica"),
            pytest.param(GeoPoint(50.45, 30.5), id="Kyiv"),
            pytest.param(GeoPoint(53.9, 27.6), id="Minsk"),
            pytest.param(GeoPoint(54.7, 25.3), id="Vilnius"),
            pytest.param(GeoPoint(54.7, 20.5), id="Kaliningrad"),
        ],
    )
    def test_a_border_separates_poland_from_each_neighbour(self, neighbour: GeoPoint) -> None:
        assert _crosses("border", GeoPoint(52.23, 21.0), neighbour)
        assert _on_land(neighbour.lon, neighbour.lat)

    def test_every_labelled_place_is_on_land(self) -> None:
        """Podolia, which lies in Ukraine, must not float on an empty background."""
        places = {**{k.value: v for k, v in REGION_CENTROIDS.items()}, **VOIVODESHIP_CENTROIDS}
        assert [name for name, point in places.items() if not _on_land(point.lon, point.lat)] == []

    @pytest.mark.parametrize(
        ("lon", "lat"),
        [
            pytest.param(18.5, 56.0, id="Baltic Sea"),
            pytest.param(19.55, 54.36, id="Vistula Lagoon, Poland"),
            pytest.param(20.1, 54.6, id="Vistula Lagoon, Russia"),
            pytest.param(14.3, 53.8, id="Szczecin Lagoon"),
        ],
    )
    def test_open_water_is_not_land(self, lon: float, lat: float) -> None:
        assert not _on_land(lon, lat)

    def test_each_call_returns_a_separate_object(self) -> None:
        load_outline()["features"].clear()
        assert load_outline()["features"]
