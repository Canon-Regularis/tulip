# Labels and geography

The dialect names tulip uses, how they group into families, and where they lie on the
map. The [glossary](../glossary.md) explains the dialects themselves.

## Labels

::: tulip.labels.LabelLevel

::: tulip.labels.DialectFamily

::: tulip.labels.RegionalDialect

`REGION_TO_FAMILY` maps every `RegionalDialect` to its `DialectFamily`:

| Dialect | Family |
| --- | --- |
| `kurpie` | `masovian` |
| `podhale` | `lesser_polish` |
| `spisz` | `lesser_polish` |
| `orawa` | `lesser_polish` |
| `kashubia` | `kashubian` |
| `kociewie` | `greater_polish` |
| `kujawy` | `greater_polish` |
| `warmia` | `masovian` |
| `masuria` | `masovian` |
| `podlasie` | `masovian` |
| `silesia` | `silesian` |
| `cieszyn_silesia` | `silesian` |
| `greater_poland` | `greater_polish` |
| `lesser_poland` | `lesser_polish` |
| `mazovia_proper` | `masovian` |
| `podolia` | `lesser_polish` |

::: tulip.labels.REGION_TO_FAMILY
    options:
      show_attribute_values: false

::: tulip.labels.family_for

::: tulip.labels.display_name

## Geography

Coordinates for drawing maps. They are approximate centres, because dialects have no
sharp borders. `REGION_CENTROIDS` has one per `RegionalDialect`, and
`VOIVODESHIP_CENTROIDS` one per voivodeship. `POLAND_BOUNDS` is ordered south, west,
north, east.

::: tulip.labels.geo.GeoPoint

::: tulip.labels.geo.region_centroid

::: tulip.labels.geo.voivodeship_centroid

::: tulip.labels.geo.REGION_CENTROIDS
    options:
      show_attribute_values: false

::: tulip.labels.geo.VOIVODESHIP_CENTROIDS
    options:
      show_attribute_values: false

::: tulip.labels.geo.POLAND_CENTER

::: tulip.labels.geo.POLAND_BOUNDS
