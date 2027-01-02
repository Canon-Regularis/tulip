# Visualisation

Maps, charts and embedding plots. They need the `viz` extra
(`pip install "tulip-dialect[viz]"`), and the UMAP projection also needs `umap`.

## Maps

::: tulip.viz.prediction_map

::: tulip.viz.confidence_heatmap

::: tulip.viz.save_map

::: tulip.viz.Basemap

## Charts

::: tulip.viz.probability_bar_chart

::: tulip.viz.confusion_matrix_heatmap

::: tulip.viz.reliability_diagram

## Embedding plots

`PROJECTION_COLUMNS` holds the column names (`x`, `y` and `label`) that
`project_embeddings` returns and `plot_embedding_space` reads.

::: tulip.viz.project_embeddings

::: tulip.viz.plot_embedding_space

::: tulip.viz.PROJECTION_COLUMNS
