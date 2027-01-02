# API Reference

The Python pages are generated from the source docstrings with
[mkdocstrings](https://mkdocstrings.github.io/). Every name with an entry on them is
public, under the path shown there. [Public API and deprecations](../public-api.md) says
what that means for you. The [CLI reference](cli.md) is built from the command line itself
and lists every `tulip` command and flag. Both always match the code in the working tree.

## The subsystems

- **[Core types](core.md).** `Sample`, `Prediction` and the other records, the
  interfaces of a component, and the errors.
- **[Configuration](configuration.md).** Every key of an experiment file.
- **[Labels and geography](labels.md).** The dialect names, their families, and where
  they lie on the map.
- **[Pipeline](pipeline.md).** The entry point. The `DialectClassifier` facade,
  the hierarchical, calibrated, and multimodal classifiers, and the experiment
  and benchmark runners.
- **[Data](data.md).** The dataset catalog and loaders, the `DatasetBuilder`, manifest
  and validation helpers, and the synthetic-corpus generators.
- **[Features](features.md).** The text and audio feature extractors.
- **[Models](models.md).** Every model name, and the classes behind them.
- **[Evaluation](evaluation.md).** Metrics and reports, confusion matrices,
  calibration, benchmarks, leaderboards, significance, and cards.
- **[Explainability](explain.md).** Why a model gave its answer, and what separates two
  dialects.
- **[Robustness](robustness.md).** How scores change when the input is perturbed.
- **[Visualisation](viz.md).** Maps, charts and embedding plots.
- **[Deployment and serving](deploy.md).** The model registry, the web app and its
  settings.

## How the pieces relate

A typical experiment flows through the subsystems in order. **Data** builds a
leakage-free split. **Features** turn raw strings into vectors. **Pipeline**
composes features and a model into a `DialectClassifier` and trains it.
**Evaluation** scores the result into a report. Every component is referenced by
name in YAML. The full contract is in the
[architecture document](../architecture.md).

## Conventions

- Feature extractors implement `fit`/`transform`. Classifiers implement
  `fit`/`predict`/`predict_proba` and expose `classes_`.
- Loaders emit `Sample`. Classifiers emit `Prediction`. Explainers emit
  `Explanation`. No subsystem invents a parallel record type.
- Heavy dependencies load lazily. Importing any of these packages is cheap and
  never requires an optional extra.
