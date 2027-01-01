# Core types

The records that pass between the parts of tulip, the interfaces a component
implements, and the errors tulip raises. `Sample`, `DialectLabels`, `Prediction` and
`Explanation` can also be imported from `tulip` itself.

All records are frozen [pydantic](https://docs.pydantic.dev/) models: read their fields
as attributes, and use `model_dump()` to get a dictionary.

## Samples

::: tulip.core.types.Sample

::: tulip.core.types.DialectLabels

::: tulip.core.types.TaskType

## Predictions

::: tulip.core.types.Prediction

::: tulip.core.types.ClassProbability

## Explanations

::: tulip.core.types.Explanation

::: tulip.core.types.TokenAttribution

::: tulip.core.types.NeighborExample

## Corpus descriptions

::: tulip.core.types.DatasetInfo

## Interfaces

What a component of your own has to implement. The
[development guide](../development.md#adding-components) shows how to register one.

::: tulip.core.interfaces.FeatureExtractor

::: tulip.core.interfaces.Classifier

::: tulip.core.interfaces.Explainer

::: tulip.core.interfaces.DatasetLoader

## Registry

Every kind of component has a `Registry` that maps names to components, such as
[`MODELS`](models.md) and [`DATASETS`](data.md#dataset-loaders).

::: tulip.core.Registry

## Errors

All of tulip's own errors are a `TulipError`, so one `except` catches them. Two kinds come
from the libraries instead: a record or config class with invalid values raises pydantic's
`ValidationError`, and a feature extractor or calibrator used before `fit` raises
scikit-learn's `NotFittedError`.

::: tulip.core.TulipError

::: tulip.core.ConfigurationError

::: tulip.core.DataError

::: tulip.core.UnknownComponentError

::: tulip.core.DuplicateComponentError

::: tulip.core.MissingDependencyError
