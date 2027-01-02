# Models

Every model has a name, which goes in the `model` block of a
[config](configuration.md), in `tulip benchmark -m NAME` and in
`DialectClassifier(model=NAME)`.

## Model names

| Name | What it is | Checkpoint | Extra |
| --- | --- | --- | --- |
| `majority` | [Always the most frequent class](#tulip.models.classical.majority) | | |
| `naive_bayes` | [Naive Bayes](#tulip.models.classical.naive_bayes) | | |
| `logistic_regression` | [Logistic regression](#tulip.models.classical.logistic_regression) | | |
| `linear_svm` | [Linear SVM](#tulip.models.classical.linear_svm) | | |
| `random_forest` | [Random forest](#tulip.models.classical.random_forest) | | |
| `xgboost` | [XGBoost](#tulip.models.classical.xgboost) | | `boosting` |
| `lightgbm` | [LightGBM](#tulip.models.classical.lightgbm) | | `boosting` |
| `voting` | [Voting ensemble](#tulip.models.ensemble.make_voting) | | |
| `stacking` | [Stacking ensemble](#tulip.models.ensemble.make_stacking) | | |
| `fasttext` | [fastText](#tulip.models.FastTextClassifier) | | `fasttext` |
| `herbert` | [Fine-tuned text model](#tulip.models.TransformerTextClassifier) | `allegro/herbert-base-cased` | `transformers` |
| `polish_roberta` | [Fine-tuned text model](#tulip.models.TransformerTextClassifier) | `sdadas/polish-roberta-base-v2` | `transformers` |
| `mbert` | [Fine-tuned text model](#tulip.models.TransformerTextClassifier) | `bert-base-multilingual-cased` | `transformers` |
| `xlm_roberta` | [Fine-tuned text model](#tulip.models.TransformerTextClassifier) | `xlm-roberta-base` | `transformers` |
| `wav2vec2` | [Fine-tuned speech model](#tulip.models.FinetunedSpeechClassifier) | `facebook/wav2vec2-xls-r-300m` | `speech` |
| `hubert` | [Fine-tuned speech model](#tulip.models.FinetunedSpeechClassifier) | `facebook/hubert-base-ls960` | `speech` |
| `whisper` | [Fine-tuned speech model](#tulip.models.FinetunedSpeechClassifier) | `openai/whisper-small` | `speech` |
| `ecapa_tdnn` | [Speaker embedding model](#tulip.models.EmbeddingSpeechClassifier) | `speechbrain/spkrec-ecapa-voxceleb` | `speech` |
| `xvector` | [Speaker embedding model](#tulip.models.EmbeddingSpeechClassifier) | `speechbrain/spkrec-xvect-voxceleb` | `speech` |
| `llm_zeroshot` | [Claude, without examples](#tulip.models.LLMClassifier) | | `anthropic` |
| `llm_fewshot` | [Claude, with examples](#tulip.models.LLMClassifier) | | `anthropic` |

The fine-tuned models read the `training` block of a config. The others ignore it with a
warning, and take their settings from `model.params`. The models from `fasttext` down
read raw text or audio, so leave `features` out of their config. `majority` works with
and without features.

`voting` and `stacking` need the list of models to combine, `estimators`, in their
`params`. So they work in a config, but not by name alone.

`MODELS` is the registry behind these names.

::: tulip.models.MODELS

## Classical models

Each function builds the model that has its name. Parameters it does not list go to the
scikit-learn, XGBoost or LightGBM class it builds.

::: tulip.models.classical.majority

::: tulip.models.classical.naive_bayes

::: tulip.models.classical.logistic_regression

::: tulip.models.classical.linear_svm

::: tulip.models.classical.random_forest

::: tulip.models.classical.xgboost

::: tulip.models.classical.lightgbm

## Ensembles

::: tulip.models.ensemble.make_voting

::: tulip.models.ensemble.make_stacking

## fastText and transformer text models

::: tulip.models.FastTextClassifier

::: tulip.models.TransformerTextClassifier

## Speech models

`SpeechClassifier` is another name for `FinetunedSpeechClassifier`.

::: tulip.models.FinetunedSpeechClassifier

::: tulip.models.SpeechClassifier

::: tulip.models.EmbeddingSpeechClassifier

## Claude as a classifier

::: tulip.models.LLMClassifier

::: tulip.models.LLMResponseCache

## Calibrators

These adjust probabilities so that they match how often the model is right.
[`CalibratedClassifier`](pipeline.md) applies one to a trained classifier.

::: tulip.models.ProbabilityCalibrator

::: tulip.models.TemperatureScaling

::: tulip.models.IsotonicCalibrator

::: tulip.models.IdentityCalibrator

## Saving and loading

`DialectClassifier.save` and `DialectClassifier.load` use these functions. They also work
on any scikit-learn model.

!!! warning
    A saved model is a Python pickle, and loading a pickle can run any code it
    contains. See [Only load models you trust](../guide/serving.md#only-load-models-you-trust).

::: tulip.models.save_model

::: tulip.models.load_model
