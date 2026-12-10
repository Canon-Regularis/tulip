**Synthetic fixture, not real dialect accuracy.** These scores come from procedurally generated text and audio that exercise the pipeline; they say nothing about real dialect classification. See docs/benchmark.md for the real benchmark.

| Experiment | Model | Accuracy | F1 (macro) | F1 (weighted) | ROC AUC | ECE | Brier | Train |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| synthetic-audio-baseline | linear_svm | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.1565 | 0.0439 | 144 |
| synthetic-audio-baseline | logistic_regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 144 |
| synthetic-audio-baseline | random_forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0254 | 0.0042 | 144 |
| synthetic-audio-baseline | majority | 0.2500 | 0.1000 | 0.1000 | 0.5000 | 0.0000 | 0.7500 | 144 |
