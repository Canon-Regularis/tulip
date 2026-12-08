**Synthetic fixture, not real dialect accuracy.** These scores come from procedurally generated text and audio that exercise the pipeline; they say nothing about real dialect classification. See docs/benchmark.md for the real benchmark.

| Experiment | Model | Accuracy | F1 (macro) | F1 (weighted) | ROC AUC | ECE | Brier | Train |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| synthetic-char-baseline | linear_svm | 0.8333 | 0.8313 | 0.8313 | 0.9520 | 0.1975 | 0.3142 | 576 |
| synthetic-char-baseline | naive_bayes | 0.8125 | 0.8109 | 0.8109 | 0.9674 | 0.0521 | 0.2637 | 576 |
| synthetic-char-baseline | logistic_regression | 0.7986 | 0.7972 | 0.7972 | 0.9505 | 0.3564 | 0.4540 | 576 |
| synthetic-char-baseline | random_forest | 0.6806 | 0.6900 | 0.6900 | 0.9046 | 0.1439 | 0.4686 | 576 |
| synthetic-char-baseline | majority | 0.1667 | 0.0476 | 0.0476 | 0.5000 | 0.0000 | 0.8333 | 576 |
