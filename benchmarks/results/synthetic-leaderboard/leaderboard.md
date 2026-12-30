**Synthetic fixture, not real dialect accuracy.** These scores come from a procedurally generated corpus that exercises the pipeline; they say nothing about real dialect classification. See docs/benchmark.md and benchmarks/results/real-text-leaderboard/ for the real benchmark.

| Experiment | Model | Accuracy | F1 (macro) | F1 (weighted) | ROC AUC | ECE | Brier | Train |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| synthetic-char-baseline | linear_svm | 0.8333 | 0.8313 | 0.8313 | 0.9520 | 0.1975 | 0.3142 | 576 |
| synthetic-char-baseline | naive_bayes | 0.8125 | 0.8109 | 0.8109 | 0.9674 | 0.0521 | 0.2637 | 576 |
| synthetic-char-baseline | logistic_regression | 0.7986 | 0.7972 | 0.7972 | 0.9505 | 0.3564 | 0.4540 | 576 |
| synthetic-lexical-baseline | naive_bayes | 0.7917 | 0.7853 | 0.7853 | 0.9576 | 0.1406 | 0.3365 | 576 |
| synthetic-lexical-baseline | linear_svm | 0.7847 | 0.7797 | 0.7797 | 0.9438 | 0.1947 | 0.3231 | 576 |
| synthetic-lexical-baseline | logistic_regression | 0.7778 | 0.7755 | 0.7755 | 0.9226 | 0.3984 | 0.5398 | 576 |
| synthetic-lexical-baseline | random_forest | 0.7431 | 0.7452 | 0.7452 | 0.9100 | 0.2931 | 0.4786 | 576 |
| synthetic-char-baseline | random_forest | 0.6806 | 0.6900 | 0.6900 | 0.9046 | 0.1439 | 0.4686 | 576 |
| synthetic-char-baseline | majority | 0.1667 | 0.0476 | 0.0476 | 0.5000 | 0.0000 | 0.8333 | 576 |
| synthetic-lexical-baseline | majority | 0.1667 | 0.0476 | 0.0476 | 0.5000 | 0.0000 | 0.8333 | 576 |
