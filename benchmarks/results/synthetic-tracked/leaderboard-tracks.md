# Leaderboard: synthetic-tracked

**Synthetic fixture, not real dialect accuracy.** These scores come from procedurally generated text and audio that exercise the pipeline; they say nothing about real dialect classification. See docs/benchmark.md for the real benchmark.

## Track: text (text)

| Experiment | Model | Accuracy | F1 (macro) | F1 (weighted) | ROC AUC | ECE | Brier | Train |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| synthetic-char-baseline | linear_svm | 0.8333 | 0.8313 | 0.8313 | 0.9520 | 0.1975 | 0.3142 | 576 |
| synthetic-char-baseline | naive_bayes | 0.8125 | 0.8109 | 0.8109 | 0.9674 | 0.0521 | 0.2637 | 576 |
| synthetic-char-baseline | logistic_regression | 0.7986 | 0.7972 | 0.7972 | 0.9505 | 0.3564 | 0.4540 | 576 |
| synthetic-char-baseline | random_forest | 0.6806 | 0.6900 | 0.6900 | 0.9046 | 0.1439 | 0.4686 | 576 |
| synthetic-char-baseline | majority | 0.1667 | 0.0476 | 0.0476 | 0.5000 | 0.0000 | 0.8333 | 576 |

## Track: audio (audio)

| Experiment | Model | Accuracy | F1 (macro) | F1 (weighted) | ROC AUC | ECE | Brier | Train |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| synthetic-audio-baseline | linear_svm | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.1565 | 0.0439 | 144 |
| synthetic-audio-baseline | logistic_regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 144 |
| synthetic-audio-baseline | random_forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0254 | 0.0042 | 144 |
| synthetic-audio-baseline | majority | 0.2500 | 0.1000 | 0.1000 | 0.5000 | 0.0000 | 0.7500 | 144 |
