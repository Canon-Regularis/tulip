# Significance: test (n=24)

Best by F1 (macro): **linear_svm**. Statistically tied with best (Holm-corrected McNemar, alpha=0.05): linear_svm, logistic_regression, random_forest.

Confidence intervals are 95% percentile bootstrap (2000 resamples, seed 0).

| Model | Accuracy | F1 (macro) | F1 (weighted) | Tied w/ best |
| :--- | ---: | ---: | ---: | ---: |
| linear_svm | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | yes |
| logistic_regression | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | yes |
| random_forest | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | yes |
| majority | 0.2500 [0.0833, 0.4167] | 0.1000 [0.0385, 0.1471] | 0.1000 [0.0128, 0.2451] | no |

## Pairwise McNemar tests (discordant a/b)

| Comparison | Δ acc | Discordant | p | p (Holm) | sig. |
| :--- | ---: | ---: | ---: | ---: | ---: |
| linear_svm vs logistic_regression | 0.0000 | 0/0 | 1.0000 | 1.0000 | no |
| linear_svm vs random_forest | 0.0000 | 0/0 | 1.0000 | 1.0000 | no |
| linear_svm vs majority | 0.7500 | 18/0 | 0.0000 | 0.0000 | yes |
| logistic_regression vs random_forest | 0.0000 | 0/0 | 1.0000 | 1.0000 | no |
| logistic_regression vs majority | 0.7500 | 18/0 | 0.0000 | 0.0000 | yes |
| random_forest vs majority | 0.7500 | 18/0 | 0.0000 | 0.0000 | yes |
