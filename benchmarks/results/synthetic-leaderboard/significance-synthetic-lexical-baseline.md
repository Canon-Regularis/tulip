# Significance: test (n=144)

Best by F1 (macro): **naive_bayes**. Statistically tied with best (Holm-corrected McNemar, alpha=0.05): naive_bayes, linear_svm, logistic_regression, random_forest.

Confidence intervals are 95% percentile bootstrap (2000 resamples, seed 0).

| Model | Accuracy | F1 (macro) | F1 (weighted) | Tied w/ best |
| :--- | ---: | ---: | ---: | ---: |
| naive_bayes | 0.7917 [0.7222, 0.8542] | 0.7853 [0.7138, 0.8459] | 0.7853 [0.7135, 0.8516] | yes |
| linear_svm | 0.7847 [0.7153, 0.8472] | 0.7797 [0.7093, 0.8421] | 0.7797 [0.7093, 0.8463] | yes |
| logistic_regression | 0.7778 [0.7083, 0.8403] | 0.7755 [0.6993, 0.8368] | 0.7755 [0.7038, 0.8383] | yes |
| random_forest | 0.7431 [0.6736, 0.8125] | 0.7452 [0.6679, 0.8097] | 0.7452 [0.6711, 0.8130] | yes |
| majority | 0.1667 [0.1111, 0.2292] | 0.0476 [0.0333, 0.0621] | 0.0476 [0.0222, 0.0855] | no |

## Pairwise McNemar tests (discordant a/b)

| Comparison | Δ acc | Discordant | p | p (Holm) | sig. |
| :--- | ---: | ---: | ---: | ---: | ---: |
| naive_bayes vs linear_svm | 0.0069 | 10/9 | 1.0000 | 1.0000 | no |
| naive_bayes vs logistic_regression | 0.0139 | 10/8 | 0.8145 | 1.0000 | no |
| naive_bayes vs random_forest | 0.0486 | 16/9 | 0.2295 | 1.0000 | no |
| naive_bayes vs majority | 0.6250 | 94/4 | 0.0000 | 0.0000 | yes |
| linear_svm vs logistic_regression | 0.0069 | 5/4 | 1.0000 | 1.0000 | no |
| linear_svm vs random_forest | 0.0417 | 11/5 | 0.2101 | 1.0000 | no |
| linear_svm vs majority | 0.6181 | 93/4 | 0.0000 | 0.0000 | yes |
| logistic_regression vs random_forest | 0.0347 | 10/5 | 0.3018 | 1.0000 | no |
| logistic_regression vs majority | 0.6111 | 93/5 | 0.0000 | 0.0000 | yes |
| random_forest vs majority | 0.5764 | 89/6 | 0.0000 | 0.0000 | yes |
