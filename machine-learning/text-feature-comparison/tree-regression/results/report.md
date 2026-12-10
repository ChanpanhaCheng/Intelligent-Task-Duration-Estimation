# Tree regression comparison

Experiment 6, Gradient Boosting with TF-IDF + MiniLM and text only, had the lowest tree validation MAE (4.681 days). The training median scored 4.769 days and TF-IDF + MiniLM Ridge scored 8.502 days.

On the holdout, experiment 6 scored 5.807 MAE days. The training median scored 5.684 MAE days.

## Metrics

| Experiment | Model | Text representation | Structured features | Split | MAE (days) | RMSE (days) | R² |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| 1 | Random Forest | MiniLM | No | Training | 7.865 | 32.365 | 0.0654 |
| 1 | Random Forest | MiniLM | No | Validation | 4.968 | 13.088 | -0.0187 |
| 2 | Random Forest | TF-IDF + MiniLM | No | Training | 7.906 | 32.350 | 0.0662 |
| 2 | Random Forest | TF-IDF + MiniLM | No | Validation | 4.936 | 13.130 | -0.0253 |
| 3 | Random Forest | MiniLM | Yes | Training | 7.803 | 32.199 | 0.0749 |
| 3 | Random Forest | MiniLM | Yes | Validation | 4.961 | 13.070 | -0.0159 |
| 4 | Random Forest | TF-IDF + MiniLM | Yes | Training | 8.883 | 33.906 | -0.0258 |
| 4 | Random Forest | TF-IDF + MiniLM | Yes | Validation | 4.930 | 13.131 | -0.0254 |
| 5 | Gradient Boosting | MiniLM | No | Training | 8.949 | 34.390 | -0.0552 |
| 5 | Gradient Boosting | MiniLM | No | Validation | 4.731 | 13.418 | -0.0707 |
| 6 | Gradient Boosting | TF-IDF + MiniLM | No | Training | 8.930 | 34.370 | -0.0540 |
| 6 | Gradient Boosting | TF-IDF + MiniLM | No | Validation | 4.681 | 13.410 | -0.0694 |
| 6 | Gradient Boosting | TF-IDF + MiniLM | No | Test | 5.807 | 13.315 | -0.1423 |
| 7 | Gradient Boosting | MiniLM | Yes | Training | 8.941 | 34.364 | -0.0536 |
| 7 | Gradient Boosting | MiniLM | Yes | Validation | 4.718 | 13.419 | -0.0709 |
| 8 | Gradient Boosting | TF-IDF + MiniLM | Yes | Training | 8.929 | 34.379 | -0.0545 |
| 8 | Gradient Boosting | TF-IDF + MiniLM | Yes | Validation | 4.701 | 13.403 | -0.0683 |
| 9 | XGBoost | MiniLM | No | Training | 9.044 | 34.424 | -0.0573 |
| 9 | XGBoost | MiniLM | No | Validation | 4.700 | 13.454 | -0.0765 |
| 10 | XGBoost | TF-IDF + MiniLM | No | Training | 9.121 | 34.500 | -0.0620 |
| 10 | XGBoost | TF-IDF + MiniLM | No | Validation | 4.703 | 13.502 | -0.0841 |
| 11 | XGBoost | MiniLM | Yes | Training | 9.043 | 34.436 | -0.0581 |
| 11 | XGBoost | MiniLM | Yes | Validation | 4.712 | 13.463 | -0.0780 |
| 12 | XGBoost | TF-IDF + MiniLM | Yes | Training | 9.120 | 34.506 | -0.0624 |
| 12 | XGBoost | TF-IDF + MiniLM | Yes | Validation | 4.688 | 13.484 | -0.0813 |
| Baseline | Training median | None | No | Training | 9.289 | 34.578 | -0.0668 |
| Baseline | Training median | None | No | Validation | 4.769 | 13.607 | -0.1011 |
| Baseline | Training median | None | No | Test | 5.684 | 13.441 | -0.1640 |
| Ridge (minilm) | Ridge | MiniLM | Yes | Training | 12.446 | 32.564 | 0.0539 |
| Ridge (minilm) | Ridge | MiniLM | Yes | Validation | 8.517 | 13.688 | -0.1143 |
| Ridge (hybrid) | Ridge | TF-IDF + MiniLM | Yes | Training | 12.337 | 32.323 | 0.0678 |
| Ridge (hybrid) | Ridge | TF-IDF + MiniLM | Yes | Validation | 8.502 | 13.695 | -0.1154 |

## Matched validation comparisons

Differences are in MAE days. Negative values indicate an improvement.

| Model | Structured added to MiniLM | Structured added to hybrid | TF-IDF added to text only | TF-IDF added with structured |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | -0.007 | -0.006 | -0.032 | -0.031 |
| Gradient Boosting | -0.013 | +0.019 | -0.050 | -0.017 |
| XGBoost | +0.012 | -0.015 | +0.003 | -0.024 |

## Plots

- [Validation MAE](plots/mae_comparison.png) · [Validation RMSE](plots/rmse_comparison.png) · [Validation R²](plots/r2_comparison.png)
- [Text only vs. text and structured features](plots/text_vs_combined.png)
- [Holdout actual vs. predicted](plots/actual_vs_predicted.png) · [Holdout residual distribution](plots/residual_distribution.png)
- [Validation feature importance](plots/feature_importance.png)
