# ShiftSure Research Report

## 1. Abstract

This research investigates predictive reliability under distribution shift using a bicycle-demand regression task.

Three predictive models are evaluated alongside statistical distribution monitoring and conformal uncertainty estimation.

A window-level monitoring framework combines drift, predictive error deterioration and interval coverage into a reliability classification.

## 2. Experimental setup

Models:
- Linear Regression
- Random Forest
- Gradient Boosting

Evaluation:
- Mean Absolute Error
- Root Mean Squared Error
- R-squared
- Population Stability Index
- Kolmogorov-Smirnov statistic
- Wasserstein distance
- Empirical conformal coverage

The test dataset is divided into three sequential windows.

## 3. Predictive performance

Random Forest achieved the strongest test performance among the evaluated models.

Its window-level RMSE values were:

| Test window | RMSE |
|---|---:|
| Window 1 | 80.69 |
| Window 2 | 74.06 |
| Window 3 | 71.97 |

The results indicate variation in predictive error across the evaluation windows.

## 4. Distribution shift observations

All nine model-window combinations triggered drift alerts.

The principal features exhibiting substantial PSI included:

- Month
- Year
- Season
- Temperature
- Feeling temperature

The findings indicate that temporal and environmental distribution changes deserve particular attention.

## 5. Uncertainty observations

The conformal prediction framework targets nominal coverage of 90%.

Empirical coverage varied between windows.

For example, Linear Regression produced:

| Window | Empirical coverage |
|---|---:|
| Window 1 | 85.04% |
| Window 2 | 90.56% |
| Window 3 | 95.28% |

This illustrates why interval coverage should be monitored rather than assumed to remain constant.

## 6. Reliability monitoring

The adaptive monitoring framework evaluates:

1. Distribution drift.
2. Predictive error deterioration.
3. Conformal coverage.

The resulting report identified both HIGH RISK and MODERATE RISK conditions.

These classifications are experimental monitoring signals, not proof of model failure.

## 7. Limitations

- Fixed monitoring thresholds may not generalize to other datasets.
- Feature drift does not necessarily imply concept drift.
- Temporal dependence can affect statistical testing.
- Calibration assumptions may become invalid under distribution changes.
- Further evaluation on independent datasets is required.

## 8. Conclusion

ShiftSure demonstrates an experimental approach to combining predictive performance, distribution monitoring and uncertainty estimation.

The results support the importance of evaluating machine learning reliability across multiple temporal windows rather than relying exclusively on a single test metric.

Future work should investigate adaptive thresholds, recalibration strategies, concept drift detection and evaluation across additional datasets.

## 9. Reproducibility

Python dependencies are recorded in requirements.txt.

Experimental outputs are stored under results/tables and results/figures.
