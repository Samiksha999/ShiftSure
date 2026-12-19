# Research Methodology

## 1. Research objective

ShiftSure investigates how predictive model reliability changes when incoming data distributions differ from training distributions.

## 2. Dataset

The project uses a bicycle-demand prediction dataset with temporal, environmental and calendar-related variables.

Features include:
- Season
- Year
- Month
- Hour
- Temperature
- Feeling temperature
- Humidity
- Windspeed
- Weather situation
- Weekday
- Working day
- Holiday

The prediction task is regression.

## 3. Data preparation

The dataset is separated into training, validation and test partitions. Feature columns are aligned before model evaluation.

## 4. Predictive models

Three regression algorithms are evaluated:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

Performance is evaluated using MAE, RMSE and R-squared.

## 5. Distribution shift detection

The monitoring framework compares training data against subsequent data windows.

### Population Stability Index

PSI measures changes in feature distributions.

The implementation uses quantile-based bins for continuous variables and category-based comparisons for low-cardinality variables.

### Kolmogorov-Smirnov test

The KS statistic measures differences between numerical feature distributions.

### Wasserstein distance

Wasserstein distance provides an additional measure of distribution separation.

## 6. Conformal uncertainty estimation

Absolute residuals from the validation set are used to calculate a calibration quantile.

The nominal coverage level is 90%.

Prediction intervals are constructed using:

Lower bound = prediction - calibration quantile

Upper bound = prediction + calibration quantile

Empirical coverage measures the proportion of actual observations falling inside these intervals.

## 7. Window-level monitoring

The test set is divided into three sequential windows.

For each model and window, the framework calculates:

- MAE
- RMSE
- RMSE deterioration relative to validation
- Empirical prediction interval coverage
- Mean PSI
- Maximum PSI
- Drift rate
- Reliability status

## 8. Reliability classification

The framework considers three alert signals:

1. Drift alert
2. Predictive error alert
3. Coverage alert

Two or more simultaneous alerts produce HIGH RISK. One produces MODERATE RISK. No alerts produce LOW RISK.

## 9. Evaluation limitations

The monitoring framework uses fixed thresholds. PSI and statistical significance do not independently establish operational model failure.

Temporal dependence, window size, calibration validity and the relationship between feature drift and target error require further investigation.
