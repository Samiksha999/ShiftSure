# ShiftSure
## Adaptive Reliability Monitoring for Machine Learning Under Data and Distribution Shift

ShiftSure is a research-oriented machine learning project that investigates predictive reliability under changing data distributions.

The project combines:
- Predictive modelling
- Distribution shift detection
- Population Stability Index (PSI)
- Kolmogorov–Smirnov (KS) testing
- Wasserstein distance
- Conformal prediction and uncertainty estimation
- Window-level adaptive reliability monitoring

## Research objectives

1. Evaluate predictive performance across multiple regression models.
2. Detect changes between training, validation and test distributions.
3. Quantify predictive uncertainty using conformal prediction.
4. Evaluate reliability across multiple temporal test windows.
5. Develop a monitoring framework that identifies potential model degradation.

## Models

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

## Monitoring approach

The monitoring framework evaluates three major dimensions:

1. Distribution drift
2. Predictive error deterioration
3. Prediction interval coverage

The system combines these signals into LOW RISK, MODERATE RISK and HIGH RISK reliability classifications.

## Key experimental observations

- Random Forest achieved the strongest predictive performance among the evaluated models.
- Random Forest test-window RMSE values were approximately 80.69, 74.06 and 71.97.
- Distribution drift was detected across all three test windows.
- Temporal variables and temperature-related features showed substantial distribution changes.
- Conformal coverage varied across test windows, demonstrating the importance of monitoring uncertainty over time.

## Repository structure

```text
ShiftSure/
├── data/
│   ├── processed/
│   └── raw/
├── notebooks/
├── research/
│   ├── literature_review.md
│   ├── methodology.md
│   └── research_report.md
├── results/
│   ├── figures/
│   └── tables/
├── src/
├── README.md
└── requirements.txt
```

## Running the project

Create and activate a virtual environment, install dependencies, and execute the relevant scripts from the project root.

```bash
pip install -r requirements.txt
python src/adaptive_monitoring.py
python src/reliability_analysis.py
```

## Limitations

Distribution shift does not necessarily imply predictive failure. Drift thresholds and reliability classifications require careful calibration. Empirical conformal coverage should be interpreted in light of temporal dependence and possible distribution changes.

## Research status

This project is an experimental framework. Results should not be interpreted as proof of guaranteed reliability under arbitrary distribution shifts.

## Dataset Attribution

This project uses the UCI Bike Sharing Dataset.

- Creator: Hadi Fanaee-T
- Source: https://doi.org/10.24432/C5W894
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)

Fanaee-T, H. (2013). Bike Sharing. UCI Machine Learning Repository.
