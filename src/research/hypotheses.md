
# ShiftSure: Research Hypotheses

## Research Question

How reliably do machine-learning models perform
under temporal distribution shift, and can
uncertainty quantification and recalibration
improve prediction reliability?

## H1: Temporal Distribution Shift

Machine-learning models trained on historical
observations may experience deteriorating
predictive performance when evaluated on
future observations with changing data distributions.

## H2: Prediction Uncertainty

Prediction intervals can provide additional
information about model reliability beyond
point prediction metrics.

## H3: Uncertainty Calibration

Uncertainty estimates calibrated on historical
data may become less reliable under temporal
distribution changes.

## H4: Adaptive Recalibration

Recalibrating uncertainty estimates using
recent observations may improve empirical
prediction interval coverage.

## Evaluation Criteria

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared
- Prediction interval coverage
- Mean prediction interval width
- Coverage deviation

## Important Research Consideration

Temporal dependence can violate the exchangeability
assumptions of standard conformal prediction.

Therefore, empirical coverage must be evaluated
under each experimental condition rather than
assumed to hold automatically.
