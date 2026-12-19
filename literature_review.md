# Literature Review

## 1. Conceptual background

Machine learning models are generally developed under assumptions about the distribution of training data. When the distribution of incoming observations changes, the predictive behaviour of a deployed model may also change.

This motivates research into distribution shift detection, predictive uncertainty and continuous reliability monitoring.

## 2. Dataset and predictive modelling

Fanaee-T and Gama (2014) introduced an event-labeling approach using the Bike Sharing dataset. The dataset provides a useful setting for investigating demand prediction with temporal and environmental variables.

Reference:

Fanaee-T, H., & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge. Progress in Artificial Intelligence, 2, 113–127.

DOI: https://doi.org/10.1007/s13748-013-0040-3

## 3. Concept drift

Gama et al. (2014) provide a comprehensive survey of concept drift adaptation, covering changing data distributions and approaches to detecting and responding to changes.

Reference:

Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. ACM Computing Surveys, 46(4).

DOI: https://doi.org/10.1145/2523813

## 4. Conformal prediction

Conformal prediction provides a framework for constructing prediction sets or intervals with statistical coverage guarantees under appropriate assumptions.

Reference:

Angelopoulos, A. N., & Bates, S. (2023). Conformal Prediction: A Gentle Introduction. Foundations and Trends in Machine Learning, 16(4), 494–591.

DOI: https://doi.org/10.1561/2200000101

## 5. Research motivation and gap

Distribution monitoring, predictive accuracy and uncertainty estimation are often examined as separate components.

ShiftSure investigates their combined use within a window-level monitoring framework.

The central research question is:

Can combining feature-distribution monitoring, predictive error deterioration and conformal prediction coverage provide a more informative assessment of model reliability under temporal distribution changes?

## 6. Research contribution

The experimental framework combines:

- Multiple regression models.
- Multiple statistical drift measures.
- Conformal prediction intervals.
- Sequential test-window evaluation.
- Multi-signal reliability classification.

The framework is intended as an experimental contribution rather than a claim of a universally valid drift or reliability solution.
