
from pathlib import Path
import math

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "tables"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.10  # Target nominal miscoverage: 10%


def load_data():
    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    X_val = pd.read_csv(PROCESSED_DIR / "X_val.csv")
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")

    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").squeeze()
    y_val = pd.read_csv(PROCESSED_DIR / "y_val.csv").squeeze()
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze()

    return X_train, X_val, X_test, y_train, y_val, y_test


def conformal_quantile(calibration_errors, alpha):
    scores = np.sort(np.asarray(calibration_errors))
    n = len(scores)

    if n == 0:
        raise ValueError("Calibration set is empty.")

    # Finite-sample split-conformal quantile.
    k = min(n, math.ceil((n + 1) * (1 - alpha)))
    return scores[k - 1]


def evaluate_window(y_true, lower, upper, predictions, model_name, window):
    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)

    covered = (y_true >= lower) & (y_true <= upper)
    widths = upper - lower

    rmse = np.sqrt(mean_squared_error(y_true, predictions))

    return {
        "model": model_name,
        "period": window,
        "n": len(y_true),
        "nominal_coverage": 1 - ALPHA,
        "empirical_coverage": np.mean(covered),
        "average_interval_width": np.mean(widths),
        "median_interval_width": np.median(widths),
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": rmse,
    }


def main():
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = load_data()

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
    )}

    results = []

    y_test_array = np.asarray(y_test)

    # Divide the test period into chronological windows.
    test_windows = np.array_split(
        np.arange(len(X_test)),
        3
    )

    for model_name, model in models.items():
        print(f"Evaluating: {model_name}")

        # Fit only on the training period.
        model.fit(X_train, y_train)

        # Calibrate using the validation period.
        val_predictions = model.predict(X_val)
        calibration_errors = np.abs(
            np.asarray(y_val) - val_predictions
        )

        q_hat = conformal_quantile(
            calibration_errors,
            ALPHA
        )

        # Evaluate on the untouched test period.
        test_predictions = model.predict(X_test)

        lower = test_predictions - q_hat
        upper = test_predictions + q_hat

        for window_number, indices in enumerate(test_windows, start=1):
            if len(indices) == 0:
                continue

            window_name = f"Test_Window_{window_number}"

            result = evaluate_window(
                y_test_array[indices],
                lower[indices],
                upper[indices],
                test_predictions[indices],
                model_name,
                window_name,
            )

            result["calibration_quantile"] = q_hat
            results.append(result)

    results_df = pd.DataFrame(results)

    output_path = RESULTS_DIR / "conformal_uncertainty.csv"
    results_df.to_csv(output_path, index=False)

    print("\nConformal uncertainty evaluation:")
    print(results_df.round(4).to_string(index=False))

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
