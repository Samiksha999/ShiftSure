
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "tables"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_val = pd.read_csv(DATA_DIR / "X_val.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")

    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
    y_val = pd.read_csv(DATA_DIR / "y_val.csv").squeeze()
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

    return X_train, X_val, X_test, y_train, y_val, y_test


def evaluate(y_true, predictions):
    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "R2": r2_score(y_true, predictions)
    }


def main():
    print("=" * 65)
    print("SHIFTSURE - PREDICTIVE PERFORMANCE UNDER SHIFT")
    print("=" * 65)

    X_train, X_val, X_test, y_train, y_val, y_test = load_data()

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )
    }

    # Evaluate separately on validation and test periods.
    evaluations = []

    for name, model in models.items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        for period, X_period, y_period in [
            ("Validation", X_val, y_val),
            ("Test", X_test, y_test)
        ]:
            predictions = model.predict(X_period)

            metrics = evaluate(y_period, predictions)

            evaluations.append({
                "Model": name,
                "Period": period,
                **metrics
            })

    results = pd.DataFrame(evaluations)

    print("\nPERIOD-WISE PERFORMANCE")
    print(results.to_string(index=False))

    # Calculate relative deterioration from validation to test.
    summary = []

    for name in models:
        model_results = results[
            results["Model"] == name
        ].set_index("Period")

        val_rmse = model_results.loc["Validation", "RMSE"]
        test_rmse = model_results.loc["Test", "RMSE"]

        deterioration = (
            (test_rmse - val_rmse) / val_rmse * 100
            if val_rmse != 0 else np.nan
        )

        summary.append({
            "Model": name,
            "Validation_RMSE": val_rmse,
            "Test_RMSE": test_rmse,
            "RMSE_Deterioration_Percent": deterioration
        })

    deterioration_df = pd.DataFrame(summary)

    print("\nPERFORMANCE DETERIORATION")
    print(deterioration_df.to_string(index=False))

    results.to_csv(
        RESULTS_DIR / "period_performance.csv",
        index=False
    )

    deterioration_df.to_csv(
        RESULTS_DIR / "performance_deterioration.csv",
        index=False
    )

    print("\nSaved:")
    print("results/tables/period_performance.csv")
    print("results/tables/performance_deterioration.csv")

    print("\nEXPERIMENT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
