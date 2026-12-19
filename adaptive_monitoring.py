
from pathlib import Path
import math

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp, wasserstein_distance

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# SHIFTSURE - WINDOW-LEVEL ADAPTIVE RELIABILITY MONITORING
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "tables"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.10
PSI_THRESHOLD = 0.20
DRIFT_RATE_THRESHOLD = 0.20
ERROR_DETERIORATION_THRESHOLD = 0.10


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data():

    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_val = pd.read_csv(DATA_DIR / "X_val.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")

    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
    y_val = pd.read_csv(DATA_DIR / "y_val.csv").squeeze()
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

    X_val = X_val[X_train.columns]
    X_test = X_test[X_train.columns]

    return X_train, X_val, X_test, y_train, y_val, y_test


# ============================================================
# 2. POPULATION STABILITY INDEX
# ============================================================

def calculate_psi(reference, current, epsilon=1e-6):

    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()

    if len(reference) == 0 or len(current) == 0:
        return np.nan

    if reference.nunique() <= 10 and current.nunique() <= 10:

        ref = reference.astype(str)
        cur = current.astype(str)

        categories = sorted(
            set(ref.unique()) | set(cur.unique())
        )

        ref_dist = (
            ref.value_counts(normalize=True)
            .reindex(categories, fill_value=0)
            .to_numpy()
        )

        cur_dist = (
            cur.value_counts(normalize=True)
            .reindex(categories, fill_value=0)
            .to_numpy()
        )

    else:

        edges = np.unique(
            np.quantile(
                reference.astype(float),
                np.linspace(0, 1, 11)
            )
        )

        if len(edges) < 2:
            return 0.0

        edges[0] = -np.inf
        edges[-1] = np.inf

        ref_bins = pd.cut(
            reference.astype(float),
            bins=edges,
            include_lowest=True
        )

        cur_bins = pd.cut(
            current.astype(float),
            bins=edges,
            include_lowest=True
        )

        categories = ref_bins.cat.categories

        ref_dist = (
            ref_bins.value_counts(normalize=True)
            .reindex(categories, fill_value=0)
            .to_numpy()
        )

        cur_dist = (
            cur_bins.value_counts(normalize=True)
            .reindex(categories, fill_value=0)
            .to_numpy()
        )

    ref_dist = np.clip(ref_dist, epsilon, None)
    cur_dist = np.clip(cur_dist, epsilon, None)

    return float(
        np.sum(
            (cur_dist - ref_dist)
            * np.log(cur_dist / ref_dist)
        )
    )


# ============================================================
# 3. FEATURE-LEVEL DRIFT DETECTION
# ============================================================

def calculate_feature_drift(X_reference, X_current):

    records = []

    for feature in X_reference.columns:

        reference = X_reference[feature].dropna()
        current = X_current[feature].dropna()

        psi = calculate_psi(reference, current)

        if (
            pd.api.types.is_numeric_dtype(reference)
            and pd.api.types.is_numeric_dtype(current)
            and len(reference) > 0
            and len(current) > 0
        ):

            ks_result = ks_2samp(reference, current)

            ks_statistic = float(ks_result.statistic)
            ks_p_value = float(ks_result.pvalue)

            wasserstein = float(
                wasserstein_distance(reference, current)
            )

        else:

            ks_statistic = np.nan
            ks_p_value = np.nan
            wasserstein = np.nan

        records.append({
            "feature": feature,
            "PSI": psi,
            "KS_Statistic": ks_statistic,
            "KS_P_Value": ks_p_value,
            "Wasserstein_Distance": wasserstein,
            "drift_detected": (
                bool(psi >= PSI_THRESHOLD)
                if pd.notna(psi) else False
            )
        })

    return pd.DataFrame(records)


# ============================================================
# 4. CONFORMAL CALIBRATION
# ============================================================

def conformal_quantile(errors):

    scores = np.sort(np.asarray(errors))
    n = len(scores)

    if n == 0:
        raise ValueError("Validation calibration set is empty.")

    k = min(n, math.ceil((n + 1) * (1 - ALPHA)))

    return float(scores[k - 1])


# ============================================================
# 5. MODELS
# ============================================================

def create_models():

    return {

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


# ============================================================
# 6. RELIABILITY CLASSIFICATION
# ============================================================

def determine_reliability_status(
    drift_alert,
    error_alert,
    coverage_alert
):

    alert_count = sum([
        drift_alert,
        error_alert,
        coverage_alert
    ])

    if alert_count >= 2:
        return "HIGH RISK"

    if alert_count == 1:
        return "MODERATE RISK"

    return "LOW RISK"


# ============================================================
# 7. MAIN MONITORING PIPELINE
# ============================================================

def main():

    print("=" * 70)
    print("SHIFTSURE - WINDOW-LEVEL ADAPTIVE RELIABILITY MONITORING")
    print("=" * 70)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = load_data()

    y_val_array = np.asarray(y_val)
    y_test_array = np.asarray(y_test)

    windows = np.array_split(
        np.arange(len(X_test)),
        3
    )

    summary_records = []
    drift_records = []

    for model_name, model in create_models().items():

        print(f"\nEvaluating: {model_name}")

        model.fit(X_train, y_train)

        # Validation calibration
        val_predictions = model.predict(X_val)

        calibration_errors = np.abs(
            y_val_array - val_predictions
        )

        q_hat = conformal_quantile(calibration_errors)

        validation_rmse = float(
            np.sqrt(
                mean_squared_error(
                    y_val_array,
                    val_predictions
                )
            )
        )

        # Test predictions
        test_predictions = model.predict(X_test)

        for window_number, indices in enumerate(
            windows, start=1
        ):

            if len(indices) == 0:
                continue

            window_name = f"Test_Window_{window_number}"

            X_window = X_test.iloc[indices]

            y_window = y_test_array[indices]

            predictions = test_predictions[indices]

            # Prediction intervals
            lower = predictions - q_hat
            upper = predictions + q_hat

            coverage = float(
                np.mean(
                    (y_window >= lower)
                    & (y_window <= upper)
                )
            )

            # Predictive performance
            window_rmse = float(
                np.sqrt(
                    mean_squared_error(
                        y_window,
                        predictions
                    )
                )
            )

            window_mae = float(
                mean_absolute_error(
                    y_window,
                    predictions
                )
            )

            deterioration = (
                (window_rmse - validation_rmse)
                / validation_rmse
                if validation_rmse > 0
                else np.nan
            )

            # Feature drift
            drift = calculate_feature_drift(
                X_train,
                X_window
            )

            drift["model"] = model_name
            drift["period"] = window_name

            drift_records.extend(
                drift.to_dict("records")
            )

            valid_psi = drift["PSI"].dropna()

            mean_psi = (
                float(valid_psi.mean())
                if len(valid_psi) else np.nan
            )

            max_psi = (
                float(valid_psi.max())
                if len(valid_psi) else np.nan
            )

            # Calculate proportion of features with drift
            drift_rate = (
                float(
                    (valid_psi >= PSI_THRESHOLD).mean()
                )
                if len(valid_psi) else np.nan
            )

            drifted_features = int(
                (valid_psi >= PSI_THRESHOLD).sum()
            )

            total_features = len(valid_psi)

            # Alert conditions
            drift_alert = (
                pd.notna(drift_rate)
                and drift_rate >= DRIFT_RATE_THRESHOLD
            )

            error_alert = (
                pd.notna(deterioration)
                and deterioration > ERROR_DETERIORATION_THRESHOLD
            )

            coverage_alert = coverage < (1 - ALPHA)

            status = determine_reliability_status(
                drift_alert,
                error_alert,
                coverage_alert
            )

            # Save complete window summary
            summary_records.append({

                "model": model_name,
                "period": window_name,
                "n": len(indices),

                "validation_RMSE": validation_rmse,
                "test_RMSE": window_rmse,
                "test_MAE": window_mae,

                "RMSE_deterioration_percent": (
                    deterioration * 100
                    if pd.notna(deterioration)
                    else np.nan
                ),

                "nominal_coverage": 1 - ALPHA,
                "empirical_coverage": coverage,

                "average_interval_width": 2 * q_hat,

                "mean_PSI": mean_psi,
                "max_PSI": max_psi,

                "drifted_features": drifted_features,
                "total_features": total_features,
                "drift_rate": drift_rate,

                "drift_alert": bool(drift_alert),
                "error_alert": bool(error_alert),
                "coverage_alert": bool(coverage_alert),

                "reliability_status": status
            })

    # ========================================================
    # 8. SAVE REPORTS
    # ========================================================

    summary_df = pd.DataFrame(summary_records)

    drift_df = pd.DataFrame(drift_records)

    summary_path = (
        RESULTS_DIR / "adaptive_reliability_monitoring.csv"
    )

    drift_path = (
        RESULTS_DIR / "window_level_drift_details.csv"
    )

    summary_df.to_csv(summary_path, index=False)

    drift_df.to_csv(drift_path, index=False)

    # ========================================================
    # 9. DISPLAY RESULTS
    # ========================================================

    print("\n" + "=" * 70)
    print("ADAPTIVE RELIABILITY MONITORING REPORT")
    print("=" * 70)

    display_columns = [
        "model",
        "period",
        "test_RMSE",
        "RMSE_deterioration_percent",
        "empirical_coverage",
        "mean_PSI",
        "max_PSI",
        "drift_rate",
        "drift_alert",
        "reliability_status"
    ]

    print(
        summary_df[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nRELIABILITY ALERT SUMMARY")
    print("-" * 70)

    print(
        summary_df["reliability_status"]
        .value_counts()
        .to_string()
    )

    print("\nDRIFT ALERT SUMMARY")
    print("-" * 70)

    print(
        summary_df["drift_alert"]
        .value_counts()
        .to_string()
    )

    print("\nFILES CREATED")
    print("-" * 70)

    print(f"1. {summary_path}")
    print(f"2. {drift_path}")

    print("\nADAPTIVE RELIABILITY MONITORING COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
