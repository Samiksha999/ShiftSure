
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# SHIFTSURE - UNIFIED RELIABILITY ANALYSIS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"

PERFORMANCE_FILE = TABLES / "period_performance.csv"
UNCERTAINTY_FILE = TABLES / "conformal_uncertainty.csv"
DRIFT_FILE = TABLES / "distribution_shift.csv"

OUTPUT_REPORT = TABLES / "unified_reliability_report.csv"
OUTPUT_DRIFT_RANKING = TABLES / "feature_drift_ranking.csv"
OUTPUT_DRIFT_SUMMARY = TABLES / "drift_comparison_summary.csv"


# ============================================================
# GENERAL HELPERS
# ============================================================

def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"The file is empty: {path}")

    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[\s\-]+", "_", regex=True)
    )

    return df


def require_columns(df, required, filename):
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(
            f"{filename} is missing columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def normalize_model_names(df):
    df["model"] = (
        df["model"]
        .astype(str)
        .str.strip()
        .str.lower()
    )
    return df


def convert_numeric(df, columns):
    for column in columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def parse_boolean(value):
    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    return str(value).strip().lower() in {
        "true", "1", "yes", "y"
    }


# ============================================================
# 1. PERFORMANCE DATA
# ============================================================

def prepare_performance():
    df = load_csv(PERFORMANCE_FILE)

    required = ["model", "period", "mae", "rmse", "r2"]
    require_columns(df, required, PERFORMANCE_FILE.name)

    df = normalize_model_names(df)

    df["period"] = df["period"].astype(str).str.strip().str.lower()

    df = convert_numeric(df, ["mae", "rmse", "r2"])

    # Keep only test-period performance.
    test_df = df[
        df["period"].str.contains("test", na=False)
    ].copy()

    if test_df.empty:
        raise ValueError(
            "No test-period rows found in period_performance.csv."
        )

    # One test performance record per model.
    test_df = test_df.drop_duplicates(
        subset=["model"],
        keep="last"
    )

    test_df = test_df[
        ["model", "mae", "rmse", "r2"]
    ].rename(
        columns={
            "mae": "performance_mae",
            "rmse": "performance_rmse",
            "r2": "performance_r2",
        }
    )

    return test_df


# ============================================================
# 2. CONFORMAL UNCERTAINTY DATA
# ============================================================

def prepare_uncertainty():
    df = load_csv(UNCERTAINTY_FILE)

    required = [
        "model",
        "period",
        "nominal_coverage",
        "empirical_coverage",
        "average_interval_width",
    ]

    require_columns(df, required, UNCERTAINTY_FILE.name)

    df = normalize_model_names(df)

    df["period"] = df["period"].astype(str).str.strip()

    numeric_columns = [
        "n",
        "nominal_coverage",
        "empirical_coverage",
        "average_interval_width",
        "median_interval_width",
        "mae",
        "rmse",
        "calibration_quantile",
    ]

    df = convert_numeric(df, numeric_columns)

    return df


# ============================================================
# 3. DISTRIBUTION DRIFT DATA
# ============================================================

def prepare_drift():
    df = load_csv(DRIFT_FILE)

    required = ["feature", "comparison", "psi"]
    require_columns(df, required, DRIFT_FILE.name)

    df["feature"] = df["feature"].astype(str).str.strip()
    df["comparison"] = df["comparison"].astype(str).str.strip()

    numeric_columns = [
        "psi",
        "ks_statistic",
        "ks_p_value",
        "wasserstein_distance",
        "ks_fdr_p_value",
    ]

    df = convert_numeric(df, numeric_columns)

    if "ks_shift_detected" in df.columns:
        df["ks_shift_detected"] = (
            df["ks_shift_detected"].apply(parse_boolean)
        )
    else:
        df["ks_shift_detected"] = False

    # Conventional PSI interpretation.
    df["psi_level"] = pd.cut(
        df["psi"],
        bins=[-np.inf, 0.10, 0.25, np.inf],
        labels=["Low", "Moderate", "High"],
        right=False,
    )

    return df


# ============================================================
# 4. UNIFIED RELIABILITY REPORT
# ============================================================

def create_unified_report(performance, uncertainty):

    # Performance has one row per model.
    # Uncertainty may have multiple windows per model.
    report = uncertainty.merge(
        performance,
        on="model",
        how="left",
        validate="many_to_one",
    )

    if report["performance_rmse"].isna().any():
        missing_models = (
            report.loc[
                report["performance_rmse"].isna(),
                "model"
            ]
            .unique()
            .tolist()
        )

        raise ValueError(
            "Performance data could not be matched for these models: "
            f"{missing_models}"
        )

    # Coverage difference relative to nominal target.
    report["coverage_deficit"] = (
        report["nominal_coverage"]
        - report["empirical_coverage"]
    )

    report["coverage_error"] = (
        report["coverage_deficit"].abs()
    )

    def coverage_status(row):
        if pd.isna(row["empirical_coverage"]):
            return "Unknown"

        if row["empirical_coverage"] < row["nominal_coverage"] - 0.02:
            return "Undercoverage"

        if row["empirical_coverage"] < row["nominal_coverage"]:
            return "Slight Undercoverage"

        return "Meets Target"

    report["coverage_status"] = report.apply(
        coverage_status,
        axis=1,
    )

    # Reliability status based on coverage.
    def reliability_status(row):
        if row["coverage_status"] == "Undercoverage":
            return "Needs Attention"

        if row["coverage_status"] == "Slight Undercoverage":
            return "Monitor"

        return "Acceptable"

    report["reliability_status"] = report.apply(
        reliability_status,
        axis=1,
    )

    # Keep useful columns first.
    preferred_columns = [
        "model",
        "period",
        "n",
        "performance_mae",
        "performance_rmse",
        "performance_r2",
        "nominal_coverage",
        "empirical_coverage",
        "coverage_deficit",
        "coverage_error",
        "coverage_status",
        "average_interval_width",
        "median_interval_width",
        "calibration_quantile",
        "reliability_status",
    ]

    available_columns = [
        column
        for column in preferred_columns
        if column in report.columns
    ]

    remaining_columns = [
        column
        for column in report.columns
        if column not in available_columns
    ]

    report = report[
        available_columns + remaining_columns
    ]

    return report


# ============================================================
# 5. FEATURE DRIFT RANKING
# ============================================================

def create_drift_ranking(drift):

    aggregations = {
        "psi": ["mean", "max"],
        "ks_statistic": ["mean", "max"],
        "ks_shift_detected": "max",
    }

    if "wasserstein_distance" in drift.columns:
        aggregations["wasserstein_distance"] = ["mean", "max"]

    ranking = (
        drift.groupby("feature", as_index=False)
        .agg(aggregations)
    )

    # Flatten multi-level column names.
    ranking.columns = [
        "_".join(
            str(part)
            for part in column
            if str(part)
        ).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in ranking.columns
    ]

    ranking = ranking.rename(
        columns={
            "psi_mean": "mean_psi",
            "psi_max": "max_psi",
            "ks_statistic_mean": "mean_ks_statistic",
            "ks_statistic_max": "max_ks_statistic",
            "ks_shift_detected_max": "any_ks_shift_detected",
        }
    )

    ranking = ranking.sort_values(
        by="max_psi",
        ascending=False,
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "drift_rank",
        range(1, len(ranking) + 1),
    )

    return ranking


# ============================================================
# 6. DRIFT COMPARISON SUMMARY
# ============================================================

def create_drift_summary(drift):

    summary = (
        drift.groupby("comparison", as_index=False)
        .agg(
            feature_count=("feature", "nunique"),
            mean_psi=("psi", "mean"),
            maximum_psi=("psi", "max"),
            mean_ks_statistic=("ks_statistic", "mean"),
            detected_ks_shifts=("ks_shift_detected", "sum"),
        )
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SHIFTSURE - UNIFIED RELIABILITY ANALYSIS")
    print("=" * 70)

    TABLES.mkdir(parents=True, exist_ok=True)

    print("\nLoading performance data...")
    performance = prepare_performance()
    print(f"Performance records: {len(performance)}")

    print("\nLoading uncertainty data...")
    uncertainty = prepare_uncertainty()
    print(f"Uncertainty records: {len(uncertainty)}")

    print("\nLoading distribution drift data...")
    drift = prepare_drift()
    print(f"Drift records: {len(drift)}")

    print("\nCreating unified reliability report...")
    report = create_unified_report(
        performance,
        uncertainty,
    )

    print("\nCreating feature drift ranking...")
    ranking = create_drift_ranking(drift)

    print("\nCreating drift comparison summary...")
    drift_summary = create_drift_summary(drift)

    report.to_csv(OUTPUT_REPORT, index=False)
    ranking.to_csv(OUTPUT_DRIFT_RANKING, index=False)
    drift_summary.to_csv(OUTPUT_DRIFT_SUMMARY, index=False)

    print("\n" + "=" * 70)
    print("UNIFIED RELIABILITY REPORT")
    print("=" * 70)
    print(report.to_string(index=False))

    print("\n" + "=" * 70)
    print("FEATURE DRIFT RANKING")
    print("=" * 70)
    print(ranking.to_string(index=False))

    print("\n" + "=" * 70)
    print("DRIFT COMPARISON SUMMARY")
    print("=" * 70)
    print(drift_summary.to_string(index=False))

    print("\n" + "=" * 70)
    print("FILES SAVED SUCCESSFULLY")
    print("=" * 70)
    print(OUTPUT_REPORT)
    print(OUTPUT_DRIFT_RANKING)
    print(OUTPUT_DRIFT_SUMMARY)

    print("\nReliability analysis completed successfully.")


if __name__ == "__main__":
    main()
