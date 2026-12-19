
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp, wasserstein_distance
from statsmodels.stats.multitest import multipletests


# ============================================================
# SHIFTSURE - DISTRIBUTION DRIFT ANALYSIS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "results" / "tables"

TRAIN_FILE = DATA_DIR / "X_train.csv"
VAL_FILE = DATA_DIR / "X_val.csv"
TEST_FILE = DATA_DIR / "X_test.csv"

OUTPUT_FILE = TABLES_DIR / "distribution_shift.csv"

PSI_BINS = 10
EPSILON = 1e-6
FDR_ALPHA = 0.05

# Discrete calendar and indicator features.
CATEGORICAL_FEATURES = {
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
}


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data():

    paths = {
        "train": TRAIN_FILE,
        "validation": VAL_FILE,
        "test": TEST_FILE,
    }

    datasets = {}

    for name, path in paths.items():

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        df = pd.read_csv(path)

        if df.empty:
            raise ValueError(
                f"Dataset is empty: {path}"
            )

        datasets[name] = df

        print(
            f"{name.title()} dataset: "
            f"{df.shape[0]} rows, {df.shape[1]} features"
        )

    reference_features = list(datasets["train"].columns)

    for name, df in datasets.items():

        if list(df.columns) != reference_features:
            raise ValueError(
                f"Feature mismatch in {name} dataset."
            )

    return datasets


# ============================================================
# 2. POPULATION STABILITY INDEX
# ============================================================

def calculate_psi(
    reference,
    comparison,
    bins=PSI_BINS,
    categorical=False,
):

    reference = np.asarray(
        reference,
        dtype=float
    )

    comparison = np.asarray(
        comparison,
        dtype=float
    )

    reference = reference[np.isfinite(reference)]
    comparison = comparison[np.isfinite(comparison)]

    if len(reference) == 0 or len(comparison) == 0:
        return np.nan

    # --------------------------------------------------------
    # CATEGORICAL PSI
    # --------------------------------------------------------

    if categorical:

        categories = np.union1d(
            np.unique(reference),
            np.unique(comparison)
        )

        ref_pct = np.array([
            np.mean(reference == category)
            for category in categories
        ])

        comp_pct = np.array([
            np.mean(comparison == category)
            for category in categories
        ])

    # --------------------------------------------------------
    # CONTINUOUS PSI
    # --------------------------------------------------------

    else:

        edges = np.unique(
            np.quantile(
                reference,
                np.linspace(0, 1, bins + 1)
            )
        )

        if len(edges) < 2:

            # Constant reference distribution.
            # Treat observed values as categories.
            categories = np.union1d(
                np.unique(reference),
                np.unique(comparison)
            )

            ref_pct = np.array([
                np.mean(reference == category)
                for category in categories
            ])

            comp_pct = np.array([
                np.mean(comparison == category)
                for category in categories
            ])

        else:

            edges[0] = -np.inf
            edges[-1] = np.inf

            ref_counts, _ = np.histogram(
                reference,
                bins=edges
            )

            comp_counts, _ = np.histogram(
                comparison,
                bins=edges
            )

            ref_pct = ref_counts / len(reference)
            comp_pct = comp_counts / len(comparison)

    # --------------------------------------------------------
    # PSI FORMULA
    # --------------------------------------------------------

    ref_pct = np.clip(
        ref_pct,
        EPSILON,
        None
    )

    comp_pct = np.clip(
        comp_pct,
        EPSILON,
        None
    )

    return float(
        np.sum(
            (comp_pct - ref_pct)
            * np.log(comp_pct / ref_pct)
        )
    )


# ============================================================
# 3. FEATURE-LEVEL DRIFT METRICS
# ============================================================

def calculate_feature_metrics(
    reference,
    comparison,
    feature,
):

    reference = np.asarray(
        reference,
        dtype=float
    )

    comparison = np.asarray(
        comparison,
        dtype=float
    )

    reference = reference[np.isfinite(reference)]
    comparison = comparison[np.isfinite(comparison)]

    if len(reference) == 0 or len(comparison) == 0:

        return {
            "PSI": np.nan,
            "KS_Statistic": np.nan,
            "KS_P_Value": np.nan,
            "Wasserstein_Distance": np.nan,
        }

    categorical = feature in CATEGORICAL_FEATURES

    psi = calculate_psi(
        reference,
        comparison,
        categorical=categorical,
    )

    ks_result = ks_2samp(
        reference,
        comparison
    )

    distance = wasserstein_distance(
        reference,
        comparison
    )

    return {
        "PSI": psi,
        "KS_Statistic": float(ks_result.statistic),
        "KS_P_Value": float(ks_result.pvalue),
        "Wasserstein_Distance": float(distance),
    }


# ============================================================
# 4. COMPLETE DRIFT ANALYSIS
# ============================================================

def run_drift_analysis(datasets):

    reference = datasets["train"]

    comparisons = {
        "Train vs Validation": datasets["validation"],
        "Train vs Test": datasets["test"],
    }

    records = []

    for comparison_name, comparison_df in comparisons.items():

        print("\n" + "-" * 65)
        print(f"ANALYSING: {comparison_name}")
        print("-" * 65)

        for feature in reference.columns:

            metrics = calculate_feature_metrics(
                reference[feature].values,
                comparison_df[feature].values,
                feature,
            )

            records.append({
                "Feature": feature,
                "Comparison": comparison_name,
                **metrics,
            })

            print(
                f"{feature:15s} "
                f"PSI={metrics['PSI']:.6f} "
                f"KS={metrics['KS_Statistic']:.6f}"
            )

    return pd.DataFrame(records)


# ============================================================
# 5. FALSE DISCOVERY RATE CORRECTION
# ============================================================

def apply_fdr_correction(drift):

    drift["KS_FDR_P_Value"] = np.nan
    drift["KS_Shift_Detected"] = False

    for comparison_name in drift["Comparison"].unique():

        mask = (
            drift["Comparison"] == comparison_name
        )

        p_values = drift.loc[
            mask,
            "KS_P_Value"
        ]

        valid_mask = p_values.notna()

        if not valid_mask.any():
            continue

        adjusted = multipletests(
            p_values[valid_mask].values,
            alpha=FDR_ALPHA,
            method="fdr_bh",
        )

        valid_indices = p_values[valid_mask].index

        drift.loc[
            valid_indices,
            "KS_FDR_P_Value"
        ] = adjusted[1]

        drift.loc[
            valid_indices,
            "KS_Shift_Detected"
        ] = adjusted[0]

    return drift


# ============================================================
# 6. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SHIFTSURE - DISTRIBUTION DRIFT ANALYSIS")
    print("=" * 70)

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLoading datasets...")

    datasets = load_data()

    print("\nCalculating feature-level drift...")

    drift = run_drift_analysis(datasets)

    print("\nApplying Benjamini-Hochberg FDR correction...")

    drift = apply_fdr_correction(drift)

    # Preserve existing CSV schema.
    expected_columns = [
        "Feature",
        "Comparison",
        "PSI",
        "KS_Statistic",
        "KS_P_Value",
        "Wasserstein_Distance",
        "KS_FDR_P_Value",
        "KS_Shift_Detected",
    ]

    drift = drift[expected_columns]

    drift.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 70)
    print("DISTRIBUTION DRIFT REPORT")
    print("=" * 70)

    print(
        drift.to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("DRIFT SUMMARY")
    print("=" * 70)

    print(
        drift.groupby("Comparison").agg(
            mean_PSI=("PSI", "mean"),
            maximum_PSI=("PSI", "max"),
            detected_KS_shifts=("KS_Shift_Detected", "sum"),
        ).to_string()
    )

    print("\nSaved:", OUTPUT_FILE)

    print("\nDISTRIBUTION DRIFT ANALYSIS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
