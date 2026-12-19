
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)


def load_results():
    reliability = pd.read_csv(
        TABLES / "adaptive_reliability_monitoring.csv"
    )

    drift = pd.read_csv(
        TABLES / "window_level_drift_details.csv"
    )

    return reliability, drift


def plot_model_performance(df):
    plt.figure(figsize=(10, 6))

    for model, group in df.groupby("model"):
        group = group.sort_values("period")
        plt.plot(
            group["period"],
            group["test_RMSE"],
            marker="o",
            label=model
        )

    plt.title("Model Performance Across Test Windows")
    plt.xlabel("Test Period")
    plt.ylabel("RMSE")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(FIGURES / "model_performance.png", dpi=300)
    plt.close()


def plot_uncertainty_coverage(df):
    coverage = df.groupby("period")[
        "empirical_coverage"
    ].mean()

    plt.figure(figsize=(9, 5))

    plt.plot(
        coverage.index,
        coverage.values,
        marker="o",
        label="Empirical Coverage"
    )

    plt.axhline(
        0.90,
        linestyle="--",
        label="Target Coverage (90%)"
    )

    plt.title("Conformal Prediction Coverage")
    plt.xlabel("Test Period")
    plt.ylabel("Coverage")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(FIGURES / "uncertainty_coverage.png", dpi=300)
    plt.close()


def plot_feature_drift(df):
    feature_drift = (
        df.groupby("feature")["PSI"]
        .mean()
        .sort_values(ascending=True)
    )

    plt.figure(figsize=(10, 7))

    feature_drift.plot(kind="barh")

    plt.title("Average Feature Distribution Shift")
    plt.xlabel("Mean Population Stability Index")
    plt.ylabel("Feature")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    plt.savefig(FIGURES / "feature_drift.png", dpi=300)
    plt.close()


def plot_reliability_status(df):
    counts = (
        df.groupby(["period", "reliability_status"])
        .size()
        .unstack(fill_value=0)
    )

    counts.plot(
        kind="bar",
        stacked=True,
        figsize=(9, 6)
    )

    plt.title("Adaptive Reliability Risk Classification")
    plt.xlabel("Test Period")
    plt.ylabel("Number of Models")
    plt.xticks(rotation=0)
    plt.legend(title="Reliability Status")
    plt.tight_layout()

    plt.savefig(FIGURES / "reliability_status.png", dpi=300)
    plt.close()


def main():
    print("=" * 65)
    print("SHIFTSURE - RESEARCH VISUALIZATION")
    print("=" * 65)

    reliability, drift = load_results()

    plot_model_performance(reliability)
    plot_uncertainty_coverage(reliability)
    plot_feature_drift(drift)
    plot_reliability_status(reliability)

    print("\nVISUALIZATIONS CREATED")

    for file in FIGURES.glob("*.png"):
        print(file)

    print("\nRESEARCH VISUALIZATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
