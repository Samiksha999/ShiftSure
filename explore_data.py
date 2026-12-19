
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "bike_sharing.csv"
RESULTS_DIR = ROOT / "results" / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("SHIFTSURE: INITIAL DATA INVESTIGATION")
print("=" * 60)

# 1. Dataset dimensions
print("\n1. DATASET DIMENSIONS")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 2. Column information
print("\n2. COLUMN INFORMATION")
print(df.info())

# 3. Missing values
print("\n3. MISSING VALUES")
print(df.isnull().sum())

# 4. Duplicate observations
print("\n4. DUPLICATE OBSERVATIONS")
print("Duplicates:", df.duplicated().sum())

# 5. Statistical summary
print("\n5. STATISTICAL SUMMARY")
print(df.describe().T)

# 6. Target variable investigation
target = "cnt"

if target in df.columns:
    print("\n6. TARGET VARIABLE:", target)
    print(df[target].describe())

    plt.figure(figsize=(9, 5))
    plt.hist(df[target], bins=40)
    plt.title("Distribution of Bike Rental Demand")
    plt.xlabel("Rental Count")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "target_distribution.png")
    plt.show()

# 7. Temporal investigation
if "dteday" in df.columns:
    df["dteday"] = pd.to_datetime(df["dteday"])

    if "hr" in df.columns:
        df["timestamp"] = (
            df["dteday"] +
            pd.to_timedelta(df["hr"], unit="h")
        )
    else:
        df["timestamp"] = df["dteday"]

    df = df.sort_values("timestamp")

    if target in df.columns:
        plt.figure(figsize=(12, 5))
        plt.plot(df["timestamp"], df[target], linewidth=0.6)
        plt.title("Bike Rental Demand Over Time")
        plt.xlabel("Date")
        plt.ylabel("Rental Count")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "temporal_demand.png")
        plt.show()

# 8. Correlation investigation
numeric_df = df.select_dtypes(include="number")

if target in numeric_df.columns:
    correlations = numeric_df.corr()[target].sort_values(
        ascending=False
    )

    print("\n8. CORRELATION WITH TARGET")
    print(correlations)

print("\nEDA INITIAL INVESTIGATION COMPLETED.")
