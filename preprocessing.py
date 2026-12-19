
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

INPUT_FILE = RAW_DIR / "bike_sharing.csv"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("=" * 60)
print("SHIFTSURE - DATA PREPROCESSING")
print("=" * 60)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print("\nOriginal dataset shape:", df.shape)

# --------------------------------------------------
# 3. CREATE CHRONOLOGICAL TIMESTAMP
# --------------------------------------------------

if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

elif "dteday" in df.columns:
    dates = pd.to_datetime(
        df["dteday"],
        errors="coerce"
    )

    if "hr" in df.columns:
        df["timestamp"] = (
            dates
            + pd.to_timedelta(df["hr"], unit="h")
        )
    else:
        df["timestamp"] = dates

else:
    raise ValueError(
        "Dataset must contain timestamp or dteday."
    )

df = df.dropna(subset=["timestamp"])

df = df.sort_values("timestamp").reset_index(drop=True)

# --------------------------------------------------
# 4. REMOVE DUPLICATES
# --------------------------------------------------

df = df.drop_duplicates()

df = df.sort_values("timestamp").reset_index(drop=True)

# --------------------------------------------------
# 5. DEFINE TARGET AND FEATURES
# --------------------------------------------------

TARGET = "cnt"

if TARGET not in df.columns:
    raise ValueError(
        "Target column 'cnt' not found."
    )

# Remove target leakage and identifiers
excluded_columns = [
    "cnt",
    "casual",
    "registered",
    "dteday",
    "timestamp",
    "instant"
]

feature_columns = [
    column
    for column in df.columns
    if column not in excluded_columns
]

X = df[feature_columns].copy()
y = df[TARGET].copy()

# Keep numerical features only
X = X.select_dtypes(include=[np.number])

if X.empty:
    raise ValueError("No numerical features available.")

# --------------------------------------------------
# 6. HANDLE MISSING AND INFINITE VALUES
# --------------------------------------------------

X = X.replace([np.inf, -np.inf], np.nan)

# --------------------------------------------------
# 7. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

n = len(df)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_train = X.iloc[:train_end].copy()
X_val = X.iloc[train_end:val_end].copy()
X_test = X.iloc[val_end:].copy()

y_train = y.iloc[:train_end].copy()
y_val = y.iloc[train_end:val_end].copy()
y_test = y.iloc[val_end:].copy()

# --------------------------------------------------
# 8. IMPUTE MISSING VALUES USING TRAINING DATA ONLY
# --------------------------------------------------

medians = X_train.median()

X_train = X_train.fillna(medians)
X_val = X_val.fillna(medians)
X_test = X_test.fillna(medians)

# --------------------------------------------------
# 9. SAVE PROCESSED DATASETS
# --------------------------------------------------

datasets = {
    "X_train.csv": X_train,
    "X_val.csv": X_val,
    "X_test.csv": X_test,
    "y_train.csv": y_train,
    "y_val.csv": y_val,
    "y_test.csv": y_test
}

for filename, data in datasets.items():
    data.to_csv(
        PROCESSED_DIR / filename,
        index=False
    )

# --------------------------------------------------
# 10. REPORT
# --------------------------------------------------

print("\nFEATURES USED:")
print(feature_columns)

print("\nDATASET SPLIT:")
print(f"Training samples:   {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Testing samples:    {len(X_test)}")

print("\nCHRONOLOGICAL RANGES:")

print(
    "Training:",
    df["timestamp"].iloc[0],
    "to",
    df["timestamp"].iloc[train_end - 1]
)

print(
    "Validation:",
    df["timestamp"].iloc[train_end],
    "to",
    df["timestamp"].iloc[val_end - 1]
)

print(
    "Testing:",
    df["timestamp"].iloc[val_end],
    "to",
    df["timestamp"].iloc[-1]
)

print("\nMissing values after preprocessing:")
print("Training:", X_train.isna().sum().sum())
print("Validation:", X_val.isna().sum().sum())
print("Testing:", X_test.isna().sum().sum())

print("\nAll six datasets saved successfully.")

print("=" * 60)
print("PREPROCESSING COMPLETED")
print("=" * 60)
