
from ucimlrepo import fetch_ucirepo
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parents[1]

# Dataset directories
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading UCI Bike Sharing Dataset...")

# Fetch dataset
bike_sharing = fetch_ucirepo(id=275)

# Extract features and targets
features = bike_sharing.data.features
targets = bike_sharing.data.targets

# Combine into one dataframe
import pandas as pd

df = pd.concat([features, targets], axis=1)

# Save original dataset
output_path = RAW_DIR / "bike_sharing.csv"
df.to_csv(output_path, index=False)

print("\nDownload successful!")
print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst five observations:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nSaved to:", output_path)
