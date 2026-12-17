
import pandas as pd
import numpy as np
from pathlib import Path

# ------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------

df = pd.read_csv("dataset/food_sales.csv")

df["date"] = pd.to_datetime(df["date"])

# Sort data chronologically for each food item
df = df.sort_values(["item", "date"]).reset_index(drop=True)

print("Original Dataset Shape:", df.shape)


# ------------------------------------------------
# 2. DATE-BASED FEATURES
# ------------------------------------------------

df["year"] = df["date"].dt.year
df["day"] = df["date"].dt.day
df["quarter"] = df["date"].dt.quarter
df["day_of_year"] = df["date"].dt.dayofyear

# Cyclical date features
df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)


# ------------------------------------------------
# 3. HISTORICAL SALES FEATURES
# ------------------------------------------------

grouped_sales = df.groupby("item")["units_sold"]

# Previous sales
df["lag_1"] = grouped_sales.shift(1)
df["lag_7"] = grouped_sales.shift(7)
df["lag_14"] = grouped_sales.shift(14)

# Historical average sales
df["rolling_mean_7"] = grouped_sales.transform(
    lambda x: x.shift(1).rolling(window=7).mean()
)

df["rolling_mean_30"] = grouped_sales.transform(
    lambda x: x.shift(1).rolling(window=30).mean()
)

# Historical sales variation
df["rolling_std_7"] = grouped_sales.transform(
    lambda x: x.shift(1).rolling(window=7).std()
)


# ------------------------------------------------
# 4. REMOVE DATA LEAKAGE COLUMNS
# ------------------------------------------------

# These columns are calculated using actual sales/preparation.
# They should not be used as prediction inputs.

df = df.drop(
    columns=["prepared_quantity", "waste_qty", "revenue"]
)


# ------------------------------------------------
# 5. HANDLE MISSING VALUES
# ------------------------------------------------

# Initial records do not have enough historical sales
# for the lag and rolling features.

df = df.dropna().reset_index(drop=True)


# ------------------------------------------------
# 6. VALIDATE FEATURES
# ------------------------------------------------

print("\n========== FEATURE ENGINEERING REPORT ==========")

print("\nFinal Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated(
    subset=["date", "item"]
).sum())

print("\nNew Features:")
new_features = [
    "year", "day", "quarter", "day_of_year",
    "day_sin", "day_cos", "month_sin", "month_cos",
    "lag_1", "lag_7", "lag_14",
    "rolling_mean_7", "rolling_mean_30",
    "rolling_std_7"
]

for feature in new_features:
    print("-", feature)


# ------------------------------------------------
# 7. SAVE FEATURE-ENGINEERED DATASET
# ------------------------------------------------

output_path = Path("dataset/feature_engineered.csv")

df.to_csv(output_path, index=False)

print("\nFeature-engineered dataset saved successfully!")
print("File:", output_path)

print("\n========== COMPLETED SUCCESSFULLY ==========")
