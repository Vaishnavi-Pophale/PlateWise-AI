
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/food_sales.csv")

df["date"] = pd.to_datetime(df["date"])

print("\n========== PLATEWISE AI: DATA ANALYSIS ==========\n")

# 1. Dataset overview
print("1. DATASET OVERVIEW")
print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("Date range:", df["date"].min(), "to", df["date"].max())
print("Unique food items:", df["item"].nunique())

# 2. Missing values
print("\n2. MISSING VALUES")
print(df.isnull().sum())

# 3. Duplicate records
print("\n3. DUPLICATE RECORDS")
print("Duplicates:", df.duplicated().sum())

# 4. Overall sales and waste
total_sold = df["units_sold"].sum()
total_prepared = df["prepared_quantity"].sum()
total_waste = df["waste_qty"].sum()

waste_percentage = (
    total_waste / total_prepared * 100
    if total_prepared > 0 else 0
)

print("\n4. SALES AND FOOD WASTE")
print("Total units sold:", total_sold)
print("Total quantity prepared:", total_prepared)
print("Total food waste:", total_waste)
print("Overall waste percentage:", round(waste_percentage, 2), "%")

# 5. Item-wise performance
item_summary = df.groupby("item").agg(
    total_sales=("units_sold", "sum"),
    total_prepared=("prepared_quantity", "sum"),
    total_waste=("waste_qty", "sum"),
    average_sales=("units_sold", "mean"),
    average_price=("price", "mean"),
    total_revenue=("revenue", "sum")
).reset_index()

item_summary["waste_percentage"] = (
    item_summary["total_waste"] /
    item_summary["total_prepared"] * 100
).round(2)

item_summary = item_summary.sort_values(
    by="total_sales", ascending=False
)

print("\n5. ITEM-WISE PERFORMANCE")
print(item_summary.to_string(index=False))

# 6. Daily sales analysis
daily_summary = df.groupby("date").agg(
    daily_sales=("units_sold", "sum"),
    daily_waste=("waste_qty", "sum"),
    daily_revenue=("revenue", "sum")
).reset_index()

print("\n6. DAILY SALES SUMMARY")
print(daily_summary.head(10).to_string(index=False))

# 7. Weekend vs weekday analysis
day_summary = df.groupby("is_weekend").agg(
    average_sales=("units_sold", "mean"),
    total_sales=("units_sold", "sum"),
    average_waste=("waste_qty", "mean")
).reset_index()

print("\n7. WEEKDAY VS WEEKEND")
print(day_summary.to_string(index=False))

# 8. Correlation analysis
print("\n8. NUMERICAL CORRELATIONS")
print(
    df.select_dtypes(include="number")
    .corr()["units_sold"]
    .sort_values(ascending=False)
)

# 9. Save analysis results
item_summary.to_csv(
    "dataset/item_performance.csv", index=False
)

daily_summary.to_csv(
    "dataset/daily_sales_summary.csv", index=False
)

day_summary.to_csv(
    "dataset/weekday_weekend_analysis.csv", index=False
)

print("\nAnalysis files saved inside the dataset folder.")
print("\n========== EDA COMPLETED SUCCESSFULLY ==========")
