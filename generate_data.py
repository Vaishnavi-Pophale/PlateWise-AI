
from pathlib import Path
import numpy as np
import pandas as pd

# Project directory
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
DATA_DIR.mkdir(exist_ok=True)

# Reproducible random data
np.random.seed(42)

# Food menu
menu = {
    "Veg Biryani": ("Rice", 120),
    "Chicken Biryani": ("Rice", 180),
    "Masala Dosa": ("Breakfast", 80),
    "Paneer Tikka": ("Starter", 160),
    "Veg Burger": ("Fast Food", 100),
    "Pasta": ("Fast Food", 140),
    "Cold Coffee": ("Beverage", 90),
    "Lemon Soda": ("Beverage", 50)
}

dates = pd.date_range(
    start="2023-01-01",
    end="2025-12-31",
    freq="D"
)

records = []

for current_date in dates:

    day = current_date.dayofweek
    month = current_date.month

    weekend = 1 if day >= 5 else 0

    temperature = (
        27 + 7 * np.sin((month - 3) / 12 * 2 * np.pi)
        + np.random.normal(0, 2.8)
    )

    rainfall = (
        max(0, np.random.gamma(1.4, 3))
        if month in [6, 7, 8, 9]
        else max(0, np.random.gamma(0.5, 1.2))
    )

    for item, (category, price) in menu.items():

        promotion = np.random.choice([0, 1], p=[0.84, 0.16])

        demand = 34

        if weekend:
            demand *= 1.18

        if promotion:
            demand *= 1.22

        if category == "Beverage":
            demand *= 1 + 0.012 * (temperature - 27)
        else:
            demand *= 1 - 0.004 * (temperature - 27)

        demand *= max(0.5, 1 - 0.012 * rainfall)

        units_sold = max(
            2,
            int(round(demand + np.random.normal(0, 5)))
        )

        prepared_quantity = int(
            units_sold * np.random.uniform(1.08, 1.20)
        )

        waste_qty = max(
            0,
            prepared_quantity - units_sold
        )

        records.append({
            "date": current_date.date(),
            "item": item,
            "category": category,
            "day_of_week": day,
            "is_weekend": weekend,
            "month": month,
            "temperature": round(temperature, 2),
            "rainfall": round(rainfall, 2),
            "price": price,
            "promotion": promotion,
            "units_sold": units_sold,
            "prepared_quantity": prepared_quantity,
            "waste_qty": waste_qty,
            "revenue": units_sold * price
        })

df = pd.DataFrame(records)

output_path = DATA_DIR / "food_sales.csv"

df.to_csv(output_path, index=False)

print("Dataset generated successfully!")
print("Total records:", len(df))
print("Dataset saved at:", output_path)

print(df.head())
