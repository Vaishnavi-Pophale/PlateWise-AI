
from flask import Flask, jsonify, request, render_template
import pandas as pd
import numpy as np
import joblib
import json
import math

from flask import (
    Flask,
    jsonify,
    request,
    render_template,
    make_response
)

import io

from pathlib import Path

# ------------------------------------------------
# 1. INITIALIZE FLASK APPLICATION
# ------------------------------------------------

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"
DATA_PATH = BASE_DIR / "dataset" / "food_sales.csv"


# ------------------------------------------------
# 2. LOAD MODEL AND DATA
# ------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Trained model not found. Run python train_model.py first."
    )

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        "Model metadata not found. Run python train_model.py first."
    )

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Food sales dataset not found. Run python generate_data.py first."
    )

model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r") as file:
    metadata = json.load(file)

df = pd.read_csv(DATA_PATH)
df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(["item", "date"]).reset_index(drop=True)

FEATURE_COLUMNS = metadata["features"]

print("PlateWise AI backend loaded successfully!")
print("Selected model:", metadata["best_model"])


# ------------------------------------------------
# 3. HOME ROUTE
# ------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# ------------------------------------------------
# 4. HEALTH CHECK API
# ------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health():

    return jsonify({
        "status": "success",
        "message": "PlateWise AI backend is working!",
        "model": metadata["best_model"],
        "dataset_type": metadata["dataset_type"]
    })


# ------------------------------------------------
# 5. GET MENU ITEMS API
# ------------------------------------------------

@app.route("/api/items", methods=["GET"])
def get_items():

    items = (
        df[["item", "category"]]
        .drop_duplicates()
        .sort_values("item")
    )

    result = items.to_dict(orient="records")

    return jsonify({
        "status": "success",
        "total_items": len(result),
        "items": result
    })


# ------------------------------------------------
# 6. DASHBOARD SUMMARY API
# ------------------------------------------------

@app.route("/api/summary", methods=["GET"])
def get_summary():

    total_sales = int(df["units_sold"].sum())
    total_prepared = int(df["prepared_quantity"].sum())
    total_waste = int(df["waste_qty"].sum())
    total_revenue = round(float(df["revenue"].sum()), 2)

    waste_percentage = (
        total_waste / total_prepared * 100
        if total_prepared > 0 else 0
    )

    return jsonify({
        "status": "success",
        "total_sales": total_sales,
        "total_prepared": total_prepared,
        "total_waste": total_waste,
        "total_revenue": total_revenue,
        "waste_percentage": round(waste_percentage, 2),
        "dataset_type": "Synthetic demonstration data"
    })


# ------------------------------------------------
# 7. BUILD FEATURES FOR FUTURE DEMAND PREDICTION
# ------------------------------------------------

def create_prediction_features(item, price, temperature,
                               rainfall, promotion):

    item_history = df[df["item"] == item].sort_values("date")

    if len(item_history) < 30:
        raise ValueError(
            "Not enough historical records for this food item."
        )

    # Forecast the day immediately after the latest dataset date
    latest_date = df["date"].max()
    forecast_date = latest_date + pd.Timedelta(days=1)

    category = item_history.iloc[-1]["category"]

    previous_sales = item_history["units_sold"]

    # Date features
    day_of_week = forecast_date.weekday()
    month = forecast_date.month

    features = {
        "item": item,
        "category": category,

        "day_of_week": day_of_week,
        "is_weekend": int(day_of_week >= 5),
        "month": month,

        "temperature": temperature,
        "rainfall": rainfall,
        "price": price,
        "promotion": int(promotion),

        "year": forecast_date.year,
        "day": forecast_date.day,
        "quarter": forecast_date.quarter,
        "day_of_year": forecast_date.dayofyear,

        "day_sin": np.sin(2 * np.pi * day_of_week / 7),
        "day_cos": np.cos(2 * np.pi * day_of_week / 7),

        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),

        "lag_1": previous_sales.iloc[-1],
        "lag_7": previous_sales.iloc[-7],
        "lag_14": previous_sales.iloc[-14],

        "rolling_mean_7": previous_sales.tail(7).mean(),
        "rolling_mean_30": previous_sales.tail(30).mean(),
        "rolling_std_7": previous_sales.tail(7).std()
    }

    # Keep exactly the same input columns and order used in training
    input_data = pd.DataFrame(
        [[features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    return input_data, forecast_date, item_history


# ------------------------------------------------
# 8. FOOD DEMAND PREDICTION API
# ------------------------------------------------

@app.route("/api/predict", methods=["POST"])
def predict_demand():

    try:
        data = request.get_json(silent=True) or {}

        item = data.get("item")

        if not item:
            return jsonify({
                "status": "error",
                "message": "Please select a food item."
            }), 400

        if item not in df["item"].unique():
            return jsonify({
                "status": "error",
                "message": "Selected food item does not exist."
            }), 400

        item_history = df[df["item"] == item].sort_values("date")

        # Use historical values when optional inputs are not provided
        price = float(data.get(
            "price", item_history["price"].median()
        ))

        temperature = float(data.get(
            "temperature", item_history["temperature"].tail(30).mean()
        ))

        rainfall = float(data.get(
            "rainfall", item_history["rainfall"].tail(30).mean()
        ))

        promotion = data.get("promotion", 0)

        if isinstance(promotion, bool):
            promotion = int(promotion)
        else:
            promotion = int(promotion)

        if promotion not in [0, 1]:
            raise ValueError("Promotion must be 0 or 1.")

        if price <= 0:
            raise ValueError("Price must be greater than zero.")

        if temperature < -50 or temperature > 60:
            raise ValueError("Temperature is outside the allowed range.")

        if rainfall < 0:
            raise ValueError("Rainfall cannot be negative.")

        # Create model inputs
        X_input, forecast_date, item_history = (
            create_prediction_features(
                item,
                price,
                temperature,
                rainfall,
                promotion
            )
        )

        # Predict food demand
        prediction = float(model.predict(X_input)[0])

        predicted_demand = max(0, int(round(prediction)))

        # Preparation recommendation:
        # Add a 10% safety buffer to predicted demand
        recommended_quantity = math.ceil(
            predicted_demand * 1.10
        )

        estimated_surplus = max(
            0, recommended_quantity - predicted_demand
        )

        # Historical waste rate for the selected item
        historical_prepared = item_history["prepared_quantity"].sum()
        historical_waste = item_history["waste_qty"].sum()

        historical_waste_rate = (
            historical_waste / historical_prepared * 100
            if historical_prepared > 0 else 0
        )

        # Risk category based on historical waste rate
        if historical_waste_rate < 5:
            waste_risk = "Low"
        elif historical_waste_rate < 15:
            waste_risk = "Medium"
        else:
            waste_risk = "High"

        return jsonify({
            "status": "success",
            "forecast_date": str(forecast_date.date()),
            "item": item,
            "predicted_demand": predicted_demand,
            "recommended_preparation": recommended_quantity,
            "estimated_buffer": estimated_surplus,
            "historical_waste_rate": round(
                historical_waste_rate, 2
            ),
            "waste_risk": waste_risk,
            "model_used": metadata["best_model"],
            "note": (
                "Demand forecast and preparation buffer are model-based "
                "and heuristic estimates. Waste risk uses historical "
                "synthetic data."
            )
        })

    except (ValueError, TypeError) as error:

        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception as error:

        return jsonify({
            "status": "error",
            "message": "Prediction failed: " + str(error)
        }), 500

@app.route("/api/trends", methods=["GET"])
def get_trends():

    daily = (
        df.groupby("date")
        .agg(
            sales=("units_sold", "sum"),
            waste=("waste_qty", "sum"),
            revenue=("revenue", "sum")
        )
        .reset_index()
        .sort_values("date")
        .tail(30)
    )

    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")

    return jsonify({
        "status": "success",
        "trends": daily.to_dict(orient="records")
    })


# ================================================
# STAGE 8 - ADVANCED ANALYTICS BACKEND
# ================================================

def get_filtered_data():

    filtered = df.copy()

    start_date = request.args.get("start_date")
    end_date = request.args.get("end_date")
    category = request.args.get("category")
    item = request.args.get("item")

    if start_date:
        start = pd.to_datetime(start_date, errors="raise")
        filtered = filtered[filtered["date"] >= start]

    if end_date:
        end = pd.to_datetime(end_date, errors="raise")
        filtered = filtered[filtered["date"] <= end]

    if start_date and end_date and start > end:
        raise ValueError("Start date cannot be after end date.")

    if category and category != "All":
        filtered = filtered[filtered["category"] == category]

    if item and item != "All":
        filtered = filtered[filtered["item"] == item]

    return filtered


# ================================================
# 1. FILTER OPTIONS
# ================================================

@app.route("/api/advanced/filters", methods=["GET"])
def advanced_filters():

    return jsonify({
        "status": "success",
        "categories": sorted(
            df["category"].dropna().unique().tolist()
        ),
        "items": sorted(
            df["item"].dropna().unique().tolist()
        ),
        "minimum_date": str(df["date"].min().date()),
        "maximum_date": str(df["date"].max().date())
    })


# ================================================
# 2. ADVANCED OVERVIEW
# ================================================

@app.route("/api/advanced/overview", methods=["GET"])
def advanced_overview():

    try:

        data = get_filtered_data()

        sales = int(data["units_sold"].sum())
        revenue = round(float(data["revenue"].sum()), 2)
        waste = int(data["waste_qty"].sum())
        prepared = int(data["prepared_quantity"].sum())

        waste_rate = (
            waste / prepared * 100
            if prepared > 0 else 0
        )

        daily = (
            data.groupby("date")
            .agg(
                sales=("units_sold", "sum"),
                revenue=("revenue", "sum"),
                waste=("waste_qty", "sum")
            )
            .reset_index()
            .sort_values("date")
        )

        daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")

        return jsonify({
            "status": "success",
            "total_sales": sales,
            "total_revenue": revenue,
            "total_waste": waste,
            "total_prepared": prepared,
            "waste_percentage": round(waste_rate, 2),
            "daily_trends": daily.to_dict(orient="records")
        })

    except (ValueError, TypeError) as error:

        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400


# ================================================
# 3. FOOD ITEM PERFORMANCE
# ================================================

@app.route("/api/advanced/item-performance", methods=["GET"])
def item_performance():

    try:

        data = get_filtered_data()

        performance = (
            data.groupby(["item", "category"])
            .agg(
                total_sales=("units_sold", "sum"),
                total_revenue=("revenue", "sum"),
                total_waste=("waste_qty", "sum"),
                total_prepared=("prepared_quantity", "sum"),
                average_price=("price", "mean"),
                active_days=("date", "nunique")
            )
            .reset_index()
        )

        performance["waste_percentage"] = np.where(
            performance["total_prepared"] > 0,
            (
                performance["total_waste"] /
                performance["total_prepared"]
            ) * 100,
            0
        )

        performance["average_daily_sales"] = np.where(
            performance["active_days"] > 0,
            performance["total_sales"] /
            performance["active_days"],
            0
        )

        numeric_columns = [
            "total_revenue",
            "average_price",
            "waste_percentage",
            "average_daily_sales"
        ]

        performance[numeric_columns] = (
            performance[numeric_columns].round(2)
        )

        performance = performance.sort_values(
            "total_sales",
            ascending=False
        )

        result = performance.replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0)

        return jsonify({
            "status": "success",
            "total_items": len(result),

            "items": result.to_dict(orient="records"),

            "top_selling": (
                result.sort_values(
                    "total_sales", ascending=False
                ).head(5).to_dict(orient="records")
            ),

            "highest_waste": (
                result.sort_values(
                    "waste_percentage", ascending=False
                ).head(5).to_dict(orient="records")
            )
        })

    except (ValueError, TypeError) as error:

        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400


# ================================================
# 4. DOWNLOAD FILTERED DATA AS CSV
# ================================================

@app.route("/api/advanced/export", methods=["GET"])
def export_analytics():

    try:

        data = get_filtered_data()

        csv_data = data.to_csv(index=False)

        response = make_response(csv_data)

        response.headers["Content-Type"] = "text/csv"

        response.headers["Content-Disposition"] = (
            "attachment; filename=platewise_analytics.csv"
        )

        return response

    except (ValueError, TypeError) as error:

        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

# ------------------------------------------------
# 9. RUN FLASK APPLICATION
# ------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)
