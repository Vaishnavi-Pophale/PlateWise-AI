
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ------------------------------------------------
# 1. LOAD FEATURE-ENGINEERED DATA
# ------------------------------------------------

DATA_PATH = Path("dataset/feature_engineered.csv")

df = pd.read_csv(DATA_PATH)
df["date"] = pd.to_datetime(df["date"])

df = df.sort_values("date").reset_index(drop=True)

TARGET = "units_sold"

# Exclude date and target from model inputs.
# Keep item/category as categorical features.
categorical_features = ["item", "category"]

numerical_features = [
    column for column in df.select_dtypes(include="number").columns
    if column != TARGET
]

feature_columns = categorical_features + numerical_features

X = df[feature_columns]
y = df[TARGET]

print("Dataset loaded successfully!")
print("Total records:", len(df))
print("Number of features:", len(feature_columns))


# ------------------------------------------------
# 2. CHRONOLOGICAL TRAIN-TEST SPLIT
# ------------------------------------------------

# Use the earliest 80% of dates for training
# and the latest 20% for testing.

unique_dates = sorted(df["date"].unique())

split_position = int(len(unique_dates) * 0.80)
split_date = unique_dates[split_position]

train_mask = df["date"] < split_date
test_mask = df["date"] >= split_date

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

test_data = df.loc[test_mask, ["date", "item"]].copy()

print("\n========== DATA SPLIT ==========")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Testing starts from:", pd.Timestamp(split_date).date())


# ------------------------------------------------
# 3. PREPROCESSING
# ------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)


# ------------------------------------------------
# 4. DEFINE MACHINE LEARNING MODELS
# ------------------------------------------------

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=18,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=200,
        max_depth=18,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}


# ------------------------------------------------
# 5. TRAIN AND EVALUATE MODELS
# ------------------------------------------------

results = []
trained_models = {}

for name, algorithm in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", algorithm)
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 4)
    })

    trained_models[name] = pipeline

    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 4))


# ------------------------------------------------
# 6. COMPARE MODELS
# ------------------------------------------------

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("MAE").reset_index(drop=True)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Select the model with the lowest MAE
best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)


# ------------------------------------------------
# 7. SAVE MODEL AND RESULTS
# ------------------------------------------------

Path("models").mkdir(exist_ok=True)
Path("dataset").mkdir(exist_ok=True)

joblib.dump(best_model, "models/best_model.joblib")

results_df.to_csv(
    "dataset/model_comparison.csv",
    index=False
)

# Save test predictions for later analysis
best_predictions = best_model.predict(X_test)

test_data["actual_sales"] = y_test.values
test_data["predicted_sales"] = best_predictions.round(2)
test_data["absolute_error"] = (
    test_data["actual_sales"] -
    test_data["predicted_sales"]
).abs().round(2)

test_data.to_csv(
    "dataset/model_predictions.csv",
    index=False
)

# Save model information
metadata = {
    "best_model": best_model_name,
    "features": feature_columns,
    "target": TARGET,
    "split_date": str(pd.Timestamp(split_date).date()),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "dataset_type": "Synthetic demonstration data"
}

with open("models/model_metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)

print("\n========== TRAINING COMPLETED ==========")
print("Best model saved: models/best_model.joblib")
print("Comparison saved: dataset/model_comparison.csv")
print("Predictions saved: dataset/model_predictions.csv")
print("Metadata saved: models/model_metadata.json")
