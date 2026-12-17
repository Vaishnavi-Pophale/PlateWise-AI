# PlateWise AI – Redesigned Dashboard

This package keeps the original Flask backend, ML model, and datasets, and replaces the frontend with a responsive pastel analytics dashboard.

## Step 1 – Extract
Extract this ZIP. Open the `PlateWise-AI` folder in VS Code.

## Step 2 – Create and activate a virtual environment (Windows PowerShell)
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```
If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
venv\Scripts\Activate.ps1
```

## Step 3 – Install packages
```powershell
pip install -r requirements.txt
```

## Step 4 – Check required project files
Confirm these files exist:
- `models/best_model.joblib`
- `models/model_metadata.json`
- `dataset/food_sales.csv`

The original trained model and data are included. Do not delete them.

## Step 5 – Run the app
```powershell
python app.py
```
Open the local URL printed by Flask (normally http://127.0.0.1:5000).

## What changed
- `templates/index.html`: redesigned dashboard layout and sections.
- `static/style.css`: responsive pastel dashboard theme.
- `static/script.js`: API integration, Chart.js charts, filters, rankings, table search, CSV export and prediction interactions.

## Notes
- The source dataset in this project is synthetic demonstration data, not live restaurant transactions.
- The revenue/category charts and advanced analytics use the existing Flask API routes.
- Chart.js and Google Fonts load from CDNs, so an internet connection is needed for those assets.
- Do not run `generate_data.py` or `train_model.py` unless you intentionally want to regenerate data or retrain the model.
