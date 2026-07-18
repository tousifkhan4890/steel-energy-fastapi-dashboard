from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np

app = FastAPI()

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load the saved pipeline once, when the app starts
pipeline = joblib.load("model_pipeline.joblib")
scaler = pipeline["scaler"]
pca = pipeline["pca"]
n_components_95 = pipeline["n_components_95"]
model = pipeline["model"]
feature_names = pipeline["feature_names"]


@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(request, "home.html", {})


@app.get("/dashboard")
def dashboard(request: Request):
    return templates.TemplateResponse(request, "dashboard.html", {})


@app.get("/predict")
def predict_form(request: Request):
    return templates.TemplateResponse(request, "predict.html", {"prediction": None})


@app.post("/predict")
def predict(
    request: Request,
    lagging_reactive_power: float = Form(...),
    leading_reactive_power: float = Form(...),
    co2: float = Form(...),
    lagging_power_factor: float = Form(...),
    leading_power_factor: float = Form(...),
    nsm: float = Form(...),
    hour: int = Form(...),
    month: int = Form(...),
    load_type: str = Form(...),
    week_status: str = Form(...),
    day_of_week: str = Form(...),
):
    # Compute the engineered Power_Factor_Ratio feature (same logic as Week 2)
    if lagging_power_factor == 0:
        power_factor_ratio = 0
    else:
        power_factor_ratio = leading_power_factor / lagging_power_factor

    # Build a dictionary matching every one-hot column the model expects, defaulting to 0
    row = {col: 0 for col in feature_names}

    # Fill in the numeric features directly
    row['Lagging_Current_Reactive.Power_kVarh'] = lagging_reactive_power
    row['Leading_Current_Reactive_Power_kVarh'] = leading_reactive_power
    row['CO2(tCO2)'] = co2
    row['Lagging_Current_Power_Factor'] = lagging_power_factor
    row['Leading_Current_Power_Factor'] = leading_power_factor
    row['NSM'] = nsm
    row['hour'] = hour
    row['month'] = month
    row['Power_Factor_Ratio'] = power_factor_ratio

    # Set the correct one-hot column to 1 based on dropdown selections
    # (drop_first=True was used in training, so "Light_Load", "Weekday", and "Friday"
    #  are the baseline cases - all their one-hot columns stay 0)
    if f"Load_Type_{load_type}" in row:
        row[f"Load_Type_{load_type}"] = 1

    if week_status == "Weekend":
        row["WeekStatus_Weekend"] = 1

    if f"Day_of_week_{day_of_week}" in row:
        row[f"Day_of_week_{day_of_week}"] = 1

    # Build the feature vector in the EXACT same column order used during training
    X_input = np.array([[row[col] for col in feature_names]])

    # Apply the same preprocessing pipeline: scale -> PCA -> slice to 95%-variance components
    X_scaled = scaler.transform(X_input)
    X_pca_full = pca.transform(X_scaled)
    X_pca = X_pca_full[:, :n_components_95]

    # Predict
    prediction = model.predict(X_pca)[0]

    return templates.TemplateResponse(
        request, "predict.html", {"prediction": round(float(prediction), 3)}
    )