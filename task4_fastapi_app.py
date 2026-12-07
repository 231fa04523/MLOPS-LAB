import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "models/final_pipeline.joblib")

app = FastAPI(
    title="Industrial Air Compressor Shutdown Prediction API",
    description="Task 4 (Part B): FastAPI Serving Endpoint with /health and /predict",
    version="1.0.0",
)


class CompressorTelemetry(BaseModel):
    discharge_pressure: float = Field(..., ge=0.0, le=20.0, description="Discharge pressure in bar")
    motor_temperature: float = Field(..., ge=0.0, le=150.0, description="Motor temperature in C")
    vibration: float = Field(..., ge=0.0, description="Vibration in mm/s (rejects negative values)")
    duty_cycle: float = Field(..., ge=0.0, le=100.0, description="Duty cycle % (rejects > 100%)")
    days_since_service: int = Field(..., ge=0, description="Days since service (>= 0)")
    filter_pressure_drop: float = Field(..., ge=0.0, description="Filter pressure drop in bar")
    cooling_airflow: float = Field(..., ge=0.0, le=100.0, description="Cooling airflow %")
    standby_compressor: int = Field(..., ge=0, le=1, description="Standby compressor (0 or 1)")


@app.get("/health")
def health_check():
    model_loaded = os.path.exists(MODEL_PATH)
    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_artifact_present": model_loaded,
        "model_path": MODEL_PATH,
    }


@app.post("/predict")
def predict_operation(payload: CompressorTelemetry):
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=503, detail=f"Model not found at {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    input_df = pd.DataFrame([payload.model_dump()])
    pred = int(model.predict(input_df)[0])
    prob = float(model.predict_proba(input_df)[0][1])

    return {
        "prediction": pred,
        "status": "Shutdown Risk" if pred == 1 else "Normal Operation",
        "shutdown_probability": round(prob, 4),
    }
