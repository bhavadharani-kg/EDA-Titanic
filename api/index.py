
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_FILE = BASE_DIR / "models" / "best_titanic_model.pkl"


# Load machine learning model
if not MODEL_FILE.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")

model = joblib.load(MODEL_FILE)


# Create FastAPI application
app = FastAPI(
    title="Titanic Survival Prediction API",
    description="Predict Titanic passenger survival using machine learning.",
    version="1.0.0"
)


# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Passenger input validation
class Passenger(BaseModel):
    pclass: int = Field(ge=1, le=3)
    sex: str
    age: float = Field(ge=0, le=100)
    sibsp: int = Field(ge=0)
    parch: int = Field(ge=0)
    fare: float = Field(ge=0)
    embarked: str
    alone: int = Field(ge=0, le=1)


# API health check
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


# Titanic survival prediction
@app.post("/predict")
def predict_survival(passenger: Passenger):
    try:
        input_data = pd.DataFrame([{
            "pclass": passenger.pclass,
            "sex": passenger.sex.lower(),
            "age": passenger.age,
            "sibsp": passenger.sibsp,
            "parch": passenger.parch,
            "fare": passenger.fare,
            "embarked": passenger.embarked.upper(),
            "alone": passenger.alone
        }])

        prediction = int(model.predict(input_data)[0])

        probability = model.predict_proba(input_data)[0]
        classes = list(model.classes_)

        survival_probability = float(
            probability[classes.index(1)]
        )

        return {
            "prediction": prediction,
            "result": (
                "Survived" if prediction == 1
                else "Did not survive"
            ),
            "survival_probability": round(
                survival_probability * 100, 2
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )



