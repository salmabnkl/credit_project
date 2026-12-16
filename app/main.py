from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from prometheus_fastapi_instrumentator import Instrumentator

# Initialisation de l'API
app = FastAPI(
    title="Credit Risk Prediction API",
    description="API de prediction du risque de credit",
    version="1.0.0",
)


# Chargement du modèle entraîné
MODEL_PATH = Path(__file__).resolve().parent.parent / "model.joblib"
model = joblib.load(MODEL_PATH)


# Configuration de Prometheus
Instrumentator().instrument(app).expose(app)


# Structure des données d'entrée
class CreditInput(BaseModel):
    age: float = Field(gt=0)
    income: float = Field(ge=0)
    loan_amount: float = Field(gt=0)
    credit_history: float = Field(ge=0)


# Page d'accueil
@app.get("/")
def home():
    return {
        "message": "Welcome to Credit Risk Prediction API",
        "model": type(model).__name__,
    }


# Vérification de l'état de l'API
@app.get("/health")
def health():
    return {"status": "healthy"}


# Prédiction du risque de crédit
@app.post("/predict")
def predict(data: CreditInput):

    features = pd.DataFrame(
        [
            {
                "age": data.age,
                "income": data.income,
                "loan_amount": data.loan_amount,
                "credit_history": data.credit_history,
            }
        ],
        columns=model.feature_names_in_,
    )

    prediction = int(model.predict(features)[0])

    probabilities = model.predict_proba(features)[0]

    confidence = float(probabilities[list(model.classes_).index(prediction)])

    return {
        "prediction": prediction,
        "risk": "High risk" if prediction == 1 else "Low risk",
        "confidence": round(confidence, 4),
        "model": type(model).__name__,
    }
