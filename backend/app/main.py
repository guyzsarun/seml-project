from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AuthRequest(BaseModel):
    email: str
    password: str


class PredictRequest(BaseModel):
    Age: int = Field(gt=0)
    Sex: Literal["M", "F"]
    ChestPainType: Literal["ASY", "NAP", "ATA", "TA"]
    RestingBP: int = Field(gt=0)
    Cholesterol: int = Field(gt=0)
    FastingBS: Literal[0, 1]
    RestingECG: Literal["Normal", "LVH", "ST"]
    MaxHR: int = Field(gt=0)
    ExerciseAngina: Literal["Y", "N"]
    Oldpeak: float


@app.get("/")
def root():
    return {"message": "Backend is running"}


@app.get("/api/v1/auth/health")
def auth_health():
    return {"status": "ok"}


@app.post("/api/v1/auth/login")
def login(req: AuthRequest):
    return {
        "name": "Demo User",
        "email": req.email,
        "token": "demo-token"
    }


@app.post("/api/v1/auth/register")
def register(req: AuthRequest):
    return {
        "name": "Demo User",
        "email": req.email,
        "token": "demo-token"
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    # mock response for frontend-backend integration first
    risk = "high_risk" if (
        req.Age >= 55
        or req.ChestPainType == "ASY"
        or req.ExerciseAngina == "Y"
        or req.Oldpeak > 1.0
    ) else "low_risk"

    probability = 0.82 if risk == "high_risk" else 0.24

    return {
        "prediction": risk,
        "probability": probability,
        "risk_label": "High Risk" if risk == "high_risk" else "Low Risk",
        "message": "This system is a decision support prototype, not a clinical diagnosis tool."
    }


@app.get("/api/health")
def predict_health():
    return {"status": "ok", "service": "prediction-api"}