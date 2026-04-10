import datetime
import joblib
import numpy as np
import pandas as pd
import requests
import os
from typing import Literal
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, Column, Integer, String, DateTime, ForeignKey, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from passlib.context import CryptContext
from jose import JWTError, jwt
import uuid

# --- 1. CONFIGURATION ---
SECRET_KEY = "BOSS_HEART_DISEASE_SECURE"
ALGORITHM = "HS256"
DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://postgres:yourpassword@db:5432/heart_disease_db"
)
MLFLOW_URL = os.environ.get(
    "MLFLOW_URL",
    "http://serve:5006/invocations"
)

# --- 2. DATABASE & AUTH SETUP ---
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# --- 3. DATABASE MODELS ---
class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String)
    email = Column(String, unique=True, index=True)
    hashed_password = Column(String)
    role = Column(String, default="admin")

class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, index=True)
    prediction_id = Column(String, default=lambda: str(uuid.uuid4()), unique=True, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

    # ช่องเก็บข้อมูล Input
    age = Column(Integer)
    sex = Column(String)
    chest_pain_type = Column(String)
    resting_bp = Column(Integer)
    cholesterol = Column(Integer)
    fasting_bs = Column(Integer)
    resting_ecg = Column(String)
    max_hr = Column(Integer)
    exercise_angina = Column(String)
    oldpeak = Column(Float)
    st_slope = Column(String)


    prediction_result = Column(Integer)


Base.metadata.create_all(bind=engine)

# --- 4. HELPERS ---
def get_db():
    db = SessionLocal()
    try: yield db
    finally: db.close()

def get_password_hash(password): return pwd_context.hash(password)
def verify_password(plain, hashed): return pwd_context.verify(plain, hashed)

def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.datetime.utcnow() + datetime.timedelta(minutes=120)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

# --- 5. APP SETUP ---
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


try:
    imputer = joblib.load("imputer.pkl")
    scaler = joblib.load("scaler.pkl")
    print("Loaded imputer.pkl and scaler.pkl successfully!")
except Exception as e:
    print(f"Warning: {e}")

# --- 6. SCHEMAS ---
class UserRegister(BaseModel):
    name: str; email: str; password: str; role: str = "admin"

class UserLogin(BaseModel):
    email: str; password: str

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
    ST_Slope: Literal["Up", "Flat", "Down"]

# --- 7. ENDPOINTS ---
# ==========================================
# Health Check Endpoints
# ==========================================
@app.get("/")
def read_root():
    return {"status": "ok", "message": "Heart Disease Prediction API is running"}

@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "prediction_service", "database": "connected"}

@app.get("/api/v1/auth/health")
def auth_health():
    return {"status": "ok", "service": "auth_service"}
# ==========================================


@app.post("/api/v1/auth/register")
def register(user: UserRegister, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == user.email).first():
        raise HTTPException(status_code=400, detail="Email already exists")
    new_user = User(
        name=user.name, email=user.email,
        hashed_password=get_password_hash(user.password), role=user.role
    )
    db.add(new_user); db.commit()
    return {"message": "User created", "name": new_user.name}

@app.post("/api/v1/auth/login")
def login(user: UserLogin, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.email == user.email).first()
    if not db_user or not verify_password(user.password, db_user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = create_access_token(data={"sub": db_user.email, "id": db_user.id})
    return {
        "access_token": token,
        "token_type": "bearer",
        "name": db_user.name,
        "email": db_user.email
    }


@app.post("/api/predict")
def predict_single(req: PredictRequest, token: str, db: Session = Depends(get_db)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("id")
    except:
        raise HTTPException(status_code=401, detail="Please log in first")

    try:
        #Pre-processing
        df = pd.DataFrame([{
            "Age": req.Age, "RestingBP": req.RestingBP,
            "Cholesterol": req.Cholesterol, "MaxHR": req.MaxHR, "Oldpeak": req.Oldpeak
        }])
        df['Cholesterol'] = df['Cholesterol'].replace(0, np.nan)
        df[['Cholesterol']] = imputer.transform(df[['Cholesterol']])
        num_cols = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
        df[num_cols] = scaler.transform(df[num_cols])

        # Mapping & One-Hot
        model_input = [
            df['Age'][0],
            (1 if req.Sex == 'M' else 0),
            df['RestingBP'][0],
            df['Cholesterol'][0],
            req.FastingBS,
            df['MaxHR'][0],
            (1 if req.ExerciseAngina == 'Y' else 0),
            df['Oldpeak'][0],
            (1 if req.ChestPainType == 'ATA' else 0),
            (1 if req.ChestPainType == 'NAP' else 0),
            (1 if req.ChestPainType == 'TA' else 0),
            (1 if req.RestingECG == 'Normal' else 0),
            (1 if req.RestingECG == 'ST' else 0),
            (1 if req.ST_Slope == 'Flat' else 0),
            (1 if req.ST_Slope == 'Up' else 0)
        ]

        # Connect MLflow
        response = requests.post(MLFLOW_URL, json={"inputs": [model_input]})
        response.raise_for_status()
        prediction_result = response.json().get("predictions", [0])[0]

        is_high_risk = bool(prediction_result == 1)
        new_log = PredictionLog(
            age=req.Age, sex=req.Sex, chest_pain_type=req.ChestPainType,
            resting_bp=req.RestingBP, cholesterol=req.Cholesterol,
            fasting_bs=req.FastingBS, resting_ecg=req.RestingECG,
            max_hr=req.MaxHR, exercise_angina=req.ExerciseAngina,
            oldpeak=req.Oldpeak, st_slope=req.ST_Slope,
            prediction_result=int(prediction_result)
        )
        db.add(new_log)
        db.commit()
        db.refresh(new_log)

        return {
            "prediction_id": new_log.prediction_id,
            "prediction": "high_risk" if is_high_risk else "low_risk",
            "risk_label": "High Risk" if is_high_risk else "Low Risk",
            "raw_prediction_value": int(prediction_result)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

