# SEML Project - Heart Disease Prediction Pipeline
[![Docker Build](https://github.com/guyzsarun/seml-project/actions/workflows/docker-build.yml/badge.svg)](https://github.com/guyzsarun/seml-project/actions/workflows/docker-build.yml)

## 🏗️ Architecture Overview

This project consists of five main components working together to provide an end-to-end ML solution:

- **Airflow**: Orchestrates ML workflows and pipelines
- **MLflow**: Tracks experiments, models, and artifacts
- **MLflow Serving**: Deploys and serves trained models
- **Frontend**: React-based user interface for predictions
- **Backend**: FastAPI service for prediction API

## 📦 Components & Ports

| Component | Description | Port | Access URL |
|-----------|-------------|------|------------|
| Airflow Webserver | Workflow orchestration UI | 8080 | http://localhost:8080 |
| MLflow | Experiment tracking & model registry | 5005 | http://localhost:5005 |
| MLflow Serving | Model inference API | 5006 | http://localhost:5006 |
| Frontend | React web application | 5173 | http://localhost:5173 |
| Backend | FastAPI prediction service | 8000 | http://localhost:8000 |

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- Node.js & npm (v16 or higher)
- Python 3.8+ (for backend)

### Step 1: Start ML Infrastructure (Docker)

Start Airflow and MLflow services:

```bash
docker-compose up -d
```

This will start:
- Airflow Webserver (http://localhost:8080)
- Airflow Scheduler
- MLflow Tracking Server (http://localhost:5005)

**Default Credentials:**
- Airflow: `admin` / `admin`

### Step 2: Start Model Serving (Optional)

If you want to deploy and serve a trained model:

```bash
docker-compose -f docker-compose-serving.yml up -d
```

This starts the MLflow model serving service on port 5006.

**Note:** Update the `MODEL_ARTIFACT_PATH` environment variable in `docker-compose-serving.yml` to point to your trained model artifact.

### Step 3: Start Frontend

Navigate to the frontend directory and start the development server:

```bash
cd frontend
npm install
npm run dev
```

The frontend will be available at http://localhost:5173

### Step 4: Start Backend

Install FastAPI and uvicorn, then start the backend server:

```bash
# Install dependencies
pip install fastapi uvicorn

# Run from project root
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

The backend API will be available at http://localhost:8000

## 📁 Project Structure

```
seml-project/
├── airflow/                    # Airflow DAGs and configurations
│   ├── dags/                  # Workflow definitions
│   │   ├── my_dag.py         # Main ML pipeline DAG
│   │   ├── heart_gridsearch_dag.py  # Grid search pipeline
│   │   └── src/              # Pipeline source code
│   ├── logs/                  # Airflow execution logs
│   └── db/                    # SQLite database
├── backend/                    # FastAPI backend service
│   └── app/
│       └── main.py            # API endpoints
├── frontend/                   # React frontend application
│   ├── src/                   # React components and pages
│   └── public/                # Static assets
├── mlflow/                     # MLflow artifacts and models
│   ├── artifacts/             # Model artifacts
│   └── db/                    # MLflow database
├── data/                       # Training, test, and DVC-tracked data assets
│   ├── raw/                   # Raw datasets used by the pipelines
│   ├── dvc/                   # DVC metadata for tracked raw datasets
│   └── snapshots/             # Versioned reference dataset snapshots
├── docker-compose.yml          # Main services configuration
├── docker-compose-serving.yml  # Model serving configuration
└── requirements.txt            # Python dependencies
```

## 🔄 Workflow

1. **Data Pipeline**: Airflow DAGs orchestrate data preprocessing and model training
2. **Experiment Tracking**: MLflow logs metrics, parameters, and models
3. **Model Selection**: Best performing models are registered in MLflow
4. **Model Serving**: Selected models are deployed via MLflow serving
5. **Prediction Interface**: Users interact through the React frontend
6. **API Layer**: FastAPI backend handles prediction requests

## 🛠️ Development

### Running Airflow DAGs

1. Access Airflow UI at http://localhost:8080
2. Enable the desired DAG
3. Trigger manually or wait for scheduled runs
4. Monitor execution in the Airflow interface

### Viewing Experiments

1. Access MLflow UI at http://localhost:5005
2. Browse experiments, runs, and models
3. Compare metrics and parameters
4. Register models for deployment

### Making Predictions

1. Ensure all services are running
2. Open the frontend at http://localhost:5173
3. Register/login (demo mode)
4. Navigate to the prediction page
5. Enter patient data and get predictions

## 🧪 API Endpoints

### Backend (port 8000)

- `GET /` - Health check
- `GET /api/health` - Prediction service health
- `GET /api/v1/auth/health` - Auth service health
- `POST /api/v1/auth/login` - User login
- `POST /api/v1/auth/register` - User registration
- `POST /api/predict` - Heart disease prediction

### MLflow Serving (port 5006)

- `POST /invocations` - Model inference endpoint

## 🛑 Stopping Services

### Stop Docker services:
```bash
docker-compose down
docker-compose -f docker-compose-serving.yml down
```

### Stop Frontend & Backend:
- Press `Ctrl+C` in their respective terminal windows
