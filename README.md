# Project-SUDARSHAN: AI-Powered Drone Traffic Management Platform

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)]
[![FastAPI](https://img.shields.io/badge/FastAPI-Production-green.svg)]
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)]
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-success.svg)]
[![ML](https://img.shields.io/badge/ML-XGBoost%20%7C%20RandomForest-orange.svg)]

A production-oriented **UAV Deconfliction, Analytics & Risk Prediction system** — transformed from a 2-file matplotlib prototype into a full-stack platform with a REST API, analytics engine, interactive dashboard, and ML risk prediction.

---

## 📊 Measured Results (10,000-flight benchmark)

| Metric | Value |
|---|---|
| Total simulated flights | **10,000** |
| Conflict-free success rate | **93.56%** |
| Conflict reduction vs baseline | **+33.6%** |
| Total conflicts detected & handled | **1,609** |
| Total reroutes applied | **216** |
| ML Risk Model R² | **0.62** (Random Forest) |
| ML RMSE | **0.041** |
| Top risk predictor | `max_conflict_severity` (79.7%) |

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   FastAPI REST API                       │
│  POST /flight  POST /simulate  POST /reroute            │
│  GET /risk-zones  GET /analytics  GET /health           │
└──────────────────────┬──────────────────────────────────┘
                       │
       ┌───────────────┼───────────────┐
       ▼               ▼               ▼
┌─────────────┐ ┌────────────┐ ┌───────────────┐
│  Routing /  │ │ Analytics  │ │  ML Pipeline  │
│Deconfliction│ │   Engine   │ │  (RF + XGBoost│
│  Engine     │ │  (pandas/  │ │  + MLflow)    │
│             │ │   numpy)   │ │               │
└──────┬──────┘ └─────┬──────┘ └───────┬───────┘
       │              │                │
       └──────────────┼────────────────┘
                      ▼
              ┌───────────────┐
              │  SQLite / PG  │
              │  (SQLAlchemy) │
              └───────┬───────┘
                      │
              ┌───────▼───────┐
              │  Plotly Dash  │
              │  Dashboard    │
              └───────────────┘
```

### Module layout

```
src/
├── api/            FastAPI app — all endpoints, Pydantic schemas
├── analytics/      pandas/numpy analytics engine
├── dashboard/      Plotly Dash interactive dashboard
├── database/       SQLAlchemy ORM models, SQLite/PostgreSQL
├── ml/             Risk prediction (RF + XGBoost + MLflow)
├── models.py       Pure domain dataclasses (no framework deps)
├── routing/        Deconfliction engine — trajectory, conflicts, rerouting
├── simulation/     Bulk flight simulator (10k+ flights)
└── tests/          Unit + integration tests (40 tests, 100% pass)
```

---

## 🚀 Quick start

### 1. Install

```bash
git clone https://github.com/Atharva-khetale/Project-SUDARSHAN.git
cd Project-SUDARSHAN
pip install -r requirements.txt
```

### 2. Seed database & train model

```bash
python scripts/seed_and_train.py
```

This will:
- Create the SQLite database
- Run 10,000 simulated UAV flights
- Train the risk prediction model (RF + XGBoost)
- Log experiment metrics to MLflow

### 3. Start the API

```bash
uvicorn src.api.app:app --reload --port 8000
```

Interactive docs → http://localhost:8000/docs

### 4. Start the dashboard

```bash
python -m src.dashboard.app
```

Dashboard → http://localhost:8050

### 5. Run tests

```bash
PYTHONPATH=. python -m pytest src/tests/ -v
```

---

## 🐳 Docker

```bash
# Start API + dashboard
docker-compose up -d

# Seed the DB (one-time)
docker-compose --profile seed run seed
```

---

## 📡 API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness + readiness check |
| `/flight` | POST | Register a flight plan |
| `/simulate` | POST | Full deconfliction simulation |
| `/reroute` | POST | Altitude-based rerouting |
| `/risk-zones` | GET | Aggregated conflict hotspot map |
| `/analytics` | GET | Full analytics summary + KPIs |
| `/timeseries` | GET | Hourly traffic time-series |
| `/heatmap` | GET | Conflict density data |
| `/predict-risk` | POST | ML risk score prediction |
| `/train-model` | POST | Trigger async model training |
| `/bulk-simulate` | POST | Run large-scale simulation |

### Example: simulate a flight

```bash
curl -X POST http://localhost:8000/simulate \
  -H "Content-Type: application/json" \
  -d '{
    "primary": {
      "drone_id": "my_drone",
      "waypoints": [
        {"x": 0, "y": 0, "z": 0, "t": 0},
        {"x": 100, "y": 100, "z": 50, "t": 20}
      ],
      "max_speed": 10, "priority": 1
    },
    "background": [],
    "safety_buffer": 15,
    "apply_reroute": true
  }'
```

---

## 🧪 Testing

40 tests across 2 suites:

- **Unit tests** (`test_deconfliction.py`) — 23 tests covering trajectory, conflict detection, rerouting, risk scoring, domain models
- **Integration tests** (`test_api.py`) — 17 tests covering all API endpoints end-to-end

```bash
PYTHONPATH=. python -m pytest src/tests/ -v --tb=short
```

---

## 🤖 ML Pipeline

**Features used:**

| Feature | Importance |
|---|---|
| max_conflict_severity | 79.7% |
| min_conflict_distance | 14.0% |
| conflicts_detected | 1.3% |
| num_conflict_events | ~1% |
| travel_time, distance, efficiency, ... | ~4% |

**Models:**
- Random Forest (100 trees, max_depth=8)
- XGBoost (200 estimators, lr=0.05)

**MLflow tracking:** All experiments logged to `mlflow.db`. View with:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## ⚙️ Configuration

| Env var | Default | Description |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./uav_platform.db` | DB connection string |
| `MODELS_DIR` | `./models` | Path to saved models |
| `MLFLOW_TRACKING_URI` | `sqlite:///./mlflow.db` | MLflow backend |
| `API_BASE_URL` | `http://localhost:8000` | API URL for dashboard |

---

## 🔄 CI/CD

GitHub Actions pipeline (`.github/workflows/ci.yml`):

1. **Lint** — flake8
2. **Unit tests** — deconfliction engine
3. **Integration tests** — all API endpoints
4. **Smoke simulation** — 500 flights in CI
5. **Model training** — trains + validates R² > -1
6. **Docker build** — builds + health checks image (main branch only)

---

## 📁 Original project

The original `task_main.py` and `task_try.py` are preserved in the `data/raw/` folder alongside all original CSV test scenarios (`missions.csv`, `high_conflict.csv`, `mid_conflict.csv`, `no_conflict.csv`).

The deconfliction engine in `src/routing/deconfliction.py` is a clean, headless refactor of the original logic with:
- No matplotlib/GUI dependencies
- Typed domain objects instead of raw dicts
- Modular separation (trajectory → detection → rerouting → risk)
- Structured logging throughout

---

## 🛠 Tech stack

| Layer | Technology |
|---|---|
| API | FastAPI, Pydantic, Uvicorn |
| Data/Science | NumPy, Pandas, SciPy |
| ML | scikit-learn, XGBoost, MLflow |
| Database | SQLAlchemy, SQLite (dev) / PostgreSQL (prod) |
| Dashboard | Plotly Dash |
| Testing | pytest, httpx |
| DevOps | Docker, docker-compose, GitHub Actions |
