"""
ML Risk Prediction Pipeline.
Trains RandomForest + XGBoost to predict flight risk scores.
Tracks experiments with MLflow.
"""
from __future__ import annotations
import os
import json
import logging
import pickle
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from src.database.models import SimulationRecord

logger = logging.getLogger(__name__)

MODELS_DIR = Path(os.getenv("MODELS_DIR", "./models"))
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///./mlflow.db")


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def _load_training_data(db: Session, limit: int = 50000) -> pd.DataFrame:
    rows = db.query(SimulationRecord).limit(limit).all()
    if not rows:
        return pd.DataFrame()

    records = []
    for r in rows:
        try:
            events = json.loads(r.conflict_events_json or "[]")
        except Exception:
            events = []

        # Derive features from available columns
        min_dist = min((e.get("distance", 999) for e in events), default=999)
        max_sev = max(
            {"low": 0, "medium": 1, "high": 2, "critical": 3}.get(e.get("severity", "low"), 0)
            for e in events
        ) if events else 0

        records.append({
            "travel_time": r.travel_time,
            "total_distance": r.total_distance,
            "efficiency_ratio": r.efficiency_ratio,
            "reroutes_applied": r.reroutes_applied,
            "conflicts_detected": r.conflicts_detected,
            "min_conflict_distance": min_dist if min_dist < 999 else 0,
            "max_conflict_severity": max_sev,
            "num_conflict_events": len(events),
            "speed_proxy": r.total_distance / max(r.travel_time, 1),
            "scenario_encoded": {"high_conflict": 2, "random": 1, "no_conflict": 0}.get(
                r.scenario_tag, 1
            ),
            # Target
            "risk_score": r.risk_score,
        })

    return pd.DataFrame(records)


FEATURE_COLS = [
    "travel_time",
    "total_distance",
    "efficiency_ratio",
    "reroutes_applied",
    "conflicts_detected",
    "min_conflict_distance",
    "max_conflict_severity",
    "num_conflict_events",
    "speed_proxy",
    "scenario_encoded",
]
TARGET_COL = "risk_score"


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_risk_model(
    db: Session,
    use_mlflow: bool = True,
) -> Dict[str, Any]:
    """Train RandomForest and XGBoost risk prediction models."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    df = _load_training_data(db)
    if df.empty or len(df) < 50:
        return {"error": "insufficient_data", "rows": len(df)}

    X = df[FEATURE_COLS].fillna(0).values
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results = {}

    # ---- Random Forest ----
    rf = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
    rf.fit(X_train_s, y_train)
    rf_preds = rf.predict(X_test_s)
    rf_metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, rf_preds))),
        "mae": float(mean_absolute_error(y_test, rf_preds)),
        "r2": float(r2_score(y_test, rf_preds)),
    }

    # ---- XGBoost ----
    xgb_metrics = None
    xgb = None
    try:
        import xgboost as xgb_lib
        xgb = xgb_lib.XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            random_state=42, n_jobs=-1, verbosity=0
        )
        xgb.fit(X_train_s, y_train)
        xgb_preds = xgb.predict(X_test_s)
        xgb_metrics = {
            "rmse": float(np.sqrt(mean_squared_error(y_test, xgb_preds))),
            "mae": float(mean_absolute_error(y_test, xgb_preds)),
            "r2": float(r2_score(y_test, xgb_preds)),
        }
    except ImportError:
        logger.warning("XGBoost not available, skipping")

    # Pick best model
    best_model = rf
    best_name = "random_forest"
    if xgb_metrics and xgb_metrics["rmse"] < rf_metrics["rmse"]:
        best_model = xgb
        best_name = "xgboost"

    # Feature importances
    importances = dict(zip(FEATURE_COLS, rf.feature_importances_.tolist()))

    # Persist models + scaler
    _save_model(rf, scaler, "random_forest")
    if xgb is not None:
        _save_model(xgb, scaler, "xgboost")
    _save_model(best_model, scaler, "best")

    results = {
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "random_forest": rf_metrics,
        "xgboost": xgb_metrics,
        "best_model": best_name,
        "feature_importances": importances,
        "model_path": str(MODELS_DIR / "best_model.pkl"),
    }

    # MLflow logging
    if use_mlflow:
        try:
            import mlflow
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            mlflow.set_experiment("uav_risk_prediction")
            with mlflow.start_run(run_name=f"train_{best_name}"):
                mlflow.log_params({
                    "model": best_name,
                    "train_rows": len(X_train),
                    "features": len(FEATURE_COLS),
                })
                for k, v in (rf_metrics if best_name == "random_forest" else xgb_metrics).items():
                    mlflow.log_metric(k, v)
                mlflow.log_dict(importances, "feature_importances.json")
                mlflow.sklearn.log_model(best_model, "model")
        except Exception as e:
            logger.warning("MLflow logging failed: %s", e)

    logger.info("Model training complete: %s | RMSE=%.4f", best_name,
                (rf_metrics if best_name == "random_forest" else (xgb_metrics or rf_metrics))["rmse"])
    return results


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict_risk(features: Dict[str, float]) -> Dict[str, Any]:
    """Predict risk score for a single flight using the saved best model."""
    model, scaler = _load_model("best")
    if model is None:
        return {"error": "model_not_trained", "predicted_risk": 0.5}

    feat_vec = np.array([[features.get(f, 0.0) for f in FEATURE_COLS]])
    feat_scaled = scaler.transform(feat_vec)
    predicted = float(np.clip(model.predict(feat_scaled)[0], 0.0, 1.0))
    return {
        "predicted_risk": predicted,
        "risk_label": _risk_label(predicted),
        "model_version": "best_v1",
        "features_used": list(features.keys()),
    }


def _risk_label(score: float) -> str:
    if score >= 0.8:
        return "critical"
    if score >= 0.6:
        return "high"
    if score >= 0.4:
        return "medium"
    if score >= 0.2:
        return "low"
    return "very_low"


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def _save_model(model: Any, scaler: Any, name: str) -> None:
    path = MODELS_DIR / f"{name}_model.pkl"
    with open(path, "wb") as f:
        pickle.dump({"model": model, "scaler": scaler}, f)
    logger.debug("Saved model → %s", path)


def _load_model(name: str = "best") -> Tuple[Optional[Any], Optional[Any]]:
    path = MODELS_DIR / f"{name}_model.pkl"
    if not path.exists():
        return None, None
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle["model"], bundle["scaler"]


def model_exists() -> bool:
    return (MODELS_DIR / "best_model.pkl").exists()
