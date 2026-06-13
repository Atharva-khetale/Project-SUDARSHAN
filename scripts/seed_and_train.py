#!/usr/bin/env python3
"""
Bootstrap script — seeds DB with 10,000 simulated flights and trains the ML model.
Run once after first setup:
    python scripts/seed_and_train.py
"""
import sys
import logging
import time
from pathlib import Path

# Ensure src/ is in path when running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(name)s  %(message)s",
)
logger = logging.getLogger("bootstrap")


def main():
    from src.database.models import init_db, SessionLocal
    from src.simulation.engine import run_bulk_simulations
    from src.ml.risk_model import train_risk_model

    logger.info("═══ UAV Platform Bootstrap ═══")
    logger.info("Step 1/3: Initialising database …")
    init_db()
    logger.info("  ✓ Database ready")

    db = SessionLocal()
    try:
        # Check if already seeded
        from src.database.models import SimulationRecord
        existing = db.query(SimulationRecord).count()
        if existing >= 5000:
            logger.info("  ✓ DB already has %d records — skipping bulk sim", existing)
        else:
            logger.info("Step 2/3: Running 10,000 simulations …")
            t0 = time.time()
            summary = run_bulk_simulations(db, n_flights=10000, batch_size=500)
            elapsed = time.time() - t0
            logger.info("  ✓ Simulation complete in %.1fs", elapsed)
            logger.info("  Total flights     : %d", summary["total_flights"])
            logger.info("  Successful        : %d (%.1f%%)", summary["successful_flights"], summary["success_rate_pct"])
            logger.info("  Total conflicts   : %d", summary["total_conflicts"])
            logger.info("  Conflict reduction: +%.1f%%", summary["conflict_reduction_pct"])

        logger.info("Step 3/3: Training risk prediction model …")
        t0 = time.time()
        metrics = train_risk_model(db, use_mlflow=True)
        elapsed = time.time() - t0

        if "error" in metrics:
            logger.warning("  ⚠ Training failed: %s", metrics["error"])
        else:
            logger.info("  ✓ Model trained in %.1fs", elapsed)
            logger.info("  Best model : %s", metrics.get("best_model"))
            rf = metrics.get("random_forest", {})
            xgb = metrics.get("xgboost", {})
            logger.info("  RF  — RMSE: %.4f  MAE: %.4f  R²: %.4f",
                        rf.get("rmse", 0), rf.get("mae", 0), rf.get("r2", 0))
            if xgb:
                logger.info("  XGB — RMSE: %.4f  MAE: %.4f  R²: %.4f",
                            xgb.get("rmse", 0), xgb.get("mae", 0), xgb.get("r2", 0))
            fi = metrics.get("feature_importances", {})
            if fi:
                top3 = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:3]
                logger.info("  Top features: %s", ", ".join(f"{k}={v:.3f}" for k, v in top3))

    finally:
        db.close()

    logger.info("")
    logger.info("═══ Bootstrap complete ═══")
    logger.info("Start the API:       uvicorn src.api.app:app --reload --port 8000")
    logger.info("Start the dashboard: python -m src.dashboard.app")
    logger.info("API docs:            http://localhost:8000/docs")


if __name__ == "__main__":
    main()
