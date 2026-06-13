#!/usr/bin/env python3
"""
Analytics export script.
Generates CSV reports and a JSON summary from all simulation data.

Usage:
    python scripts/export_analytics.py [--output-dir ./reports]
"""
import sys
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
)
logger = logging.getLogger("export")


def main():
    parser = argparse.ArgumentParser(description="Export UAV platform analytics")
    parser.add_argument("--output-dir", default="./reports", type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    try:
        import pandas as pd
    except ImportError:
        logger.error("pandas required: pip install pandas")
        sys.exit(1)

    from src.database.models import init_db, SessionLocal, SimulationRecord

    init_db()
    db = SessionLocal()

    try:
        # ── Pull all simulation records ──────────────────────────────────────
        logger.info("Loading simulation records from DB …")
        rows = db.query(SimulationRecord).all()

        if not rows:
            logger.warning("No simulation records found. Run seed_and_train.py first.")
            sys.exit(0)

        records = []
        for r in rows:
            records.append({
                "simulation_id":     r.simulation_id,
                "flight_id":         r.flight_id,
                "travel_time_s":     round(r.travel_time, 2),
                "total_distance_m":  round(r.total_distance, 2),
                "conflicts_detected": r.conflicts_detected,
                "reroutes_applied":  r.reroutes_applied,
                "risk_score":        round(r.risk_score, 4),
                "flight_success":    r.flight_success,
                "efficiency_ratio":  round(r.efficiency_ratio, 3),
                "scenario_tag":      r.scenario_tag,
                "timestamp":         str(r.timestamp),
            })

        df = pd.DataFrame(records)
        logger.info("  %d records loaded", len(df))

        # ── CSV export ───────────────────────────────────────────────────────
        csv_path = args.output_dir / f"simulations_{ts}.csv"
        df.to_csv(csv_path, index=False)
        logger.info("  CSV  → %s", csv_path)

        # ── Per-scenario breakdown ───────────────────────────────────────────
        scenario_path = args.output_dir / f"by_scenario_{ts}.csv"
        scenario_df = df.groupby("scenario_tag").agg(
            flights=("simulation_id", "count"),
            success_rate=("flight_success", "mean"),
            avg_conflicts=("conflicts_detected", "mean"),
            avg_risk=("risk_score", "mean"),
            avg_travel_time=("travel_time_s", "mean"),
            avg_distance=("total_distance_m", "mean"),
            total_reroutes=("reroutes_applied", "sum"),
        ).round(4).reset_index()
        scenario_df.to_csv(scenario_path, index=False)
        logger.info("  Scenario CSV → %s", scenario_path)

        # ── JSON summary ─────────────────────────────────────────────────────
        from src.analytics.engine import build_full_analytics
        analytics = build_full_analytics(db)

        json_path = args.output_dir / f"analytics_summary_{ts}.json"
        with open(json_path, "w") as f:
            json.dump(analytics, f, indent=2, default=str)
        logger.info("  JSON → %s", json_path)

        # ── Print KPI summary ────────────────────────────────────────────────
        kpis = analytics.get("kpis", {})
        logger.info("")
        logger.info("═══ KPI Summary ═══")
        logger.info("  Total flights         : %s", kpis.get("total_simulated_flights", "N/A"))
        logger.info("  Fleet success rate    : %.2f%%", kpis.get("fleet_success_rate_pct", 0))
        logger.info("  Conflict reduction    : +%.2f%%", kpis.get("conflict_reduction_pct", 0))
        logger.info("  Avg risk score        : %.4f", kpis.get("avg_risk_score", 0))
        logger.info("  Route efficiency      : %.3f×", kpis.get("route_efficiency_score", 1))
        logger.info("  Total distance flown  : %.1f km", kpis.get("total_distance_km", 0))
        logger.info("")
        logger.info("Reports written to: %s", args.output_dir)

    finally:
        db.close()


if __name__ == "__main__":
    main()
