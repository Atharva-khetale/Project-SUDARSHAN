"""
UAV Operations Analytics Engine.
Runs pandas/numpy analysis over simulation results stored in the DB.
"""
from __future__ import annotations
import json
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from src.database.models import SimulationRecord, AnalyticsSnapshot
from src.models import AnalyticsSummary, RiskZone, SimulationResult, ConflictEvent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DB → DataFrame helpers
# ---------------------------------------------------------------------------

def _load_simulations_df(db: Session, limit: int = 1000) -> pd.DataFrame:
    rows = (
        db.query(SimulationRecord)
        .order_by(SimulationRecord.timestamp.desc())
        .limit(limit)
        .all()
    )
    if not rows:
        return pd.DataFrame()

    records = []
    for r in rows:
        try:
            events = json.loads(r.conflict_events_json or "[]")
        except Exception:
            events = []
        records.append({
            "simulation_id": r.simulation_id,
            "flight_id": r.flight_id,
            "travel_time": r.travel_time,
            "total_distance": r.total_distance,
            "conflicts_detected": r.conflicts_detected,
            "reroutes_applied": r.reroutes_applied,
            "risk_score": r.risk_score,
            "flight_success": r.flight_success,
            "efficiency_ratio": r.efficiency_ratio,
            "scenario_tag": r.scenario_tag,
            "timestamp": r.timestamp,
            "num_conflict_events": len(events),
        })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Core analytics functions
# ---------------------------------------------------------------------------

def compute_conflict_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {}
    return {
        "total_flights": int(len(df)),
        "total_conflicts": int(df["conflicts_detected"].sum()),
        "avg_conflicts_per_flight": float(df["conflicts_detected"].mean()),
        "max_conflicts_single_flight": int(df["conflicts_detected"].max()),
        "conflict_free_flights": int((df["conflicts_detected"] == 0).sum()),
        "conflict_free_rate_pct": float((df["conflicts_detected"] == 0).mean() * 100),
        "p50_conflicts": float(df["conflicts_detected"].quantile(0.5)),
        "p95_conflicts": float(df["conflicts_detected"].quantile(0.95)),
        "p99_conflicts": float(df["conflicts_detected"].quantile(0.99)),
    }


def compute_route_efficiency(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {}
    return {
        "avg_efficiency_ratio": float(df["efficiency_ratio"].mean()),
        "median_efficiency_ratio": float(df["efficiency_ratio"].median()),
        "avg_travel_time_s": float(df["travel_time"].mean()),
        "avg_distance_m": float(df["total_distance"].mean()),
        "median_distance_m": float(df["total_distance"].median()),
        "total_distance_km": float(df["total_distance"].sum() / 1000),
        "avg_reroutes_per_flight": float(df["reroutes_applied"].mean()),
        "max_reroutes_single_flight": int(df["reroutes_applied"].max()),
    }


def compute_risk_distribution(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {}
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    labels = ["very_low", "low", "medium", "high", "critical"]
    df = df.copy()
    df["risk_band"] = pd.cut(df["risk_score"], bins=bins, labels=labels, include_lowest=True)
    dist = df["risk_band"].value_counts().to_dict()
    return {
        "avg_risk_score": float(df["risk_score"].mean()),
        "median_risk_score": float(df["risk_score"].median()),
        "p95_risk_score": float(df["risk_score"].quantile(0.95)),
        "risk_band_distribution": {str(k): int(v) for k, v in dist.items()},
        "high_risk_flights_pct": float((df["risk_score"] >= 0.6).mean() * 100),
    }


def compute_congestion_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty or "timestamp" not in df.columns:
        return {}
    df = df.copy()
    df["hour"] = pd.to_datetime(df["timestamp"]).dt.hour
    hourly = df.groupby("hour")["conflicts_detected"].agg(["mean", "sum", "count"])
    peak_hour = int(hourly["sum"].idxmax()) if not hourly.empty else 0
    return {
        "peak_congestion_hour": peak_hour,
        "hourly_conflict_avg": hourly["mean"].to_dict(),
        "hourly_flight_count": hourly["count"].to_dict(),
        "busiest_hour_conflicts": int(hourly["sum"].max()) if not hourly.empty else 0,
    }


def compute_flight_success_rate(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {}
    success = df["flight_success"].mean() * 100
    by_scenario = (
        df.groupby("scenario_tag")["flight_success"]
        .mean()
        .mul(100)
        .round(2)
        .to_dict()
    ) if "scenario_tag" in df.columns else {}
    return {
        "overall_success_rate_pct": float(success),
        "success_by_scenario": {str(k): float(v) for k, v in by_scenario.items()},
        "failed_flights": int((~df["flight_success"]).sum()),
    }


def compute_corridor_utilization(df: pd.DataFrame) -> Dict[str, Any]:
    """Proxy: use reroutes_applied as corridor-pressure indicator."""
    if df.empty:
        return {}
    total_reroutes = int(df["reroutes_applied"].sum())
    reroute_rate = float((df["reroutes_applied"] > 0).mean() * 100)
    return {
        "total_reroutes": total_reroutes,
        "flights_requiring_reroute_pct": reroute_rate,
        "avg_reroutes_per_affected_flight": float(
            df[df["reroutes_applied"] > 0]["reroutes_applied"].mean()
        ) if (df["reroutes_applied"] > 0).any() else 0.0,
    }


# ---------------------------------------------------------------------------
# Full analytics summary
# ---------------------------------------------------------------------------

def build_full_analytics(db: Session) -> Dict[str, Any]:
    df = _load_simulations_df(db)
    if df.empty:
        return {"status": "no_data", "total_flights": 0}

    baseline_success = 60.0  # estimated baseline without deconfliction
    current_success = float((df["conflicts_detected"] == 0).mean() * 100)
    conflict_reduction = max(0.0, current_success - baseline_success)

    summary = {
        "generated_at": datetime.utcnow().isoformat(),
        "total_flights": len(df),
        "conflict_statistics": compute_conflict_statistics(df),
        "route_efficiency": compute_route_efficiency(df),
        "risk_distribution": compute_risk_distribution(df),
        "congestion_analysis": compute_congestion_analysis(df),
        "flight_success": compute_flight_success_rate(df),
        "corridor_utilization": compute_corridor_utilization(df),
        "kpis": {
            "conflict_reduction_pct": round(conflict_reduction, 2),
            "route_efficiency_score": round(float(df["efficiency_ratio"].mean()), 3),
            "fleet_success_rate_pct": round(current_success, 2),
            "avg_risk_score": round(float(df["risk_score"].mean()), 4),
            "total_simulated_flights": len(df),
            "total_distance_km": round(float(df["total_distance"].sum() / 1000), 2),
        },
    }
    return summary


# ---------------------------------------------------------------------------
# Time-series data for dashboard charts
# ---------------------------------------------------------------------------

def get_timeseries_data(db: Session, bucket: str = "1h") -> Dict[str, Any]:
    df = _load_simulations_df(db)
    if df.empty:
        return {"buckets": [], "conflicts": [], "flights": [], "avg_risk": []}

    df["ts"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("ts").sort_index()

    grouped = df.resample("1h")
    buckets = [str(t) for t in grouped["conflicts_detected"].mean().index]
    conflicts = [round(float(v), 2) for v in grouped["conflicts_detected"].mean().fillna(0)]
    flights = [int(v) for v in grouped["conflicts_detected"].count().fillna(0)]
    avg_risk = [round(float(v), 4) for v in grouped["risk_score"].mean().fillna(0)]

    return {
        "buckets": buckets,
        "avg_conflicts": conflicts,
        "flight_counts": flights,
        "avg_risk": avg_risk,
    }


def get_heatmap_data(db: Session) -> List[Dict[str, Any]]:
    """Return conflict event locations for density heatmap."""
    rows = db.query(SimulationRecord).filter(
        SimulationRecord.conflicts_detected > 0
    ).limit(5000).all()

    points = []
    for row in rows:
        try:
            events = json.loads(row.conflict_events_json or "[]")
            for ev in events:
                points.append({
                    "x": float(ev.get("location", [0, 0, 0])[0]),
                    "y": float(ev.get("location", [0, 0, 0])[1]),
                    "z": float(ev.get("location", [0, 0, 0])[2]),
                    "severity": ev.get("severity", "low"),
                })
        except Exception:
            continue
    return points
