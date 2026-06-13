"""
Drone Traffic Management Platform — FastAPI Service.

Endpoints:
  POST /flight         Register a new flight
  POST /simulate       Run deconfliction simulation
  POST /reroute        Reroute a conflicted flight
  GET  /risk-zones     Aggregated risk zone map
  GET  /analytics      Full analytics summary
  GET  /health         Liveness + readiness
  POST /predict-risk   ML risk prediction
  GET  /timeseries     Analytics time-series
  GET  /heatmap        Conflict heatmap data
  POST /bulk-simulate  Trigger bulk simulation run
"""
from __future__ import annotations
import json
import logging
import uuid
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from sqlalchemy.orm import Session

from src.database.models import init_db, get_db, SimulationRecord
from src.models import FlightPath, Waypoint
from src.routing.deconfliction import (
    detect_conflicts,
    reroute_flight,
    compute_risk_score,
    compute_risk_zones,
)
from src.simulation.engine import run_single_simulation, run_bulk_simulations
from src.analytics.engine import build_full_analytics, get_timeseries_data, get_heatmap_data
from src.ml.risk_model import predict_risk, train_risk_model, model_exists

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="UAV Traffic Management Platform",
    description="AI-Powered Drone Deconfliction, Analytics, and Risk Prediction API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    init_db()
    logger.info("Database initialised")


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class WaypointIn(BaseModel):
    x: float
    y: float
    z: float = 0.0
    t: float


class FlightIn(BaseModel):
    drone_id: str = Field(..., min_length=1, max_length=64)
    waypoints: List[WaypointIn] = Field(..., min_items=2)
    max_speed: float = Field(10.0, gt=0, le=100)
    priority: int = Field(1, ge=1, le=10)
    mission_type: str = "primary"

    @validator("waypoints")
    def at_least_two_waypoints(cls, v):
        if len(v) < 2:
            raise ValueError("At least 2 waypoints required")
        return v


class SimulateIn(BaseModel):
    primary: FlightIn
    background: List[FlightIn] = Field(default_factory=list)
    safety_buffer: float = Field(15.0, gt=0, le=100)
    apply_reroute: bool = True
    scenario_tag: str = "api"


class RerouteIn(BaseModel):
    flight: FlightIn
    conflict_times: List[float]
    altitude_step: float = Field(10.0, gt=0, le=100)


class RiskPredictIn(BaseModel):
    travel_time: float = 60.0
    total_distance: float = 200.0
    efficiency_ratio: float = 1.2
    reroutes_applied: int = 0
    conflicts_detected: int = 0
    min_conflict_distance: float = 0.0
    max_conflict_severity: int = 0
    num_conflict_events: int = 0
    speed_proxy: float = 10.0
    scenario_encoded: int = 1


class BulkSimulateIn(BaseModel):
    n_flights: int = Field(1000, ge=10, le=15000)
    safety_buffer: float = Field(15.0, gt=0)
    seed: int = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _flight_in_to_domain(f: FlightIn) -> FlightPath:
    return FlightPath(
        flight_id=f"flight_{uuid.uuid4().hex[:8]}",
        drone_id=f.drone_id,
        waypoints=[Waypoint(x=w.x, y=w.y, z=w.z, t=w.t) for w in f.waypoints],
        max_speed=f.max_speed,
        priority=f.priority,
        mission_type=f.mission_type,
    )


def _load_recent_results(db: Session, limit: int = 500):
    """Load recent SimulationResult-like objects from DB for zone analysis."""
    rows = db.query(SimulationRecord).order_by(
        SimulationRecord.timestamp.desc()
    ).limit(limit).all()

    from src.models import SimulationResult, ConflictEvent
    results = []
    for r in rows:
        try:
            events_raw = json.loads(r.conflict_events_json or "[]")
            events = [
                ConflictEvent(
                    conflict_id=e.get("conflict_id", "?"),
                    time=e.get("time", 0),
                    location=tuple(e.get("location", [0, 0, 0])),
                    distance=e.get("distance", 0),
                    drone_a_id=e.get("drone_a_id", ""),
                    drone_b_id=e.get("drone_b_id", ""),
                    severity=e.get("severity", "low"),
                    safety_buffer=e.get("safety_buffer", 15),
                )
                for e in events_raw
            ]
        except Exception:
            events = []

        results.append(SimulationResult(
            simulation_id=r.simulation_id,
            flight_id=r.flight_id,
            source=(0, 0, 0),
            destination=(0, 0, 0),
            travel_time=r.travel_time,
            total_distance=r.total_distance,
            conflicts_detected=r.conflicts_detected,
            reroutes_applied=r.reroutes_applied,
            risk_score=r.risk_score,
            conflict_events=events,
            timestamp=r.timestamp,
        ))
    return results


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
def health(db: Session = Depends(get_db)):
    try:
        total = db.query(SimulationRecord).count()
        return {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "db_flight_count": total,
            "ml_model_ready": model_exists(),
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"DB unreachable: {e}")


@app.post("/flight", tags=["Flights"])
def register_flight(payload: FlightIn, db: Session = Depends(get_db)):
    """Register a flight plan (no simulation yet)."""
    flight = _flight_in_to_domain(payload)
    return {
        "flight_id": flight.flight_id,
        "drone_id": flight.drone_id,
        "waypoints": len(flight.waypoints),
        "total_distance": round(flight.total_distance, 2),
        "travel_time": round(flight.travel_time, 2),
        "registered_at": datetime.utcnow().isoformat(),
    }


@app.post("/simulate", tags=["Simulation"])
def simulate(payload: SimulateIn, db: Session = Depends(get_db)):
    """Run full deconfliction simulation for a primary flight."""
    primary = _flight_in_to_domain(payload.primary)
    others = [_flight_in_to_domain(f) for f in payload.background]

    result = run_single_simulation(
        primary, others,
        safety_buffer=payload.safety_buffer,
        apply_reroute=payload.apply_reroute,
        scenario_tag=payload.scenario_tag,
    )

    # Persist
    from src.simulation.engine import _result_to_db
    _result_to_db(result, db, scenario_tag=payload.scenario_tag)
    db.commit()

    return {
        "simulation_id": result.simulation_id,
        "flight_id": result.flight_id,
        "conflicts_detected": result.conflicts_detected,
        "reroutes_applied": result.reroutes_applied,
        "risk_score": round(result.risk_score, 4),
        "risk_label": _risk_label(result.risk_score),
        "flight_success": result.flight_success,
        "travel_time": round(result.travel_time, 2),
        "total_distance": round(result.total_distance, 2),
        "efficiency_ratio": round(result.efficiency_ratio, 3),
        "conflict_events": [
            {
                "time": round(ev.time, 2),
                "location": [round(v, 2) for v in ev.location],
                "distance": round(ev.distance, 2),
                "severity": ev.severity,
                "with_drone": ev.drone_b_id,
            }
            for ev in result.conflict_events
        ],
        "timestamp": result.timestamp.isoformat(),
    }


@app.post("/reroute", tags=["Simulation"])
def reroute(payload: RerouteIn):
    """Apply altitude-based rerouting to a conflicted flight."""
    flight = _flight_in_to_domain(payload.flight)

    # Simulate mock ConflictEvent objects from provided times
    from src.models import ConflictEvent
    mock_conflicts = [
        ConflictEvent(
            conflict_id=f"c{i}",
            time=t,
            location=(0, 0, 0),
            distance=5.0,
            drone_a_id=flight.drone_id,
            drone_b_id="background",
            severity="high",
            safety_buffer=15.0,
        )
        for i, t in enumerate(payload.conflict_times)
    ]

    rerouted, n_reroutes = reroute_flight(
        flight, mock_conflicts, altitude_step=payload.altitude_step
    )
    return {
        "original_flight_id": flight.flight_id,
        "rerouted_flight_id": rerouted.flight_id,
        "reroutes_applied": n_reroutes,
        "new_waypoints": [
            {"x": w.x, "y": w.y, "z": w.z, "t": w.t}
            for w in rerouted.waypoints
        ],
        "new_total_distance": round(rerouted.total_distance, 2),
    }


@app.get("/risk-zones", tags=["Analytics"])
def risk_zones(db: Session = Depends(get_db)):
    """Return top risk zones aggregated from recent simulation history."""
    results = _load_recent_results(db)
    zones = compute_risk_zones(results)
    return {
        "total_zones": len(zones),
        "zones": [
            {
                "zone_id": z.zone_id,
                "center": list(z.center),
                "radius": z.radius,
                "risk_level": round(z.risk_level, 4),
                "risk_label": z.label,
                "conflict_count": z.conflict_count,
            }
            for z in zones[:50]
        ],
    }


@app.get("/analytics", tags=["Analytics"])
def analytics(db: Session = Depends(get_db)):
    """Full analytics summary with KPIs, distributions, and efficiency metrics."""
    return build_full_analytics(db)


@app.get("/timeseries", tags=["Analytics"])
def timeseries(db: Session = Depends(get_db)):
    """Hourly time-series for charting."""
    return get_timeseries_data(db)


@app.get("/heatmap", tags=["Analytics"])
def heatmap(db: Session = Depends(get_db)):
    """Raw conflict location data for density heatmap."""
    points = get_heatmap_data(db)
    return {"total_points": len(points), "points": points[:2000]}


@app.post("/predict-risk", tags=["ML"])
def predict_risk_endpoint(payload: RiskPredictIn):
    """Predict risk score for a flight using the trained ML model."""
    features = payload.dict()
    result = predict_risk(features)
    if "error" in result:
        raise HTTPException(status_code=503, detail=result["error"])
    return result


@app.post("/train-model", tags=["ML"])
def train_model_endpoint(
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """Trigger async model training on stored simulation data."""
    background_tasks.add_task(train_risk_model, db)
    return {"status": "training_started", "message": "Model training running in background"}


@app.post("/bulk-simulate", tags=["Simulation"])
def bulk_simulate(
    payload: BulkSimulateIn,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """Trigger a large-scale bulk simulation run (runs in background)."""
    background_tasks.add_task(
        run_bulk_simulations,
        db, payload.n_flights, payload.safety_buffer, 500, payload.seed,
    )
    return {
        "status": "simulation_started",
        "n_flights_requested": payload.n_flights,
        "message": f"Simulating {payload.n_flights} flights in background",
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
# RL Comparison Endpoint
# ---------------------------------------------------------------------------

@app.post("/rl-comparison", tags=["ML"])
def rl_comparison(
    background_tasks: BackgroundTasks,
    n_train: int = 2000,
    n_obstacles: int = 20,
    seed: int = 42,
):
    """
    Run RL vs classical routing comparison experiment.
    Returns head-to-head metrics across travel time, conflict rate, and energy.
    Runs synchronously for small n_train (<= 500), async for larger runs.
    """
    from src.rl.agent import run_rl_vs_classical

    if n_train <= 500:
        result = run_rl_vs_classical(
            n_train_episodes=n_train,
            n_eval_trials=50,
            n_obstacles=n_obstacles,
            seed=seed,
        )
        return {
            "scenario_id": result.scenario_id,
            "winner": result.winner,
            "n_trials": result.n_trials,
            "classical": {
                "travel_time": round(result.classical_travel_time, 2),
                "conflict_rate": round(result.classical_conflict_rate, 3),
                "energy_proxy": round(result.classical_energy_proxy, 2),
            },
            "rl": {
                "travel_time": round(result.rl_travel_time, 2),
                "conflict_rate": round(result.rl_conflict_rate, 3),
                "energy_proxy": round(result.rl_energy_proxy, 2),
            },
            "deltas_pct": {
                "travel_time": result.travel_time_delta_pct,
                "conflict_rate": result.conflict_rate_delta_pct,
                "energy": result.energy_delta_pct,
            },
            "interpretation": (
                "RL eliminates conflicts at the cost of longer paths. "
                "Increase n_train (>= 2000) for a more optimal RL policy."
                if result.rl_conflict_rate < result.classical_conflict_rate
                else "Classical BFS is more efficient on this scenario."
            ),
        }
    else:
        background_tasks.add_task(
            run_rl_vs_classical,
            n_train_episodes=n_train,
            n_eval_trials=100,
            n_obstacles=n_obstacles,
            seed=seed,
        )
        return {
            "status": "started",
            "message": f"RL comparison running in background (n_train={n_train}). Check logs for results.",
        }
