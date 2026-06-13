"""
Drone Deconfliction Engine — headless, reusable service layer.

Extracted and refactored from the original task_main.py:
- No matplotlib / GUI dependencies
- Pure business logic only
- Supports multiple primary + background UAVs
- Returns typed domain objects
"""
from __future__ import annotations
import uuid
import logging
from typing import List, Tuple, Optional
import numpy as np
from scipy.interpolate import interp1d

from src.models import (
    Waypoint,
    FlightPath,
    ConflictEvent,
    SimulationResult,
    RiskZone,
)

logger = logging.getLogger(__name__)

TRAJECTORY_POINTS = 300  # resolution of interpolated paths


# ---------------------------------------------------------------------------
# Trajectory processing
# ---------------------------------------------------------------------------

def build_trajectory(
    flight: FlightPath,
    num_points: int = TRAJECTORY_POINTS,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (positions [N x 3], times [N]) for a flight path.
    Uses quadratic interpolation; falls back to linear when < 3 waypoints.
    """
    wps = np.array([[w.x, w.y, w.z] for w in flight.waypoints])
    raw_times = np.array([w.t for w in flight.waypoints])

    if len(wps) == 1:
        return (
            np.tile(wps, (num_points, 1)),
            np.linspace(flight.start_time, flight.end_time, num_points),
        )

    segs = wps[1:] - wps[:-1]
    seg_dist = np.linalg.norm(segs, axis=1)
    seg_times = seg_dist / max(flight.max_speed, 0.1)

    cum_t = np.concatenate(([0.0], np.cumsum(seg_times)))
    total = cum_t[-1]
    if total > 0:
        scale = (flight.end_time - flight.start_time) / total
        cum_t *= scale

    norm_t = cum_t / max(cum_t[-1], 1e-9)
    query = np.linspace(0, 1, num_points)

    kind = "quadratic" if len(norm_t) >= 3 else "linear"

    try:
        traj = np.column_stack([
            interp1d(norm_t, wps[:, dim], kind=kind, fill_value="extrapolate")(query)
            for dim in range(3)
        ])
    except Exception:
        # Fallback: linear interpolation
        traj = np.column_stack([
            np.interp(query, norm_t, wps[:, dim])
            for dim in range(3)
        ])

    times = flight.start_time + cum_t[-1] * query
    return traj, times


def _get_pos_at_time(
    traj: np.ndarray,
    times: np.ndarray,
    t: float,
) -> np.ndarray:
    idx = int(np.argmin(np.abs(times - t)))
    return traj[idx]


# ---------------------------------------------------------------------------
# Conflict detection
# ---------------------------------------------------------------------------

def detect_conflicts(
    primary: FlightPath,
    others: List[FlightPath],
    safety_buffer: float = 15.0,
) -> List[ConflictEvent]:
    """
    Detect all spatiotemporal conflicts between primary and background flights.
    Returns a list of ConflictEvent objects, sorted by time.
    """
    pri_traj, pri_times = build_trajectory(primary)
    results: List[ConflictEvent] = []

    for other in others:
        oth_traj, oth_times = build_trajectory(other)

        # Sample on merged time axis for accuracy
        common_start = max(primary.start_time, other.start_time)
        common_end = min(primary.end_time, other.end_time)
        if common_start >= common_end:
            continue

        t_samples = np.linspace(common_start, common_end, TRAJECTORY_POINTS)

        for t in t_samples:
            p_pos = _get_pos_at_time(pri_traj, pri_times, t)
            o_pos = _get_pos_at_time(oth_traj, oth_times, t)
            dist = float(np.linalg.norm(p_pos - o_pos))
            if dist < safety_buffer:
                results.append(
                    ConflictEvent.from_detection(
                        time=t,
                        pos=p_pos,
                        distance=dist,
                        drone_a=primary.drone_id,
                        drone_b=other.drone_id,
                        safety_buffer=safety_buffer,
                    )
                )

    # De-duplicate: merge events within 0.5 s of each other
    if not results:
        return []

    merged: List[ConflictEvent] = [results[0]]
    for ev in results[1:]:
        if ev.time - merged[-1].time > 0.5:
            merged.append(ev)

    logger.info(
        "Conflict detection: %d raw → %d merged (primary=%s, others=%d)",
        len(results), len(merged), primary.drone_id, len(others),
    )
    return sorted(merged, key=lambda e: e.time)


# ---------------------------------------------------------------------------
# Rerouting (altitude-based deconfliction)
# ---------------------------------------------------------------------------

def reroute_flight(
    flight: FlightPath,
    conflicts: List[ConflictEvent],
    altitude_step: float = 10.0,
    max_reroutes: int = 5,
) -> Tuple[FlightPath, int]:
    """
    Simple rerouting strategy: lift conflicting waypoints by altitude_step.
    Returns (rerouted_flight, reroutes_applied).
    """
    if not conflicts:
        return flight, 0

    conflict_times = {ev.time for ev in conflicts}
    new_wps = []
    reroutes = 0

    for wp in flight.waypoints:
        near_conflict = any(abs(wp.t - ct) < 2.0 for ct in conflict_times)
        if near_conflict and reroutes < max_reroutes:
            new_wps.append(
                Waypoint(
                    x=wp.x,
                    y=wp.y,
                    z=wp.z + altitude_step,
                    t=wp.t,
                )
            )
            reroutes += 1
        else:
            new_wps.append(wp)

    rerouted = FlightPath(
        flight_id=flight.flight_id + "_rerouted",
        drone_id=flight.drone_id,
        waypoints=new_wps,
        max_speed=flight.max_speed,
        priority=flight.priority,
        mission_type=flight.mission_type,
    )
    return rerouted, reroutes


# ---------------------------------------------------------------------------
# Risk scoring
# ---------------------------------------------------------------------------

def compute_risk_score(
    flight: FlightPath,
    conflicts: List[ConflictEvent],
    background_count: int,
    safety_buffer: float = 15.0,
) -> float:
    """
    Heuristic risk score in [0, 1].
    Combines conflict density, proximity severity, and airspace congestion.
    """
    if not conflicts:
        base = 0.05
    else:
        # Proximity score: worst conflict as fraction of buffer
        min_dist = min(ev.distance for ev in conflicts)
        proximity = 1.0 - (min_dist / safety_buffer)

        # Density score
        density = min(len(conflicts) / 20.0, 1.0)

        # Severity weights
        sev_weights = {"critical": 1.0, "high": 0.75, "medium": 0.45, "low": 0.2}
        avg_sev = np.mean([sev_weights.get(ev.severity, 0.3) for ev in conflicts])

        base = 0.4 * proximity + 0.35 * density + 0.25 * avg_sev

    # Congestion factor
    congestion = min(background_count / 10.0, 1.0)
    score = 0.8 * base + 0.2 * congestion
    return float(np.clip(score, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Risk zone aggregation
# ---------------------------------------------------------------------------

def compute_risk_zones(
    simulation_results: List[SimulationResult],
    grid_size: float = 50.0,
) -> List[RiskZone]:
    """
    Aggregate all conflict events into spatial risk zones using a grid.
    """
    if not simulation_results:
        return []

    from collections import defaultdict
    grid: dict = defaultdict(list)

    for result in simulation_results:
        for ev in result.conflict_events:
            gx = int(ev.location[0] / grid_size)
            gy = int(ev.location[1] / grid_size)
            gz = int(ev.location[2] / grid_size)
            grid[(gx, gy, gz)].append(ev)

    zones: List[RiskZone] = []
    max_count = max((len(v) for v in grid.values()), default=1)

    for (gx, gy, gz), events in grid.items():
        cx = (gx + 0.5) * grid_size
        cy = (gy + 0.5) * grid_size
        cz = (gz + 0.5) * grid_size
        risk = len(events) / max_count

        zones.append(
            RiskZone(
                zone_id=f"zone_{gx}_{gy}_{gz}",
                center=(cx, cy, cz),
                radius=grid_size / 2,
                risk_level=float(risk),
                conflict_count=len(events),
            )
        )

    return sorted(zones, key=lambda z: z.risk_level, reverse=True)
