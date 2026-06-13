"""
Core domain models for the UAV Traffic Management Platform.
Pure dataclasses with no framework dependencies.
"""
from __future__ import annotations
import uuid
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import numpy as np


@dataclass
class Waypoint:
    x: float
    y: float
    z: float
    t: float  # time at this waypoint

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])


@dataclass
class FlightPath:
    flight_id: str
    drone_id: str
    waypoints: List[Waypoint]
    max_speed: float
    priority: int
    mission_type: str = "primary"

    @property
    def start_time(self) -> float:
        return self.waypoints[0].t if self.waypoints else 0.0

    @property
    def end_time(self) -> float:
        return self.waypoints[-1].t if self.waypoints else 0.0

    @property
    def total_distance(self) -> float:
        dist = 0.0
        for i in range(1, len(self.waypoints)):
            a = self.waypoints[i - 1].to_array()
            b = self.waypoints[i].to_array()
            dist += float(np.linalg.norm(b - a))
        return dist

    @property
    def travel_time(self) -> float:
        return self.end_time - self.start_time


@dataclass
class ConflictEvent:
    conflict_id: str
    time: float
    location: Tuple[float, float, float]
    distance: float
    drone_a_id: str
    drone_b_id: str
    severity: str  # "low" | "medium" | "high" | "critical"
    safety_buffer: float

    @classmethod
    def from_detection(
        cls,
        time: float,
        pos: np.ndarray,
        distance: float,
        drone_a: str,
        drone_b: str,
        safety_buffer: float,
    ) -> "ConflictEvent":
        severity = "critical" if distance < safety_buffer * 0.3 else (
            "high" if distance < safety_buffer * 0.6 else (
                "medium" if distance < safety_buffer * 0.85 else "low"
            )
        )
        return cls(
            conflict_id=str(uuid.uuid4())[:8],
            time=time,
            location=(float(pos[0]), float(pos[1]), float(pos[2]) if len(pos) > 2 else 0.0),
            distance=distance,
            drone_a_id=drone_a,
            drone_b_id=drone_b,
            severity=severity,
            safety_buffer=safety_buffer,
        )


@dataclass
class SimulationResult:
    simulation_id: str
    flight_id: str
    source: Tuple[float, float, float]
    destination: Tuple[float, float, float]
    travel_time: float
    total_distance: float
    conflicts_detected: int
    reroutes_applied: int
    risk_score: float
    conflict_events: List[ConflictEvent] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)

    @property
    def flight_success(self) -> bool:
        return self.conflicts_detected == 0

    @property
    def efficiency_ratio(self) -> float:
        """Ratio of actual distance vs straight-line distance."""
        src = np.array(self.source)
        dst = np.array(self.destination)
        straight = float(np.linalg.norm(dst - src))
        if straight == 0:
            return 1.0
        return min(self.total_distance / straight, 10.0)


@dataclass
class RiskZone:
    zone_id: str
    center: Tuple[float, float, float]
    radius: float
    risk_level: float  # 0.0 – 1.0
    conflict_count: int
    last_updated: datetime = field(default_factory=datetime.utcnow)

    @property
    def label(self) -> str:
        if self.risk_level >= 0.8:
            return "critical"
        if self.risk_level >= 0.6:
            return "high"
        if self.risk_level >= 0.4:
            return "medium"
        return "low"


@dataclass
class AnalyticsSummary:
    total_flights: int
    successful_flights: int
    total_conflicts: int
    average_risk_score: float
    average_travel_time: float
    average_distance: float
    conflict_reduction_pct: float
    route_efficiency: float
    top_risk_zones: List[RiskZone]
    generated_at: datetime = field(default_factory=datetime.utcnow)

    @property
    def success_rate(self) -> float:
        return (self.successful_flights / self.total_flights * 100) if self.total_flights else 0.0
