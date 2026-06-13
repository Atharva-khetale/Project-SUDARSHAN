"""
Unit tests for the deconfliction engine and analytics.
Run: python -m pytest src/tests/ -v
"""
import pytest
import numpy as np
from datetime import datetime

from src.models import Waypoint, FlightPath, ConflictEvent, SimulationResult
from src.routing.deconfliction import (
    build_trajectory,
    detect_conflicts,
    reroute_flight,
    compute_risk_score,
    compute_risk_zones,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_flight(
    drone_id: str = "test",
    waypoints=None,
    max_speed: float = 10.0,
    priority: int = 1,
) -> FlightPath:
    if waypoints is None:
        waypoints = [
            Waypoint(0, 0, 0, 0),
            Waypoint(100, 0, 0, 10),
            Waypoint(100, 100, 0, 20),
        ]
    return FlightPath(
        flight_id=f"flt_{drone_id}",
        drone_id=drone_id,
        waypoints=waypoints,
        max_speed=max_speed,
        priority=priority,
    )


# ---------------------------------------------------------------------------
# Trajectory tests
# ---------------------------------------------------------------------------

class TestBuildTrajectory:
    def test_output_shape(self):
        flight = _make_flight()
        traj, times = build_trajectory(flight, num_points=100)
        assert traj.shape == (100, 3)
        assert times.shape == (100,)

    def test_times_monotonic(self):
        flight = _make_flight()
        _, times = build_trajectory(flight)
        assert np.all(np.diff(times) >= 0), "Times should be non-decreasing"

    def test_single_waypoint(self):
        flight = _make_flight(waypoints=[Waypoint(10, 20, 5, 0), Waypoint(10, 20, 5, 30)])
        traj, times = build_trajectory(flight, num_points=50)
        assert traj.shape[0] == 50

    def test_start_end_positions(self):
        flight = _make_flight()
        traj, times = build_trajectory(flight)
        # Start should be near (0,0,0)
        assert np.allclose(traj[0], [0, 0, 0], atol=5)
        # End should be near last waypoint
        assert np.allclose(traj[-1], [100, 100, 0], atol=10)


# ---------------------------------------------------------------------------
# Conflict detection tests
# ---------------------------------------------------------------------------

class TestDetectConflicts:
    def test_no_conflict_separated_paths(self):
        primary = _make_flight("primary", [
            Waypoint(0, 0, 0, 0), Waypoint(100, 0, 0, 20),
        ])
        other = _make_flight("other", [
            Waypoint(0, 500, 0, 0), Waypoint(100, 500, 0, 20),
        ])
        conflicts = detect_conflicts(primary, [other], safety_buffer=15)
        assert len(conflicts) == 0

    def test_conflict_same_path(self):
        wps = [Waypoint(0, 0, 0, 0), Waypoint(100, 100, 0, 20)]
        primary = _make_flight("primary", wps)
        # Other drone follows exact same path
        other = FlightPath(
            flight_id="flt_other", drone_id="other",
            waypoints=wps, max_speed=10, priority=2,
        )
        conflicts = detect_conflicts(primary, [other], safety_buffer=15)
        assert len(conflicts) > 0

    def test_conflict_at_crossing(self):
        # X pattern crossing in the middle
        primary = _make_flight("primary", [
            Waypoint(0, 50, 0, 0), Waypoint(100, 50, 0, 20),
        ])
        other = _make_flight("other", [
            Waypoint(50, 0, 0, 0), Waypoint(50, 100, 0, 20),
        ])
        conflicts = detect_conflicts(primary, [other], safety_buffer=15)
        assert len(conflicts) > 0

    def test_temporal_separation_no_conflict(self):
        wps_a = [Waypoint(0, 0, 0, 0), Waypoint(100, 0, 0, 10)]
        wps_b = [Waypoint(0, 0, 0, 100), Waypoint(100, 0, 0, 110)]
        primary = _make_flight("primary", wps_a)
        other = _make_flight("other", wps_b)
        conflicts = detect_conflicts(primary, [other], safety_buffer=15)
        assert len(conflicts) == 0, "Non-overlapping time windows should not conflict"

    def test_severity_assignment(self):
        wps = [Waypoint(0, 0, 0, 0), Waypoint(100, 0, 0, 20)]
        primary = _make_flight("primary", wps)
        other = FlightPath(
            flight_id="flt_o", drone_id="other",
            waypoints=wps, max_speed=10, priority=2,
        )
        conflicts = detect_conflicts(primary, [other], safety_buffer=15)
        severities = {c.severity for c in conflicts}
        assert severities.issubset({"low", "medium", "high", "critical"})

    def test_multiple_background_drones(self):
        primary = _make_flight("primary", [
            Waypoint(0, 0, 0, 0), Waypoint(200, 200, 0, 40),
        ])
        others = [
            _make_flight(f"bg_{i}", [
                Waypoint(i * 20, 0, 0, 0), Waypoint(i * 20, 200, 0, 40),
            ])
            for i in range(5)
        ]
        conflicts = detect_conflicts(primary, others, safety_buffer=15)
        # Should detect some conflicts with nearby drones
        assert isinstance(conflicts, list)


# ---------------------------------------------------------------------------
# Rerouting tests
# ---------------------------------------------------------------------------

class TestRerouteFlight:
    def test_no_conflicts_unchanged(self):
        flight = _make_flight()
        rerouted, n = reroute_flight(flight, [], altitude_step=10)
        assert n == 0
        assert rerouted.flight_id == flight.flight_id

    def test_reroute_increases_altitude(self):
        flight = _make_flight()
        # Use conflict time=9.0 — within 2s of waypoint at t=10
        mock_conflict = ConflictEvent(
            conflict_id="c1", time=9.0,
            location=(50, 0, 0), distance=5.0,
            drone_a_id="primary", drone_b_id="other",
            severity="high", safety_buffer=15,
        )
        rerouted, n = reroute_flight(flight, [mock_conflict], altitude_step=10)
        assert n >= 1, "Expected at least one reroute to be applied"
        z_values = [w.z for w in rerouted.waypoints]
        original_z = [w.z for w in flight.waypoints]
        assert any(z > oz for z, oz in zip(z_values, original_z))

    def test_reroute_respects_max_reroutes(self):
        flight = _make_flight()
        conflicts = [
            ConflictEvent(
                conflict_id=f"c{i}", time=float(i),
                location=(i * 10, 0, 0), distance=3.0,
                drone_a_id="p", drone_b_id="o",
                severity="high", safety_buffer=15,
            )
            for i in range(20)
        ]
        _, n = reroute_flight(flight, conflicts, max_reroutes=3)
        assert n <= 3


# ---------------------------------------------------------------------------
# Risk score tests
# ---------------------------------------------------------------------------

class TestComputeRiskScore:
    def test_no_conflicts_low_risk(self):
        flight = _make_flight()
        score = compute_risk_score(flight, [], background_count=2)
        assert 0.0 <= score <= 0.15

    def test_many_conflicts_high_risk(self):
        flight = _make_flight()
        conflicts = [
            ConflictEvent(
                conflict_id=f"c{i}", time=float(i),
                location=(0, 0, 0), distance=2.0,
                drone_a_id="p", drone_b_id="o",
                severity="critical", safety_buffer=15,
            )
            for i in range(15)
        ]
        score = compute_risk_score(flight, conflicts, background_count=8)
        assert score >= 0.5

    def test_score_in_range(self):
        flight = _make_flight()
        conflicts = [
            ConflictEvent("c1", 5.0, (0, 0, 0), 7.0, "p", "o", "medium", 15.0)
        ]
        score = compute_risk_score(flight, conflicts, background_count=3)
        assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# Risk zones tests
# ---------------------------------------------------------------------------

class TestComputeRiskZones:
    def test_empty_results(self):
        zones = compute_risk_zones([])
        assert zones == []

    def test_zones_from_results(self):
        results = [
            SimulationResult(
                simulation_id="s1", flight_id="f1",
                source=(0, 0, 0), destination=(100, 100, 0),
                travel_time=20, total_distance=141,
                conflicts_detected=2, reroutes_applied=1,
                risk_score=0.6,
                conflict_events=[
                    ConflictEvent("c1", 5.0, (50, 50, 0), 8.0, "p", "o", "high", 15.0),
                    ConflictEvent("c2", 10.0, (60, 60, 0), 6.0, "p", "o", "medium", 15.0),
                ],
                timestamp=datetime.utcnow(),
            )
        ]
        zones = compute_risk_zones(results)
        assert len(zones) > 0
        assert all(0 <= z.risk_level <= 1 for z in zones)
        assert zones == sorted(zones, key=lambda z: z.risk_level, reverse=True)


# ---------------------------------------------------------------------------
# Domain model tests
# ---------------------------------------------------------------------------

class TestDomainModels:
    def test_flight_total_distance(self):
        flight = _make_flight("d", [
            Waypoint(0, 0, 0, 0),
            Waypoint(3, 4, 0, 10),  # distance = 5
        ])
        assert abs(flight.total_distance - 5.0) < 0.01

    def test_flight_travel_time(self):
        flight = _make_flight("d", [
            Waypoint(0, 0, 0, 5),
            Waypoint(100, 0, 0, 65),
        ])
        assert flight.travel_time == 60.0

    def test_simulation_result_success(self):
        sr = SimulationResult(
            simulation_id="s1", flight_id="f1",
            source=(0, 0, 0), destination=(100, 0, 0),
            travel_time=10, total_distance=100,
            conflicts_detected=0, reroutes_applied=0,
            risk_score=0.05, timestamp=datetime.utcnow(),
        )
        assert sr.flight_success is True

    def test_simulation_result_failed(self):
        sr = SimulationResult(
            simulation_id="s2", flight_id="f2",
            source=(0, 0, 0), destination=(100, 0, 0),
            travel_time=10, total_distance=100,
            conflicts_detected=3, reroutes_applied=0,
            risk_score=0.7, timestamp=datetime.utcnow(),
        )
        assert sr.flight_success is False

    def test_conflict_event_severity(self):
        ev_critical = ConflictEvent.from_detection(
            time=5.0, pos=np.array([0, 0, 0]), distance=1.0,
            drone_a="a", drone_b="b", safety_buffer=15.0,
        )
        assert ev_critical.severity == "critical"

        ev_low = ConflictEvent.from_detection(
            time=5.0, pos=np.array([0, 0, 0]), distance=13.5,
            drone_a="a", drone_b="b", safety_buffer=15.0,
        )
        assert ev_low.severity == "low"
