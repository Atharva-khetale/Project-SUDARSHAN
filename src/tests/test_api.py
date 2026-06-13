"""
Integration tests for FastAPI endpoints.
Uses TestClient (no real HTTP server needed).
Run: python -m pytest src/tests/test_api.py -v
"""
import pytest
from fastapi.testclient import TestClient

from src.api.app import app
from src.database.models import init_db


@pytest.fixture(scope="module")
def client():
    init_db()
    with TestClient(app) as c:
        yield c


SAMPLE_PRIMARY = {
    "drone_id": "test_primary",
    "waypoints": [
        {"x": 0, "y": 0, "z": 0, "t": 0},
        {"x": 100, "y": 0, "z": 20, "t": 15},
        {"x": 100, "y": 100, "z": 40, "t": 30},
    ],
    "max_speed": 10.0,
    "priority": 1,
    "mission_type": "primary",
}

SAMPLE_BACKGROUND = [
    {
        "drone_id": "bg_drone_1",
        "waypoints": [
            {"x": 0, "y": 100, "z": 0, "t": 0},
            {"x": 100, "y": 0, "z": 20, "t": 30},
        ],
        "max_speed": 8.0,
        "priority": 2,
        "mission_type": "background",
    }
]


class TestHealth:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_schema(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert "status" in data
        assert data["status"] == "healthy"
        assert "db_flight_count" in data
        assert "ml_model_ready" in data
        assert "timestamp" in data


class TestFlightEndpoint:
    def test_register_flight(self, client):
        resp = client.post("/flight", json=SAMPLE_PRIMARY)
        assert resp.status_code == 200
        data = resp.json()
        assert "flight_id" in data
        assert data["drone_id"] == "test_primary"
        assert data["waypoints"] == 3

    def test_register_flight_invalid_speed(self, client):
        bad = {**SAMPLE_PRIMARY, "max_speed": -5}
        resp = client.post("/flight", json=bad)
        assert resp.status_code == 422

    def test_register_flight_one_waypoint(self, client):
        bad = {**SAMPLE_PRIMARY, "waypoints": [{"x": 0, "y": 0, "z": 0, "t": 0}]}
        resp = client.post("/flight", json=bad)
        assert resp.status_code == 422


class TestSimulateEndpoint:
    def test_simulate_returns_200(self, client):
        payload = {
            "primary": SAMPLE_PRIMARY,
            "background": SAMPLE_BACKGROUND,
            "safety_buffer": 15.0,
            "apply_reroute": True,
            "scenario_tag": "test",
        }
        resp = client.post("/simulate", json=payload)
        assert resp.status_code == 200

    def test_simulate_schema(self, client):
        payload = {
            "primary": SAMPLE_PRIMARY,
            "background": SAMPLE_BACKGROUND,
            "safety_buffer": 15.0,
            "apply_reroute": True,
        }
        resp = client.post("/simulate", json=payload)
        data = resp.json()
        assert "simulation_id" in data
        assert "conflicts_detected" in data
        assert "reroutes_applied" in data
        assert "risk_score" in data
        assert "flight_success" in data
        assert "efficiency_ratio" in data
        assert isinstance(data["conflict_events"], list)

    def test_simulate_no_conflict_scenario(self, client):
        # Far-separated drones should produce no conflicts
        primary = {
            "drone_id": "p1",
            "waypoints": [
                {"x": 0, "y": 0, "z": 0, "t": 0},
                {"x": 50, "y": 0, "z": 0, "t": 20},
            ],
            "max_speed": 10, "priority": 1,
        }
        background = [{
            "drone_id": "b1",
            "waypoints": [
                {"x": 400, "y": 400, "z": 150, "t": 0},
                {"x": 450, "y": 450, "z": 150, "t": 20},
            ],
            "max_speed": 8, "priority": 2,
        }]
        resp = client.post("/simulate", json={
            "primary": primary, "background": background,
            "safety_buffer": 15.0, "apply_reroute": True,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["conflicts_detected"] == 0
        assert data["flight_success"] is True

    def test_simulate_persists_to_analytics(self, client):
        payload = {
            "primary": SAMPLE_PRIMARY,
            "background": SAMPLE_BACKGROUND,
            "safety_buffer": 15.0,
            "apply_reroute": True,
            "scenario_tag": "persist_test",
        }
        client.post("/simulate", json=payload)
        analytics_resp = client.get("/analytics")
        assert analytics_resp.status_code == 200
        analytics = analytics_resp.json()
        assert analytics.get("total_flights", 0) >= 1


class TestRerouteEndpoint:
    def test_reroute_returns_200(self, client):
        payload = {
            "flight": SAMPLE_PRIMARY,
            "conflict_times": [7.5, 15.0],
            "altitude_step": 10.0,
        }
        resp = client.post("/reroute", json=payload)
        assert resp.status_code == 200

    def test_reroute_schema(self, client):
        payload = {
            "flight": SAMPLE_PRIMARY,
            "conflict_times": [7.5],
            "altitude_step": 10.0,
        }
        resp = client.post("/reroute", json=payload)
        data = resp.json()
        assert "rerouted_flight_id" in data
        assert "reroutes_applied" in data
        assert "new_waypoints" in data
        assert isinstance(data["new_waypoints"], list)

    def test_reroute_no_conflicts(self, client):
        payload = {
            "flight": SAMPLE_PRIMARY,
            "conflict_times": [],
            "altitude_step": 10.0,
        }
        resp = client.post("/reroute", json=payload)
        data = resp.json()
        assert data["reroutes_applied"] == 0


class TestAnalyticsEndpoint:
    def test_analytics_returns_200(self, client):
        resp = client.get("/analytics")
        assert resp.status_code == 200

    def test_analytics_has_kpis(self, client):
        resp = client.get("/analytics")
        data = resp.json()
        if data.get("total_flights", 0) > 0:
            assert "kpis" in data
            kpis = data["kpis"]
            assert "conflict_reduction_pct" in kpis
            assert "fleet_success_rate_pct" in kpis
            assert "avg_risk_score" in kpis


class TestRiskZonesEndpoint:
    def test_risk_zones_returns_200(self, client):
        resp = client.get("/risk-zones")
        assert resp.status_code == 200

    def test_risk_zones_schema(self, client):
        resp = client.get("/risk-zones")
        data = resp.json()
        assert "total_zones" in data
        assert "zones" in data
        assert isinstance(data["zones"], list)
        if data["zones"]:
            zone = data["zones"][0]
            assert "zone_id" in zone
            assert "risk_level" in zone
            assert "risk_label" in zone


class TestPredictRiskEndpoint:
    def test_predict_without_model(self, client):
        payload = {
            "travel_time": 60, "total_distance": 200,
            "efficiency_ratio": 1.2, "reroutes_applied": 0,
            "conflicts_detected": 0, "min_conflict_distance": 0,
            "max_conflict_severity": 0, "num_conflict_events": 0,
            "speed_proxy": 10, "scenario_encoded": 1,
        }
        resp = client.post("/predict-risk", json=payload)
        # Either 200 (model exists) or 503 (not trained yet)
        assert resp.status_code in (200, 503)
