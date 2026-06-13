"""
Database layer — SQLAlchemy ORM models + engine setup.
Uses SQLite in development, PostgreSQL in production.
Set DATABASE_URL env var to switch.
"""
from __future__ import annotations
import os
import uuid
import json
from datetime import datetime
from typing import List, Optional

from sqlalchemy import (
    create_engine,
    Column,
    String,
    Float,
    Integer,
    Boolean,
    DateTime,
    Text,
    JSON,
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from sqlalchemy.pool import StaticPool

pool_args = {}

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///./uav_platform.db",
)

# SQLite needs special args for thread safety in FastAPI
connect_args = {}
pool_args = {}
if DATABASE_URL.startswith("sqlite"):
    connect_args = {"check_same_thread": False}
    pool_args = {"poolclass": StaticPool}

engine = create_engine(DATABASE_URL, connect_args=connect_args, **pool_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ---------------------------------------------------------------------------
# ORM Models
# ---------------------------------------------------------------------------

class FlightRecord(Base):
    __tablename__ = "flights"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    flight_id = Column(String, unique=True, nullable=False, index=True)
    drone_id = Column(String, nullable=False, index=True)
    source_x = Column(Float, nullable=False)
    source_y = Column(Float, nullable=False)
    source_z = Column(Float, nullable=False)
    dest_x = Column(Float, nullable=False)
    dest_y = Column(Float, nullable=False)
    dest_z = Column(Float, nullable=False)
    max_speed = Column(Float, nullable=False)
    priority = Column(Integer, nullable=False)
    mission_type = Column(String, default="primary")
    waypoints_json = Column(Text, nullable=False)  # JSON string
    created_at = Column(DateTime, default=datetime.utcnow)


class SimulationRecord(Base):
    __tablename__ = "simulations"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    simulation_id = Column(String, unique=True, nullable=False, index=True)
    flight_id = Column(String, nullable=False, index=True)
    travel_time = Column(Float, nullable=False)
    total_distance = Column(Float, nullable=False)
    conflicts_detected = Column(Integer, nullable=False, default=0)
    reroutes_applied = Column(Integer, nullable=False, default=0)
    risk_score = Column(Float, nullable=False, default=0.0)
    flight_success = Column(Boolean, nullable=False, default=True)
    efficiency_ratio = Column(Float, nullable=False, default=1.0)
    conflict_events_json = Column(Text, default="[]")
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    scenario_tag = Column(String, default="default")


class RiskPredictionRecord(Base):
    __tablename__ = "risk_predictions"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    flight_id = Column(String, nullable=False, index=True)
    predicted_risk = Column(Float, nullable=False)
    actual_risk = Column(Float, nullable=True)
    model_version = Column(String, default="v1")
    features_json = Column(Text, default="{}")
    timestamp = Column(DateTime, default=datetime.utcnow)


class AnalyticsSnapshot(Base):
    __tablename__ = "analytics_snapshots"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    total_flights = Column(Integer, default=0)
    successful_flights = Column(Integer, default=0)
    total_conflicts = Column(Integer, default=0)
    average_risk_score = Column(Float, default=0.0)
    average_travel_time = Column(Float, default=0.0)
    average_distance = Column(Float, default=0.0)
    conflict_reduction_pct = Column(Float, default=0.0)
    route_efficiency = Column(Float, default=1.0)
    risk_zones_json = Column(Text, default="[]")
    generated_at = Column(DateTime, default=datetime.utcnow)


# ---------------------------------------------------------------------------
# Init
# ---------------------------------------------------------------------------

def init_db() -> None:
    """Create all tables (idempotent)."""
    Base.metadata.create_all(bind=engine)


def get_db() -> Session:
    """FastAPI dependency for DB sessions."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
