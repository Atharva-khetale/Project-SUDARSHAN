"""initial schema

Revision ID: 001_initial
Revises: 
Create Date: 2026-01-01 00:00:00
"""
from alembic import op
import sqlalchemy as sa

revision = "001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "flights",
        sa.Column("id", sa.String, primary_key=True),
        sa.Column("flight_id", sa.String, nullable=False, unique=True, index=True),
        sa.Column("drone_id", sa.String, nullable=False, index=True),
        sa.Column("source_x", sa.Float, nullable=False),
        sa.Column("source_y", sa.Float, nullable=False),
        sa.Column("source_z", sa.Float, nullable=False),
        sa.Column("dest_x", sa.Float, nullable=False),
        sa.Column("dest_y", sa.Float, nullable=False),
        sa.Column("dest_z", sa.Float, nullable=False),
        sa.Column("max_speed", sa.Float, nullable=False),
        sa.Column("priority", sa.Integer, nullable=False),
        sa.Column("mission_type", sa.String, default="primary"),
        sa.Column("waypoints_json", sa.Text, nullable=False),
        sa.Column("created_at", sa.DateTime),
    )

    op.create_table(
        "simulations",
        sa.Column("id", sa.String, primary_key=True),
        sa.Column("simulation_id", sa.String, nullable=False, unique=True, index=True),
        sa.Column("flight_id", sa.String, nullable=False, index=True),
        sa.Column("travel_time", sa.Float, nullable=False),
        sa.Column("total_distance", sa.Float, nullable=False),
        sa.Column("conflicts_detected", sa.Integer, nullable=False, default=0),
        sa.Column("reroutes_applied", sa.Integer, nullable=False, default=0),
        sa.Column("risk_score", sa.Float, nullable=False, default=0.0),
        sa.Column("flight_success", sa.Boolean, nullable=False, default=True),
        sa.Column("efficiency_ratio", sa.Float, nullable=False, default=1.0),
        sa.Column("conflict_events_json", sa.Text, default="[]"),
        sa.Column("timestamp", sa.DateTime, index=True),
        sa.Column("scenario_tag", sa.String, default="default"),
    )

    op.create_table(
        "risk_predictions",
        sa.Column("id", sa.String, primary_key=True),
        sa.Column("flight_id", sa.String, nullable=False, index=True),
        sa.Column("predicted_risk", sa.Float, nullable=False),
        sa.Column("actual_risk", sa.Float),
        sa.Column("model_version", sa.String, default="v1"),
        sa.Column("features_json", sa.Text, default="{}"),
        sa.Column("timestamp", sa.DateTime),
    )

    op.create_table(
        "analytics_snapshots",
        sa.Column("id", sa.String, primary_key=True),
        sa.Column("total_flights", sa.Integer, default=0),
        sa.Column("successful_flights", sa.Integer, default=0),
        sa.Column("total_conflicts", sa.Integer, default=0),
        sa.Column("average_risk_score", sa.Float, default=0.0),
        sa.Column("average_travel_time", sa.Float, default=0.0),
        sa.Column("average_distance", sa.Float, default=0.0),
        sa.Column("conflict_reduction_pct", sa.Float, default=0.0),
        sa.Column("route_efficiency", sa.Float, default=1.0),
        sa.Column("risk_zones_json", sa.Text, default="[]"),
        sa.Column("generated_at", sa.DateTime),
    )


def downgrade() -> None:
    op.drop_table("analytics_snapshots")
    op.drop_table("risk_predictions")
    op.drop_table("simulations")
    op.drop_table("flights")
