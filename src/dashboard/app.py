"""
Interactive Analytics Dashboard — Plotly Dash.
Consumes the FastAPI backend (no direct DB access).
Run: python -m src.dashboard.app
"""
from __future__ import annotations
import json
import logging
import os
from typing import Any, Dict

import requests
import dash
from dash import dcc, html, Input, Output, callback
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def _get(path: str, default: Any = None) -> Any:
    try:
        resp = requests.get(f"{API_BASE}{path}", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.warning("API call failed %s: %s", path, e)
        return default


def _post(path: str, payload: dict, default: Any = None) -> Any:
    try:
        resp = requests.post(f"{API_BASE}{path}", json=payload, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.warning("API post failed %s: %s", path, e)
        return default


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

CARD_STYLE = {
    "backgroundColor": "#1e1e2e",
    "borderRadius": "12px",
    "padding": "20px",
    "marginBottom": "16px",
    "border": "1px solid #2a2a3e",
}

KPI_CARD = {
    **CARD_STYLE,
    "textAlign": "center",
    "minWidth": "160px",
}

THEME = {
    "bg": "#12121f",
    "surface": "#1e1e2e",
    "border": "#2a2a3e",
    "accent": "#7c6af7",
    "success": "#4caf7d",
    "danger": "#e06c75",
    "warning": "#e5c07b",
    "text": "#cdd6f4",
    "muted": "#7e8096",
}


def kpi_card(title: str, value: str, subtitle: str = "", color: str = "#7c6af7") -> html.Div:
    return html.Div([
        html.P(title, style={"color": THEME["muted"], "fontSize": "12px", "margin": "0 0 4px 0"}),
        html.H2(value, style={"color": color, "margin": "0", "fontSize": "28px", "fontWeight": "700"}),
        html.P(subtitle, style={"color": THEME["muted"], "fontSize": "11px", "margin": "4px 0 0 0"}),
    ], style=KPI_CARD)


# ---------------------------------------------------------------------------
# Dash App
# ---------------------------------------------------------------------------

app = dash.Dash(
    __name__,
    title="UAV Traffic Management Platform",
    external_stylesheets=[],
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)

app.layout = html.Div(
    style={"backgroundColor": THEME["bg"], "minHeight": "100vh", "fontFamily": "Inter, sans-serif", "color": THEME["text"]},
    children=[
        # Header
        html.Div([
            html.H1("🚁 UAV Traffic Management Platform",
                    style={"margin": "0", "fontSize": "22px", "fontWeight": "600", "color": THEME["text"]}),
            html.P("AI-Powered Drone Deconfliction Analytics",
                   style={"margin": "4px 0 0 0", "color": THEME["muted"], "fontSize": "13px"}),
        ], style={"padding": "20px 32px", "borderBottom": f"1px solid {THEME['border']}", "backgroundColor": THEME["surface"]}),

        # Refresh control
        html.Div([
            dcc.Interval(id="auto-refresh", interval=30_000, n_intervals=0),
            html.Button("⟳ Refresh", id="refresh-btn",
                        style={"background": THEME["accent"], "color": "#fff", "border": "none",
                               "borderRadius": "8px", "padding": "8px 18px", "cursor": "pointer", "fontSize": "13px"}),
            html.Span(id="last-updated", style={"color": THEME["muted"], "fontSize": "12px", "marginLeft": "12px"}),
        ], style={"padding": "12px 32px", "display": "flex", "alignItems": "center", "gap": "12px"}),

        # KPI Row
        html.Div(id="kpi-row", style={"padding": "0 32px 16px 32px", "display": "flex", "flexWrap": "wrap", "gap": "12px"}),

        # Charts row 1
        html.Div([
            html.Div([
                html.H3("Flight Success Rate Trend", style={"fontSize": "14px", "margin": "0 0 12px 0", "color": THEME["text"]}),
                dcc.Graph(id="success-trend-chart", style={"height": "260px"},
                          config={"displayModeBar": False}),
            ], style={**CARD_STYLE, "flex": "1", "minWidth": "380px"}),

            html.Div([
                html.H3("Risk Score Distribution", style={"fontSize": "14px", "margin": "0 0 12px 0", "color": THEME["text"]}),
                dcc.Graph(id="risk-dist-chart", style={"height": "260px"},
                          config={"displayModeBar": False}),
            ], style={**CARD_STYLE, "flex": "1", "minWidth": "320px"}),
        ], style={"padding": "0 32px", "display": "flex", "flexWrap": "wrap", "gap": "12px"}),

        # Charts row 2
        html.Div([
            html.Div([
                html.H3("Conflict Hotspots (XY View)", style={"fontSize": "14px", "margin": "0 0 12px 0", "color": THEME["text"]}),
                dcc.Graph(id="heatmap-chart", style={"height": "320px"},
                          config={"displayModeBar": False}),
            ], style={**CARD_STYLE, "flex": "2", "minWidth": "400px"}),

            html.Div([
                html.H3("Scenario Breakdown", style={"fontSize": "14px", "margin": "0 0 12px 0", "color": THEME["text"]}),
                dcc.Graph(id="scenario-chart", style={"height": "320px"},
                          config={"displayModeBar": False}),
            ], style={**CARD_STYLE, "flex": "1", "minWidth": "280px"}),
        ], style={"padding": "0 32px", "display": "flex", "flexWrap": "wrap", "gap": "12px"}),

        # Charts row 3 — time-series + risk zones
        html.Div([
            html.Div([
                html.H3("Hourly Traffic & Conflict Volume", style={"fontSize": "14px", "margin": "0 0 12px 0", "color": THEME["text"]}),
                dcc.Graph(id="timeseries-chart", style={"height": "260px"},
                          config={"displayModeBar": False}),
            ], style={**CARD_STYLE, "flex": "2", "minWidth": "400px"}),

            html.Div([
                html.H3("Top Risk Zones", style={"fontSize": "14px", "margin": "0 0 12px 0", "color": THEME["text"]}),
                dcc.Graph(id="risk-zones-chart", style={"height": "260px"},
                          config={"displayModeBar": False}),
            ], style={**CARD_STYLE, "flex": "1", "minWidth": "280px"}),
        ], style={"padding": "0 32px", "display": "flex", "flexWrap": "wrap", "gap": "12px"}),

        # Flight simulator panel
        html.Div([
            html.H3("Live Flight Simulator", style={"fontSize": "14px", "margin": "0 0 16px 0", "color": THEME["text"]}),
            html.Div([
                html.Div([
                    html.Label("Drone ID", style={"fontSize": "12px", "color": THEME["muted"]}),
                    dcc.Input(id="sim-drone-id", value="drone_test_1", type="text",
                              style={"width": "100%", "padding": "8px", "borderRadius": "6px",
                                     "background": THEME["bg"], "border": f"1px solid {THEME['border']}",
                                     "color": THEME["text"], "fontSize": "13px"}),
                ], style={"flex": "1"}),
                html.Div([
                    html.Label("Safety Buffer (m)", style={"fontSize": "12px", "color": THEME["muted"]}),
                    dcc.Slider(id="sim-buffer", min=5, max=50, step=5, value=15,
                               marks={5: "5m", 15: "15m", 30: "30m", 50: "50m"},
                               tooltip={"placement": "bottom"}),
                ], style={"flex": "2", "paddingTop": "4px"}),
                html.Div([
                    html.Button("▶ Run Simulation", id="run-sim-btn",
                                style={"background": THEME["accent"], "color": "#fff", "border": "none",
                                       "borderRadius": "8px", "padding": "10px 20px", "cursor": "pointer",
                                       "fontSize": "13px", "marginTop": "18px"}),
                ]),
            ], style={"display": "flex", "gap": "16px", "alignItems": "flex-end", "flexWrap": "wrap"}),
            html.Div(id="sim-result", style={"marginTop": "16px"}),
        ], style={**CARD_STYLE, "margin": "0 32px 32px 32px"}),
    ]
)


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

@app.callback(
    Output("kpi-row", "children"),
    Output("last-updated", "children"),
    Input("auto-refresh", "n_intervals"),
    Input("refresh-btn", "n_clicks"),
)
def update_kpis(n_intervals, n_clicks):
    data = _get("/analytics", {})
    kpis = data.get("kpis", {})
    health = _get("/health", {})

    from datetime import datetime
    ts = datetime.now().strftime("%H:%M:%S")

    cards = [
        kpi_card("Total Flights", f"{kpis.get('total_simulated_flights', 0):,}", "simulated", THEME["accent"]),
        kpi_card("Success Rate", f"{kpis.get('fleet_success_rate_pct', 0):.1f}%", "conflict-free", THEME["success"]),
        kpi_card("Conflict Reduction", f"+{kpis.get('conflict_reduction_pct', 0):.1f}%", "vs baseline", THEME["success"]),
        kpi_card("Avg Risk Score", f"{kpis.get('avg_risk_score', 0):.3f}", "0–1 scale", THEME["warning"]),
        kpi_card("Total Distance", f"{kpis.get('total_distance_km', 0):,.1f} km", "fleet-wide", THEME["text"]),
        kpi_card("Route Efficiency", f"{kpis.get('route_efficiency_score', 1):.3f}×", "vs straight-line", THEME["accent"]),
        kpi_card("DB Flights", f"{health.get('db_flight_count', 0):,}", "stored records", THEME["muted"]),
        kpi_card("ML Model", "✓ Ready" if health.get("ml_model_ready") else "⚠ Untrained",
                 "risk predictor", THEME["success"] if health.get("ml_model_ready") else THEME["warning"]),
    ]
    return cards, f"Updated {ts}"


@app.callback(
    Output("success-trend-chart", "figure"),
    Input("auto-refresh", "n_intervals"),
    Input("refresh-btn", "n_clicks"),
)
def update_success_trend(n, _):
    ts_data = _get("/timeseries", {})
    buckets = ts_data.get("buckets", [])
    flights = ts_data.get("flight_counts", [])
    avg_risk = ts_data.get("avg_risk", [])

    fig = go.Figure()
    if buckets:
        fig.add_trace(go.Scatter(
            x=buckets, y=flights, name="Flight Count",
            line=dict(color=THEME["accent"], width=2),
            fill="tozeroy", fillcolor="rgba(124,106,247,0.15)",
        ))
        fig.add_trace(go.Scatter(
            x=buckets, y=[r * 100 for r in avg_risk], name="Avg Risk ×100",
            line=dict(color=THEME["danger"], width=1.5, dash="dot"),
            yaxis="y2",
        ))

    fig.update_layout(
        **_dark_layout(),
        yaxis2=dict(overlaying="y", side="right", showgrid=False,
                    title="Risk ×100", color=THEME["muted"]),
        legend=dict(orientation="h", y=1.1, font=dict(size=11)),
    )
    return fig


@app.callback(
    Output("risk-dist-chart", "figure"),
    Input("auto-refresh", "n_intervals"),
    Input("refresh-btn", "n_clicks"),
)
def update_risk_dist(n, _):
    data = _get("/analytics", {})
    dist = data.get("risk_distribution", {}).get("risk_band_distribution", {})

    labels = ["very_low", "low", "medium", "high", "critical"]
    values = [dist.get(l, 0) for l in labels]
    colors = ["#4caf7d", "#7ec8a0", "#e5c07b", "#e06c75", "#ff5555"]

    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=colors,
        text=values,
        textposition="auto",
    ))
    fig.update_layout(**_dark_layout(), showlegend=False)
    return fig


@app.callback(
    Output("heatmap-chart", "figure"),
    Input("auto-refresh", "n_intervals"),
    Input("refresh-btn", "n_clicks"),
)
def update_heatmap(n, _):
    data = _get("/heatmap", {})
    points = data.get("points", [])

    if not points:
        fig = go.Figure()
        fig.add_annotation(text="No conflict data yet", showarrow=False,
                           font=dict(color=THEME["muted"], size=14))
        fig.update_layout(**_dark_layout())
        return fig

    xs = [p["x"] for p in points]
    ys = [p["y"] for p in points]

    fig = go.Figure(go.Histogram2dContour(
        x=xs, y=ys,
        colorscale="Reds",
        showscale=True,
        contours=dict(showlabels=False),
        line=dict(width=0),
    ))
    fig.add_trace(go.Scatter(
        x=xs[:200], y=ys[:200],
        mode="markers",
        marker=dict(size=3, color="rgba(255,85,85,0.3)"),
        showlegend=False,
    ))
    fig.update_layout(**_dark_layout(), xaxis_title="X (m)", yaxis_title="Y (m)")
    return fig


@app.callback(
    Output("scenario-chart", "figure"),
    Input("auto-refresh", "n_intervals"),
    Input("refresh-btn", "n_clicks"),
)
def update_scenario(n, _):
    data = _get("/analytics", {})
    by_scenario = data.get("flight_success", {}).get("success_by_scenario", {})

    if not by_scenario:
        fig = go.Figure()
        fig.update_layout(**_dark_layout())
        return fig

    labels = list(by_scenario.keys())
    values = [by_scenario[k] for k in labels]
    colors = [THEME["success"] if v >= 80 else (THEME["warning"] if v >= 60 else THEME["danger"]) for v in values]

    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker_color=colors,
        text=[f"{v:.1f}%" for v in values],
        textposition="auto",
    ))
    fig.update_layout(**_dark_layout(), xaxis_title="Success Rate (%)", showlegend=False)
    return fig


@app.callback(
    Output("timeseries-chart", "figure"),
    Input("auto-refresh", "n_intervals"),
    Input("refresh-btn", "n_clicks"),
)
def update_timeseries(n, _):
    ts_data = _get("/timeseries", {})
    buckets = ts_data.get("buckets", [])
    avg_conflicts = ts_data.get("avg_conflicts", [])

    fig = go.Figure()
    if buckets:
        fig.add_trace(go.Scatter(
            x=buckets, y=avg_conflicts, name="Avg Conflicts/Flight",
            line=dict(color=THEME["danger"], width=2),
            fill="tozeroy", fillcolor="rgba(224,108,117,0.1)",
        ))
    fig.update_layout(**_dark_layout(), yaxis_title="Avg Conflicts", xaxis_title="Time")
    return fig


@app.callback(
    Output("risk-zones-chart", "figure"),
    Input("auto-refresh", "n_intervals"),
    Input("refresh-btn", "n_clicks"),
)
def update_risk_zones(n, _):
    data = _get("/risk-zones", {})
    zones = data.get("zones", [])[:20]

    if not zones:
        fig = go.Figure()
        fig.update_layout(**_dark_layout())
        return fig

    zone_ids = [z["zone_id"] for z in zones]
    risk_lvls = [z["risk_level"] for z in zones]

    fig = go.Figure(
        go.Bar(
            x=zone_ids,
            y=risk_lvls,
            marker=dict(
                color=risk_lvls,
                colorscale="Reds",
                cmin=0,
                cmax=1,
                showscale=True,
            ),
            text=[f"{v:.2f}" for v in risk_lvls],
            textposition="auto",
        )
    )

    layout = _dark_layout()

    layout["xaxis"] = {
        **layout.get("xaxis", {}),
        "title": "Zone",
        "showticklabels": False,
    }

    layout["yaxis"] = {
        **layout.get("yaxis", {}),
        "title": "Risk Level",
    }

    fig.update_layout(**layout)

    return fig


@app.callback(
    Output("sim-result", "children"),
    Input("run-sim-btn", "n_clicks"),
    dash.dependencies.State("sim-drone-id", "value"),
    dash.dependencies.State("sim-buffer", "value"),
    prevent_initial_call=True,
)
def run_live_simulation(n_clicks, drone_id, safety_buffer):
    import random as _r
    # Build a random simulation payload
    total_t = _r.uniform(30, 90)
    primary = {
        "drone_id": drone_id or "test_drone",
        "waypoints": [
            {"x": 0, "y": 0, "z": 0, "t": 0},
            {"x": _r.uniform(50, 200), "y": _r.uniform(50, 200), "z": _r.uniform(10, 60), "t": total_t * 0.5},
            {"x": _r.uniform(100, 300), "y": _r.uniform(100, 300), "z": _r.uniform(20, 80), "t": total_t},
        ],
        "max_speed": 10.0,
        "priority": 1,
    }
    background = []
    for i in range(_r.randint(2, 5)):
        background.append({
            "drone_id": f"bg_drone_{i}",
            "waypoints": [
                {"x": _r.uniform(0, 300), "y": _r.uniform(0, 300), "z": _r.uniform(0, 100), "t": 0},
                {"x": _r.uniform(0, 300), "y": _r.uniform(0, 300), "z": _r.uniform(0, 100), "t": total_t},
            ],
            "max_speed": _r.uniform(6, 14),
            "priority": _r.randint(2, 5),
        })

    result = _post("/simulate", {
        "primary": primary,
        "background": background,
        "safety_buffer": safety_buffer or 15,
        "apply_reroute": True,
        "scenario_tag": "dashboard_live",
    })

    if not result:
        return html.P("⚠ Simulation failed — is the API server running?",
                      style={"color": THEME["danger"]})

    status_color = THEME["success"] if result.get("flight_success") else THEME["danger"]
    status_text = "✓ CLEAR" if result.get("flight_success") else "✗ CONFLICT"

    return html.Div([
        html.Div([
            kpi_card("Status", status_text, "", status_color),
            kpi_card("Conflicts", str(result.get("conflicts_detected", 0)), "detected", THEME["danger"]),
            kpi_card("Reroutes", str(result.get("reroutes_applied", 0)), "applied", THEME["warning"]),
            kpi_card("Risk Score", f"{result.get('risk_score', 0):.3f}", result.get("risk_label", ""), THEME["accent"]),
            kpi_card("Distance", f"{result.get('total_distance', 0):.0f}m", f"{result.get('travel_time', 0):.0f}s", THEME["text"]),
        ], style={"display": "flex", "flexWrap": "wrap", "gap": "10px"}),
    ])


def _dark_layout() -> dict:
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=THEME["text"], size=12),
        margin=dict(l=40, r=20, t=20, b=40),
        xaxis=dict(gridcolor=THEME["border"], zerolinecolor=THEME["border"]),
        yaxis=dict(gridcolor=THEME["border"], zerolinecolor=THEME["border"]),
    )


if __name__ == "__main__":
    app.run(debug=True, port=8050, host="0.0.0.0")
