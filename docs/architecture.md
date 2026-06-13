# Architecture Diagrams

## System Architecture

```mermaid
graph TB
    subgraph Client["Client Layer"]
        A[REST API Clients<br/>curl / SDK / UI]
        B[Plotly Dash<br/>Dashboard :8050]
    end

    subgraph API["FastAPI Service :8000"]
        C[POST /simulate]
        D[POST /flight]
        E[POST /reroute]
        F[GET /analytics]
        G[GET /risk-zones]
        H[GET /heatmap]
        I[POST /predict-risk]
        J[POST /rl-comparison]
        K[GET /health]
    end

    subgraph Core["Core Business Logic"]
        L[Deconfliction Engine<br/>trajectory · conflict · reroute]
        M[Simulation Engine<br/>bulk flight generator]
        N[Analytics Engine<br/>pandas · numpy · KPIs]
        O[ML Pipeline<br/>RandomForest + XGBoost]
        P[RL Agent<br/>Q-Learning experiment]
    end

    subgraph Data["Data Layer"]
        Q[(SQLite / PostgreSQL<br/>SQLAlchemy ORM)]
        R[(MLflow Tracking<br/>experiments · models)]
        S[(Model files<br/>best_model.pkl)]
    end

    A --> API
    B --> API
    API --> Core
    Core --> Data
    O --> R
    O --> S
```

## Data Flow — Single Flight Simulation

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI /simulate
    participant DE as Deconfliction Engine
    participant DB as Database
    participant ML as Risk Model

    Client->>API: POST /simulate {primary, background}
    API->>DE: detect_conflicts(primary, others)
    DE-->>API: List[ConflictEvent]
    API->>DE: reroute_flight(flight, conflicts)
    DE-->>API: (rerouted_flight, n_reroutes)
    API->>DE: compute_risk_score(flight, conflicts)
    DE-->>API: risk_score ∈ [0,1]
    API->>DB: SimulationRecord.insert()
    DB-->>API: committed
    API-->>Client: SimulationResult JSON
    
    Note over ML: Async — triggered separately
    Client->>API: POST /predict-risk {features}
    API->>ML: predict_risk(features)
    ML-->>API: {predicted_risk, label}
    API-->>Client: Prediction JSON
```

## ML Pipeline

```mermaid
flowchart LR
    subgraph Input["Training Data"]
        A[(SimulationRecord<br/>10,000 rows)]
    end

    subgraph Features["Feature Engineering"]
        B[travel_time<br/>total_distance<br/>efficiency_ratio]
        C[conflicts_detected<br/>reroutes_applied<br/>min_conflict_distance]
        D[max_conflict_severity<br/>num_conflict_events<br/>speed_proxy<br/>scenario_encoded]
    end

    subgraph Models["Model Training"]
        E[Random Forest<br/>100 trees · depth=8]
        F[XGBoost<br/>200 trees · lr=0.05]
        G{Best model<br/>by RMSE}
    end

    subgraph Output["Artifacts"]
        H[(best_model.pkl)]
        I[(MLflow Run<br/>metrics + params)]
        J[/predict-risk endpoint/]
    end

    A --> Features
    Features --> E
    Features --> F
    E --> G
    F --> G
    G --> H
    G --> I
    H --> J
```

## RL Experiment Layer

```mermaid
flowchart TD
    subgraph Env["UAV Grid Environment (10×10×5)"]
        A[State: gx,gy,gz<br/>500 discrete states]
        B[Actions: 7<br/>±x ±y ±z hold]
        C[Rewards<br/>+100 goal · -1 step · -20 oob · -5 obstacle]
    end

    subgraph Agent["Q-Learning Agent"]
        D[Q-Table<br/>500 × 7]
        E[ε-greedy policy<br/>ε: 1.0 → 0.05]
        F[TD Update<br/>α=0.1 γ=0.95]
    end

    subgraph Comparison["Head-to-Head Comparison"]
        G[Classical Baseline<br/>BFS optimal path]
        H[RL Agent<br/>Learned policy]
        I{Winner by<br/>≥3 of 4 metrics}
    end

    subgraph Metrics["Comparison Metrics"]
        J[Travel Time]
        K[Route Length]
        L[Conflict Rate]
        M[Energy Proxy]
    end

    A --> Agent
    B --> Agent
    C --> Agent
    Agent --> D
    D --> E
    E --> F
    F --> D

    G --> Comparison
    H --> Comparison
    Comparison --> Metrics
```

## Database Schema

```mermaid
erDiagram
    SIMULATIONS {
        string simulation_id PK
        string flight_id FK
        float travel_time
        float total_distance
        int conflicts_detected
        int reroutes_applied
        float risk_score
        bool flight_success
        float efficiency_ratio
        text conflict_events_json
        datetime timestamp
        string scenario_tag
    }

    FLIGHTS {
        string flight_id PK
        string drone_id
        float source_x
        float source_y
        float source_z
        float dest_x
        float dest_y
        float dest_z
        float max_speed
        int priority
        text waypoints_json
        datetime created_at
    }

    RISK_PREDICTIONS {
        string id PK
        string flight_id FK
        float predicted_risk
        float actual_risk
        string model_version
        text features_json
        datetime timestamp
    }

    ANALYTICS_SNAPSHOTS {
        string id PK
        int total_flights
        int successful_flights
        int total_conflicts
        float average_risk_score
        float route_efficiency
        text risk_zones_json
        datetime generated_at
    }

    FLIGHTS ||--o{ SIMULATIONS : "has"
    SIMULATIONS ||--o{ RISK_PREDICTIONS : "predicted by"
```

## CI/CD Pipeline

```mermaid
flowchart LR
    A[Push to main/PR] --> B[Lint<br/>flake8]
    B --> C[Unit Tests<br/>23 tests<br/>deconfliction]
    C --> D[API Tests<br/>17 tests<br/>all endpoints]
    D --> E[RL Tests<br/>15 tests<br/>agent + env]
    E --> F[Smoke Sim<br/>500 flights]
    F --> G[Train Model<br/>validate R²]
    G -->|main branch only| H[Docker Build<br/>+ health check]
    H --> I[✓ Deploy Ready]
```
