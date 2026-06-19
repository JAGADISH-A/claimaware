# ClaimAware — AI Damage Claim Verification Platform

Enterprise-grade scaffold for a 24-hour hackathon. This repository provides a production-ready folder structure, dependency injection, interface contracts, and Docker orchestration — **without implemented business logic**.

## Tech Stack

| Layer | Technology |
|-------|------------|
| Backend | Python 3.12, FastAPI, Pydantic, Pandas, OpenCV |
| Frontend | React 19, Vite, TypeScript, Tailwind CSS |
| Cache | Redis 7 |
| Infrastructure | Docker Compose |

## Quick Start

```bash
# Copy environment variables
cp .env.example .env

# Start all services
docker compose up --build

# Or run individually:
# Backend:  cd backend && pip install -r requirements.txt && uvicorn app.main:app --reload
# Frontend: cd frontend && npm install && npm run dev
```

| Service | URL |
|---------|-----|
| Frontend | http://localhost:5173 |
| Backend API | http://localhost:8000 |
| Swagger Docs | http://localhost:8000/docs |
| Redis | localhost:6379 |

## Architecture Overview

```mermaid
flowchart TB
    subgraph Client
        FE[React Frontend]
    end

    subgraph API
        RT[FastAPI Routes]
    end

    subgraph Application
        SVC[Services]
        ORCH[Orchestrator]
        ENG[Engines]
        EVAL[Evaluation]
    end

    subgraph Infrastructure
        REPO[Repositories]
        CACHE[Redis Cache]
    end

    FE -->|HTTP| RT
    RT --> SVC
    SVC --> ORCH
    SVC --> REPO
    ORCH --> ENG
    ORCH --> EVAL
    SVC --> CACHE
    CACHE --> Redis[(Redis)]
```

### Verification Pipeline (Planned)

```mermaid
sequenceDiagram
    participant Client
    participant API
    participant Orchestrator
    participant ImageEngine
    participant DamageEngine
    participant Evaluator
    participant Cache

    Client->>API: POST /claims/verify
    API->>Orchestrator: execute(claim_id)
    Orchestrator->>ImageEngine: preprocess & validate
    Orchestrator->>DamageEngine: detect damage
    Orchestrator->>Evaluator: aggregate results
    Evaluator-->>Orchestrator: VerificationResult
    Orchestrator->>Cache: store result
    Orchestrator-->>API: VerificationResult
    API-->>Client: 200 OK
```

## Project Structure

```
claimaware/
├── backend/
│   ├── app/
│   │   ├── api/              # HTTP routes (v1)
│   │   ├── cache/            # Redis cache layer + ICacheService
│   │   ├── config/           # Pydantic Settings
│   │   ├── core/             # Dependency injection
│   │   ├── engines/          # OpenCV/ML image & damage engines
│   │   ├── evaluation/       # Scoring & decision aggregation
│   │   ├── logging/          # Structured logging setup
│   │   ├── models/           # Domain entities
│   │   ├── orchestrator/     # Pipeline coordination
│   │   ├── repositories/     # Persistence layer
│   │   ├── schemas/          # API request/response DTOs
│   │   ├── services/         # Business service contracts
│   │   └── main.py           # Application factory
│   ├── docs/                 # Backend documentation
│   ├── tests/                # Pytest suite
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/       # UI components
│   │   ├── pages/            # Route pages
│   │   ├── services/         # API client
│   │   └── types/            # TypeScript interfaces
│   ├── Dockerfile
│   └── nginx.conf
├── docker-compose.yml
└── README.md
```

## SOLID Design Principles

| Principle | Implementation |
|-----------|----------------|
| **S** — Single Responsibility | Each layer owns one concern (API, service, repository, engine) |
| **O** — Open/Closed | Extend via new engine/evaluator implementations without modifying orchestrator contracts |
| **L** — Liskov Substitution | All concrete classes implement their ABC interfaces |
| **I** — Interface Segregation | Focused interfaces: `IClaimService`, `IDamageDetectionEngine`, `ICacheService` |
| **D** — Dependency Inversion | FastAPI `Depends()` injects abstractions; services depend on interfaces, not concretions |

## Dependency Injection

Backend DI is centralized in `app/core/dependencies.py`:

```python
def get_claim_service(
    repository: Annotated[IClaimRepository, Depends(get_claim_repository)],
) -> IClaimService:
    return ClaimService(claim_repository=repository)
```

Routes receive interface types via FastAPI's dependency injection system, enabling easy mocking in tests.

## API Endpoints (Placeholder)

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v1/health` | Liveness probe |
| GET | `/api/v1/health/ready` | Readiness probe (Redis) |
| POST | `/api/v1/claims` | Create claim (501) |
| GET | `/api/v1/claims/{id}` | Get claim (501) |
| POST | `/api/v1/claims/verify` | Verify claim (501) |
| GET | `/api/v1/claims/{id}/status` | Claim status (501) |

## Development

```bash
# Backend tests
cd backend && pip install -r requirements.txt && pytest

# Frontend build
cd frontend && npm run build

# Lint backend
cd backend && ruff check app tests
```

## Hackathon Implementation Guide

1. **Repository** — Implement `InMemoryClaimRepository` or add PostgreSQL
2. **Engines** — Wire OpenCV in `OpenCVImageAnalysisEngine` and `OpenCVDamageDetectionEngine`
3. **Evaluator** — Use Pandas in `ClaimEvaluator` for scoring aggregation
4. **Orchestrator** — Connect engines in `VerificationOrchestrator.execute()`
5. **Services** — Delegate from services to repository/orchestrator
6. **Frontend** — Implement `ClaimApiClient` methods and build UI forms

## License

MIT — Hackathon use.
