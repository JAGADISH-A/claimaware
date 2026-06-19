"""Architecture and API documentation."""

# ClaimAware Backend Documentation

See the root README for architecture overview.

## API Documentation

When running locally, interactive docs are available at:

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Layer Responsibilities

| Layer | Responsibility |
|-------|----------------|
| API | HTTP routing, request validation, response serialization |
| Services | Business orchestration contracts |
| Repositories | Data persistence contracts |
| Orchestrator | Multi-stage pipeline coordination |
| Engines | Image analysis and damage detection |
| Evaluation | Scoring and decision aggregation |
| Cache | Distributed caching via Redis |
