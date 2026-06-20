"""API v1 route aggregation."""

from fastapi import APIRouter

from app.api.v1.endpoints import claims, health, metrics

api_v1_router = APIRouter()
api_v1_router.include_router(health.router, tags=["Health"])
api_v1_router.include_router(metrics.router, tags=["Metrics"])
api_v1_router.include_router(claims.router, prefix="/claims", tags=["Claims"])
