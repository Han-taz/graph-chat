"""API V1 Router Collection"""

from fastapi import APIRouter

from app.api.v1.endpoints import chat

api_router = APIRouter()

# Include endpoint routers
api_router.include_router(
    chat.router,
    prefix="/chat",
    tags=["chat"],
)


# Health check endpoint
@api_router.get("/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint"""
    return {"status": "healthy", "version": "0.1.0"}
