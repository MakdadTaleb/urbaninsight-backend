import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from api.routes.hitl import router as hitl_router, resolve_router
from api.routes import auth, dashboard, geometry, images, reports, hitl
from api.limiter import limiter
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("UrbanInsight API starting...")
    yield
    print("UrbanInsight API shutting down...")


api = FastAPI(
    title="UrbanInsight API",
    description="Urban Analysis Backend",
    version="2.0.0",
    lifespan=lifespan
)

# Rate Limiter
api.state.limiter = limiter
api.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS - مشان Flutter يتكلم مع الباك اند
api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
api.include_router(auth.router, prefix="/api")
api.include_router(images.router, prefix="/api")
api.include_router(dashboard.router, prefix="/api")
api.include_router(hitl_router,    prefix="/api")
api.include_router(resolve_router, prefix="/api")
api.include_router(geometry.router, prefix="/api")


@api.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "version": "2.0.0"
    }