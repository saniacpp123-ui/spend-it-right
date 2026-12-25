"""
Spend It Right — FastAPI Backend Entrypoint.
Independently deployable REST API service (target: Render).
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.routes import router as v1_router
from app.services.app_state import runtime

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.initialize()
    yield


app = FastAPI(
    title="Spend It Right API",
    description=(
        "AI-native creator campaign planning backend combining real historical YouNiverse "
        "creator data, offline-trained LightGBM + conformal prediction models, three specialist "
        "agents (Trend Scout, Influencer Intel, Campaign Auditor), LangGraph orchestration, "
        "and Google OR-Tools MILP budget optimization."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Strict CORS configuration driven by environment variable
raw_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173",
)
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception):
    logging.getLogger("spend_it_right.api").exception("Unhandled API error: %s", type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "message": "An unexpected error occurred while processing the request.",
        },
    )


app.include_router(v1_router)


@app.get("/")
def root():
    return {
        "service": "Spend It Right API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }
