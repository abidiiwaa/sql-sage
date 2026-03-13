"""
FastAPI application for sql-sage inference.

Endpoints:
  POST /v1/sql/generate  — natural language → SQL
  GET  /v1/health        — liveness check
  GET  /docs             — auto-generated OpenAPI docs (FastAPI built-in)
"""

import logging
import os
import uuid
from contextlib import asynccontextmanager

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from src.serving import inference
from src.serving.middleware import RequestLoggingMiddleware
from src.serving.schemas import ErrorResponse, HealthResponse, SQLRequest, SQLResponse

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger("sql-sage")


# ── App lifecycle ─────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load serve config
    config_path = os.getenv("SERVE_CONFIG", "configs/serve_config.yaml")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)["serve"]

    model_path = os.getenv("MODEL_PATH", cfg["merged_model_path"])
    logger.info(f"Loading model from {model_path}...")
    inference.load_model(model_path)
    logger.info("Model ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="sql-sage",
    description="QLoRA fine-tuned Phi-3.5-mini for Text-to-SQL. Achieves ~80% EX on Spider dev.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(RequestLoggingMiddleware)


# ── Exception handler ─────────────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    logger.exception(f"Unhandled error for request {request_id}: {exc}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(detail=str(exc), request_id=request_id).model_dump(),
    )


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/v1/health", response_model=HealthResponse, tags=["meta"])
async def health():
    return HealthResponse(
        status="ok" if inference.is_loaded() else "degraded",
        model_loaded=inference.is_loaded(),
        device=inference.get_device(),
    )


@app.post("/v1/sql/generate", response_model=SQLResponse, tags=["inference"])
async def generate_sql(req: SQLRequest, request: Request):
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))

    if not inference.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    try:
        result = inference.generate(
            question=req.question,
            schema_sql=req.schema,
            dialect=req.dialect,
            max_new_tokens=req.max_new_tokens,
        )
    except Exception as e:
        logger.error(f"Inference error [{request_id}]: {e}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    return SQLResponse(
        sql=result["sql"],
        is_valid=result["is_valid"],
        dialect=req.dialect,
        latency_ms=result["latency_ms"],
        tokens_generated=result["tokens_generated"],
        model_version=result["model_path"],
        request_id=request_id,
    )
