"""
Request logging middleware.

Logs every request with a UUID, method, path, status code, and latency.
Uses structured JSON logging — standard in production services.

Each response also includes a X-Request-ID header so callers can
correlate requests across client and server logs.
"""

import json
import logging
import time
import uuid

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("sql-sage.access")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id

        t0 = time.perf_counter()
        response = await call_next(request)
        latency_ms = (time.perf_counter() - t0) * 1000

        log_record = {
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "latency_ms": round(latency_ms, 2),
            "client": request.client.host if request.client else "unknown",
        }
        logger.info(json.dumps(log_record))

        response.headers["X-Request-ID"] = request_id
        return response
