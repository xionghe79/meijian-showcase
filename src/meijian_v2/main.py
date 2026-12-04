"""Local experiment with bounded in-memory Mock photo intake."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from .local_mock_api import router
from .local_live_api import router as live_router
from .public_demo import router as demo_router


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    version: Literal["0.0.1"] = "0.0.1"


app = FastAPI(title="Meijian V2 - Local Experiment Only", version="0.0.1")
app.include_router(router)
app.include_router(live_router)
app.include_router(demo_router)


@app.middleware('http')
async def private_mock_response(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith(('/api/v1/mock', '/api/v1/live')):
        response.headers['Cache-Control'] = 'no-store'
    return response


@app.exception_handler(RequestValidationError)
async def invalid_request(request, error):
    return JSONResponse(status_code=422, content={'detail': 'REQUEST_INVALID'})


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()
