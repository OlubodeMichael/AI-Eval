"""Optional standalone FastAPI app for the HTTP connector.

An existing application can include ``http_connector_router`` instead of
starting this app.
"""

from fastapi import FastAPI

from ai_eval.api.concurrent_routes import router as concurrent_router
from ai_eval.api.cost_routes import router as cost_router
from ai_eval.api.http_routes import router as http_connector_router
from ai_eval.api.langfuse_routes import router as langfuse_router
from ai_eval.api.performance_routes import router as performance_router
from ai_eval.api.usage_routes import router as usage_router

app = FastAPI(
    title="AI Eval",
    version="0.1.0",
    summary="Collect AI application outputs for evaluation.",
)
app.include_router(http_connector_router)
app.include_router(concurrent_router)
app.include_router(usage_router)
app.include_router(cost_router)
app.include_router(performance_router)
app.include_router(langfuse_router)
