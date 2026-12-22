import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from http import HTTPStatus

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.types import Lifespan

from agent_gateway.api.auth import authenticate
from agent_gateway.api.ratelimit import RateLimiter
from agent_gateway.api.schemas import (
    ErrorBody,
    RunRecord,
    RunRequest,
    RunResponse,
    TemplateCreate,
    TemplateName,
    TemplateVersion,
    Trace,
)
from agent_gateway.api.sse import EventStreamResponse
from agent_gateway.config import Settings
from agent_gateway.config.models import GatewayConfig
from agent_gateway.core.errors import GatewayError
from agent_gateway.core.run_service import Clock, RunService
from agent_gateway.providers.base import Provider
from agent_gateway.store.base import Store

logger = logging.getLogger(__name__)


@dataclass
class Dependencies:
    settings: Settings
    registry: GatewayConfig
    providers: dict[str, Provider]
    store: Store
    clock: Clock
    sleep: Callable[[float], Awaitable[None]]
    new_id: Callable[[str], str]


def error_response(status: int, code: str, message: str, headers: dict | None = None) -> JSONResponse:
    body = ErrorBody(code=code, message=message)
    return JSONResponse(body.model_dump(), status_code=status, headers=headers)


def create_app(deps: Dependencies, *, lifespan: Lifespan | None = None) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, lifespan=lifespan)
    service = RunService(deps.registry, deps.providers, deps.store, deps.clock, deps.sleep, deps.new_id)

    limiter = RateLimiter(lambda: deps.clock.monotonic())

    @app.middleware("http")
    async def require_token(request: Request, call_next):
        if request.url.path != "/openapi.json":
            caller = authenticate(request.headers.get("authorization", ""), deps.settings.tokens)
            if caller is None:
                return error_response(401, "unauthorized", "valid bearer token required",
                                      {"WWW-Authenticate": "Bearer"})
            request.state.caller = caller
        try:
            return await call_next(request)
        except Exception as error:
            logger.error("gateway unexpected_error=%s", type(error).__name__)
            return error_response(500, "internal_error", "internal error")

    @app.exception_handler(GatewayError)
    async def gateway_error(request: Request, error: GatewayError):
        return error_response(error.status, error.code, str(error), error.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        details = error.errors()
        if any(item["type"] == "json_schema_object_required" for item in details):
            return error_response(422, "invalid_request", "json_schema top-level type must be object")
        fields = sorted({str(item["loc"][1]) for item in details if len(item["loc"]) > 1
                         and item["loc"][0] in {"body", "path"} and isinstance(item["loc"][1], str)})
        known_fields = set(RunRequest.model_fields) | {"content", "name"}
        fields = sorted(known_fields.intersection(fields))
        message = f"invalid fields: {', '.join(fields)}" if fields else "invalid request"
        return error_response(422, "invalid_request", message)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException):
        return error_response(error.status_code, "http_error", HTTPStatus(error.status_code).phrase, error.headers)

    @app.post(
        "/v1/runs", response_model=RunResponse,
        responses={200: {"content": {"text/event-stream": {}}}, 409: {"model": ErrorBody}},
    )
    async def create_run(body: RunRequest, request: Request, response: Response) -> RunResponse | EventStreamResponse:
        name = body.model or deps.registry.default_model
        model = deps.registry.models.get(name)
        if model is None:
            raise GatewayError(404, "model_not_found", "model not found")
        body = body.model_copy(update={"model": name})
        caller = request.state.caller
        key = (caller, name)
        window = await limiter.accept(key, model.rate_limit)
        try:
            if body.stream:
                run_id, trace_id, events = await service.stream_run(caller, body)
                return EventStreamResponse(run_id, trace_id, events)
            result = await service.create_run(caller, body)
        except GatewayError as error:
            if error.status in {404, 422}:
                await limiter.release(key, window)
            raise
        response.headers.update({"X-Run-Id": result.run_id, "X-Trace-Id": result.trace_id})
        return result

    @app.post("/v1/runs/{run_id}/cancel", status_code=202)
    async def cancel_run(run_id: str) -> RunRecord:
        return await service.cancel_run(run_id)

    @app.get("/v1/runs/{run_id}")
    async def get_run(run_id: str) -> RunRecord:
        run = await deps.store.get_run(run_id)
        if run is None:
            raise GatewayError(404, "run_not_found", "run not found")
        return run

    @app.get("/v1/traces/{trace_id}")
    async def get_trace(trace_id: str) -> Trace:
        trace = await deps.store.get_trace(trace_id)
        if trace is None:
            raise GatewayError(404, "trace_not_found", "trace not found")
        return trace

    @app.post("/v1/templates/{name}", status_code=201)
    async def create_template(name: TemplateName, body: TemplateCreate) -> TemplateVersion:
        return await deps.store.create_template_version(name, body.content, deps.clock.now())

    @app.get("/v1/templates/{name}")
    async def list_templates(name: TemplateName) -> list[TemplateVersion]:
        versions = await deps.store.list_template_versions(name)
        if not versions:
            raise GatewayError(404, "template_not_found", "template not found")
        return versions

    return app
