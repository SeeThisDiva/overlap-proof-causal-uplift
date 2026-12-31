"""Production FastAPI service for off-policy evaluation and USD budget simulation.

Exposes validated Pydantic v2 endpoints with structured JSON request logging,
request-ID propagation, and per-request latency headers.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .budget_sim import simulate_campaign_policy
from .ope import (
    OPEResult,
    estimate_clipped_ips,
    estimate_ips,
    estimate_snips,
    evaluate_all_ope_estimators,
)
from .utils import format_usd, format_usd_compact

SERVICE_NAME = "causal-uplift-ope"
SERVICE_VERSION = "1.0.0"


class _JsonLogFormatter(logging.Formatter):
    """Emit single-line structured JSON logs for observability pipelines."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for attr in ("request_id", "method", "path", "status_code", "latency_ms"):
            val = getattr(record, attr, None)
            if val is not None:
                payload[attr] = val
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _configure_logger() -> logging.Logger:
    logger = logging.getLogger("causal.api")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonLogFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


logger = _configure_logger()


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HealthResponse(_StrictModel):
    status: str
    service: str
    version: str


class OPEEvaluateRequest(_StrictModel):
    reward: list[float] = Field(..., min_length=1)
    action: list[int] = Field(..., min_length=1)
    pscore: list[float] = Field(..., min_length=1)
    action_dist: list[list[float]] | list[list[list[float]]] = Field(..., min_length=1)
    q_hat: list[list[float]] | list[list[list[float]]] | None = None
    position: list[int] | None = None
    clip_thresholds: list[float] = Field(default_factory=lambda: [5.0, 10.0, 20.0, 50.0])
    n_bootstrap: int = Field(default=100, ge=20, le=2000)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    seed: int = 42


class OPEEstimatorSummary(_StrictModel):
    estimator_name: str
    value: float
    ci_low: float
    ci_high: float
    std_error: float
    ess: float
    ess_pct: float
    max_weight: float
    p99_weight: float
    n_clipped: int
    clip_max: float | None
    n_rounds: int


class OPEEvaluateResponse(_StrictModel):
    n_rounds: int
    n_bootstrap: int
    alpha: float
    has_reward_model: bool
    estimators: dict[str, OPEEstimatorSummary]


class BudgetSimulateRequest(_StrictModel):
    scores: list[float] = Field(..., min_length=1)
    y: list[float] = Field(..., min_length=1)
    t: list[int] = Field(..., min_length=1)
    total_budget_usd: float = Field(default=100_000.0, ge=0.0)
    coupon_cost_usd: float = Field(default=15.0, gt=0.0)
    incremental_margin_usd: float = Field(default=180.0, ge=0.0)
    stop_at_breakeven: bool = False
    mu0_true: list[float] | None = None
    tau_true: list[float] | None = None
    n_bootstrap: int = Field(default=100, ge=20, le=2000)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    seed: int = 42


class BudgetFormattedSummary(_StrictModel):
    total_budget: str
    spend: str
    net_profit: str
    net_profit_compact: str
    wasted_spend_sure_things: str
    wasted_spend_sure_things_compact: str


class BudgetSimulateResponse(_StrictModel):
    metrics: dict[str, Any]
    formatted_usd: BudgetFormattedSummary


def _result_to_summary(res: OPEResult) -> OPEEstimatorSummary:
    return OPEEstimatorSummary(
        estimator_name=res.estimator_name,
        value=res.value,
        ci_low=res.ci_low,
        ci_high=res.ci_high,
        std_error=res.std_error,
        ess=res.ess,
        ess_pct=res.ess_pct,
        max_weight=res.max_weight,
        p99_weight=res.p99_weight,
        n_clipped=res.n_clipped,
        clip_max=res.clip_max,
        n_rounds=res.n_rounds,
    )


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    api = FastAPI(
        title="Causal Uplift and OPE Service",
        version=SERVICE_VERSION,
        description="Off-policy evaluation and budgeted USD campaign simulation API.",
    )

    @api.middleware("http")
    async def request_logging_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        t0 = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{latency_ms:.3f}"
        logger.info(
            "http_request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
            },
        )
        return response

    @api.exception_handler(ValueError)
    async def value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @api.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok", service=SERVICE_NAME, version=SERVICE_VERSION)

    @api.post("/v1/ope/evaluate", response_model=OPEEvaluateResponse, tags=["ope"])
    def evaluate_ope(payload: OPEEvaluateRequest) -> OPEEvaluateResponse:
        reward = np.asarray(payload.reward, dtype=np.float64)
        action = np.asarray(payload.action, dtype=np.int64)
        pscore = np.asarray(payload.pscore, dtype=np.float64)
        action_dist = np.asarray(payload.action_dist, dtype=np.float64)
        position = np.asarray(payload.position, dtype=np.int64) if payload.position is not None else None
        q_hat = np.asarray(payload.q_hat, dtype=np.float64) if payload.q_hat is not None else None
        clip_thresholds = tuple(float(c) for c in payload.clip_thresholds)

        if q_hat is not None:
            results = evaluate_all_ope_estimators(
                reward=reward,
                action=action,
                pscore=pscore,
                action_dist=action_dist,
                q_hat=q_hat,
                position=position,
                clip_thresholds=clip_thresholds,
                n_bootstrap=payload.n_bootstrap,
                alpha=payload.alpha,
                seed=payload.seed,
            )
        else:
            results = {
                "ips": estimate_ips(
                    reward=reward,
                    action=action,
                    pscore=pscore,
                    action_dist=action_dist,
                    position=position,
                    n_bootstrap=payload.n_bootstrap,
                    alpha=payload.alpha,
                    seed=payload.seed,
                ),
                "snips": estimate_snips(
                    reward=reward,
                    action=action,
                    pscore=pscore,
                    action_dist=action_dist,
                    position=position,
                    n_bootstrap=payload.n_bootstrap,
                    alpha=payload.alpha,
                    seed=payload.seed,
                ),
            }
            for c in clip_thresholds:
                res = estimate_clipped_ips(
                    reward=reward,
                    action=action,
                    pscore=pscore,
                    action_dist=action_dist,
                    clip_max=c,
                    position=position,
                    n_bootstrap=payload.n_bootstrap,
                    alpha=payload.alpha,
                    seed=payload.seed,
                )
                results[res.estimator_name] = res

        return OPEEvaluateResponse(
            n_rounds=int(reward.size),
            n_bootstrap=payload.n_bootstrap,
            alpha=payload.alpha,
            has_reward_model=q_hat is not None,
            estimators={k: _result_to_summary(v) for k, v in results.items()},
        )

    @api.post("/v1/budget/simulate", response_model=BudgetSimulateResponse, tags=["budget"])
    def simulate_budget(payload: BudgetSimulateRequest) -> BudgetSimulateResponse:
        scores = np.asarray(payload.scores, dtype=np.float64)
        y = np.asarray(payload.y, dtype=np.float64)
        t = np.asarray(payload.t, dtype=np.int64)
        mu0_true = np.asarray(payload.mu0_true, dtype=np.float64) if payload.mu0_true is not None else None
        tau_true = np.asarray(payload.tau_true, dtype=np.float64) if payload.tau_true is not None else None

        metrics = simulate_campaign_policy(
            scores=scores,
            y=y,
            t=t,
            total_budget_usd=payload.total_budget_usd,
            coupon_cost_usd=payload.coupon_cost_usd,
            incremental_margin_usd=payload.incremental_margin_usd,
            stop_at_breakeven=payload.stop_at_breakeven,
            mu0_true=mu0_true,
            tau_true=tau_true,
            n_bootstrap=payload.n_bootstrap,
            alpha=payload.alpha,
            seed=payload.seed,
        )
        formatted = BudgetFormattedSummary(
            total_budget=format_usd(metrics["total_budget_usd"]),
            spend=format_usd(metrics["spend_usd"]),
            net_profit=format_usd(metrics["net_profit_usd"], signed=True),
            net_profit_compact=format_usd_compact(metrics["net_profit_usd"], signed=True),
            wasted_spend_sure_things=format_usd(metrics["wasted_spend_sure_things_usd"]),
            wasted_spend_sure_things_compact=format_usd_compact(metrics["wasted_spend_sure_things_usd"]),
        )
        return BudgetSimulateResponse(metrics=metrics, formatted_usd=formatted)

    return api


app = create_app()
