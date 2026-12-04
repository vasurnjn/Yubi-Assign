"""FastAPI REST service with Swagger documentation, validation, and consistent error responses."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from yubi_guard import __version__
from yubi_guard.database import Database
from yubi_guard.evaluation import run_synthetic_evaluation
from yubi_guard.ingestion import IngestionService
from yubi_guard.models import (
    AnalyzedCall,
    AuditVerificationResult,
    BatchCallInput,
    BatchIngestionResponse,
    CallInput,
    DuplicateCallError,
    InvariantViolationError,
    PolicyConfigError,
    ValidationFailureError,
    configure_logging,
)
from yubi_guard.policy_engine import load_policy_config
from yubi_guard.synthetic_data import get_demo_dataset


logger = configure_logging()


def _error_payload(
    error_code: str,
    message: str,
    details: Any = None,
) -> dict[str, Any]:
    return {
        "error_code": error_code,
        "message": message,
        "details": details,
    }


def create_app(
    db_path: Optional[Path | str] = None,
    policy_path: Optional[Path | str] = None,
) -> FastAPI:
    """Create and configure the YubiGuard FastAPI application."""
    resolved_db = db_path or os.environ.get("YUBIGUARD_DB_PATH")
    resolved_policy = policy_path or os.environ.get("YUBIGUARD_POLICY_PATH")

    policy_cfg = load_policy_config(Path(resolved_policy) if resolved_policy else None)
    database = Database(resolved_db)
    ingestion_service = IngestionService(db=database, policy_config=policy_cfg)

    application = FastAPI(
        title="YubiGuard AI Voice Safety & Audit API",
        description=(
            "Deterministic, auditable safety validation and invariant verification "
            "framework for autonomous voice-agent conversations."
        ),
        version=__version__,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    application.state.db = database
    application.state.policy_config = policy_cfg
    application.state.ingestion_service = ingestion_service

    @application.exception_handler(DuplicateCallError)
    async def duplicate_handler(_: Request, exc: DuplicateCallError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content=_error_payload("DUPLICATE_CALL", str(exc)),
        )

    @application.exception_handler(ValidationFailureError)
    async def validation_failure_handler(
        _: Request, exc: ValidationFailureError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=_error_payload("VALIDATION_ERROR", str(exc)),
        )

    @application.exception_handler(RequestValidationError)
    async def request_validation_handler(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=_error_payload(
                "VALIDATION_ERROR",
                "Request payload validation failed.",
                details=exc.errors(),
            ),
        )

    @application.exception_handler(InvariantViolationError)
    async def invariant_handler(
        _: Request, exc: InvariantViolationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload("INVARIANT_VIOLATION", str(exc)),
        )

    @application.exception_handler(PolicyConfigError)
    async def policy_handler(_: Request, exc: PolicyConfigError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload("POLICY_CONFIG_ERROR", str(exc)),
        )

    @application.exception_handler(HTTPException)
    async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload("HTTP_ERROR", str(exc.detail)),
        )

    @application.get("/health", tags=["System"])
    def health() -> dict[str, Any]:
        audit_res = application.state.db.verify_audit_integrity()
        cfg = application.state.policy_config
        return {
            "status": "ok",
            "service": "YubiGuard",
            "version": __version__,
            "policy_set": cfg.policy_set_name,
            "policy_version": cfg.version,
            "policy_rules_count": len(cfg.rules),
            "audit_integrity_valid": audit_res.valid,
            "checked_audit_events": audit_res.checked_events,
        }

    @application.post(
        "/calls",
        response_model=AnalyzedCall,
        status_code=status.HTTP_201_CREATED,
        tags=["Ingestion"],
    )
    def ingest_single_call(call: CallInput) -> AnalyzedCall:
        return application.state.ingestion_service.ingest_call(call)

    @application.post(
        "/calls/batch",
        response_model=BatchIngestionResponse,
        status_code=status.HTTP_200_OK,
        tags=["Ingestion"],
    )
    def ingest_batch_calls(batch: BatchCallInput) -> BatchIngestionResponse:
        return application.state.ingestion_service.ingest_batch(batch.calls)

    @application.get("/calls", tags=["Queries"])
    def list_calls(
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0),
        decision: Optional[str] = Query(None),
        agent_id: Optional[str] = Query(None),
        min_risk: Optional[float] = Query(None, ge=0.0, le=100.0),
    ) -> dict[str, Any]:
        return application.state.db.list_calls(
            limit=limit,
            offset=offset,
            decision=decision,
            agent_id=agent_id,
            min_risk=min_risk,
        )

    @application.get("/calls/{call_id}", tags=["Queries"])
    def get_call_details(call_id: str) -> dict[str, Any]:
        record = application.state.db.get_call(call_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Call '{call_id}' not found.",
            )
        return record

    @application.get("/findings", tags=["Queries"])
    def list_findings(
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0),
        severity: Optional[str] = Query(None),
        category: Optional[str] = Query(None),
        call_id: Optional[str] = Query(None),
    ) -> dict[str, Any]:
        return application.state.db.list_findings(
            limit=limit,
            offset=offset,
            severity=severity,
            category=category,
            call_id=call_id,
        )

    @application.get("/analytics", tags=["Analytics"])
    def get_analytics() -> dict[str, Any]:
        return application.state.db.get_analytics()

    @application.get(
        "/audit/verify",
        response_model=AuditVerificationResult,
        tags=["Audit"],
    )
    def verify_audit() -> AuditVerificationResult:
        return application.state.db.verify_audit_integrity()

    @application.get("/audit/events", tags=["Audit"])
    def list_audit_events(
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0),
    ) -> dict[str, Any]:
        return application.state.db.list_audit_events(limit=limit, offset=offset)

    @application.post("/demo/load", response_model=BatchIngestionResponse, tags=["Demo"])
    def load_demo_data() -> BatchIngestionResponse:
        demo_calls = get_demo_dataset()
        return application.state.ingestion_service.ingest_batch(demo_calls)

    @application.get("/evaluation/synthetic", tags=["Evaluation"])
    def evaluate_synthetic() -> dict[str, Any]:
        report = run_synthetic_evaluation(application.state.policy_config)
        return report.to_dict()

    return application


app = create_app()
