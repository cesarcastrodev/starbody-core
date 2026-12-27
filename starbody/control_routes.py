"""Control-plane routes, loaded only with the serving extra."""

import hmac
from typing import Any, Callable, Optional

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from starbody.control_layers import LAYER3_SENSOR_ENVELOPE, inspect_control_plane_architecture

from starbody.crypto import StarbodyPolicyError


def configure_auth(
    srv_app: FastAPI, effective_api_key: Optional[str], effective_admin_key: Optional[str],
) -> Callable:
    """Install optional inference authentication and return a mandatory admin check."""
    if effective_admin_key is not None:
        if not effective_admin_key.strip() or effective_admin_key != effective_admin_key.strip():
            raise ValueError("Admin key must be nonempty and have no surrounding whitespace.")
        if effective_admin_key == effective_api_key:
            raise ValueError("Admin and inference keys must be distinct.")

    def _extract_token(request: Request) -> str:
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            return auth_header[7:].strip()
        if request.headers.get("x-api-key"):
            return request.headers.get("x-api-key", "").strip()
        if request.headers.get("x-starbody-admin-key"):
            return request.headers.get("x-starbody-admin-key", "").strip()
        return ""

    def _require_admin(request: Request) -> None:
        if not effective_admin_key:
            raise HTTPException(status_code=403, detail="Administration is disabled.")
        candidates = [
            request.headers.get("x-starbody-admin-key", "").strip(),
            _extract_token(request),
        ]
        if not any(c and hmac.compare_digest(c.encode(), effective_admin_key.encode()) for c in candidates):
            raise HTTPException(status_code=403, detail="Admin credentials required.")

    if effective_api_key:
        @srv_app.middleware("http")
        async def _bearer_auth_middleware(request: Request, call_next: Any) -> Any:
            if request.url.path == "/health":
                return await call_next(request)
            token = _extract_token(request)
            api_ok = bool(token and hmac.compare_digest(token.encode(), effective_api_key.encode()))
            admin_ok = bool(effective_admin_key and token and hmac.compare_digest(token.encode(), effective_admin_key.encode()))
            if not (api_ok or admin_ok):
                return JSONResponse(
                    status_code=401,
                    content={
                        "error": {
                            "message": "Invalid or missing API key.",
                            "type": "authentication_error",
                            "code": "invalid_api_key",
                        }
                    },
                    headers={"WWW-Authenticate": "Bearer"},
                )
            return await call_next(request)

    return _require_admin


def register_control_routes(app: FastAPI, runtime: Any, require_admin: Callable) -> None:
    @app.get("/v1/starbody/control_plane")
    def control_plane_status() -> JSONResponse:
        with runtime._metrics_lock:
            cp_metrics = {
                "requests_total": int(runtime._metrics["requests_total"]),
                "control_overhead_ms_avg": round(
                    runtime._metrics["control_overhead_ms_sum"] / runtime._metrics["control_overhead_count"],
                    4,
                )
                if runtime._metrics["control_overhead_count"] > 0
                else 0.0,
                "tier3_halts_total": int(runtime._metrics["tier3_halts_total"]),
                "tool_blocks_total": int(runtime._metrics["tool_blocks_total"]),
            }
        return JSONResponse({
            "enabled": runtime.temporal_os is not None,
            "sync_free": runtime.temporal_os is not None,
            "guard_decode_mode": runtime.guard_decode_mode,
            "architecture": inspect_control_plane_architecture(),
            "sensor_envelope": dict(LAYER3_SENSOR_ENVELOPE),
            "admission_gates": runtime.list_admission_gates(),
            "summary": runtime.temporal_os.summary() if runtime.temporal_os is not None else None,
            "metrics": cp_metrics,
        })

    @app.post("/v1/starbody/tools/authorize")
    def authorize_tool_endpoint(body: dict = Body(...)) -> JSONResponse:
        if runtime.temporal_os is None:
            raise HTTPException(status_code=400, detail="Control plane is not enabled on this server.")
        agent_id = str(body.get("agent_id") or "").strip()
        tool_name = str(body.get("tool_name") or "").strip()
        if not agent_id or not tool_name:
            raise HTTPException(status_code=400, detail="Both `agent_id` and `tool_name` are required.")
        if not isinstance(body.get("execute", True), bool):
            raise HTTPException(status_code=400, detail="execute must be a boolean.")
        if body.get("store_id", "serve_rag") != "serve_rag":
            raise HTTPException(status_code=400, detail="HTTP tools use the server's default store.")
        if "e_perp_observed" in body:
            raise HTTPException(status_code=400, detail="Tool telemetry is server-controlled.")
        res = runtime.authorize_and_execute_tool(
            agent_id=agent_id,
            tool_name=tool_name,
            arg=str(body.get("arg") or ""),
            reversibility_class=body.get("reversibility_class"),
            human_attestation=body.get("human_attestation"),
            dst=body.get("dst"),
            execute=body.get("execute", True),
            admission_context=body.get("admission_context") if isinstance(body.get("admission_context"), dict) else None,
        )
        return JSONResponse(res, status_code=403 if res["blocked"] else 200)

    def control(request: Request) -> Any:
        require_admin(request)
        if runtime.temporal_os is None:
            raise HTTPException(400, "Control plane is disabled.")
        return runtime.temporal_os

    def invoke(fn: Callable, *args: Any, **kwargs: Any) -> dict:
        try:
            return fn(*args, **kwargs)
        except StarbodyPolicyError as exc:
            raise HTTPException(403, "Operator approval denied.") from exc
        except ValueError as exc:
            raise HTTPException(400, "Invalid control parameters.") from exc

    @app.post("/v1/starbody/control_plane/challenge")
    def challenge(request: Request, body: dict = Body(...)) -> dict:
        cp = control(request)
        return invoke(
            cp.approval_challenge, body.get("action"), agent_id=body.get("agent_id"),
            new_dose=body.get("new_dose"),
        )

    @app.post("/v1/starbody/control_plane/resume")
    def resume(request: Request, body: dict = Body(...)) -> dict:
        cp = control(request)
        return invoke(cp.resume_from_halt_with_attestation, body.get("approval"), new_dose=body.get("new_dose"))

    @app.post("/v1/starbody/control_plane/reanchor")
    def reanchor(request: Request, body: dict = Body(...)) -> dict:
        cp = control(request)
        return invoke(cp.reanchor_with_attestation, body.get("agent_id"), approval=body.get("approval"))
