"""Zero-dependency local HTTP REST API for gpudyno (powers Scalar Docs interactive playground).

Start locally:
    gpudyno api --host 127.0.0.1 --port 8787

Every endpoint maps 1:1 to `docs/openapi.yaml` and includes CORS headers so developers
can execute live H200 simulations directly inside Scalar Docs.
"""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from . import __version__
from .advisor import MODEL_CATALOG
from .hardware import DEFAULT_HOURLY_RATES, SPECS
from .mcp_server import (
    _tool_analyze_kernel,
    _tool_certify_receipt,
    _tool_diff_variants,
    _tool_dryrun_script,
    _tool_predict_op,
    _tool_rank_kernels,
    _tool_size_workload,
    _tool_sol_headroom,
)

POST_ROUTES = {
    "/v1/dryrun": _tool_dryrun_script,
    "/v1/sol": _tool_sol_headroom,
    "/v1/diff": _tool_diff_variants,
    "/v1/rank": _tool_rank_kernels,
    "/v1/kernel/analyze": _tool_analyze_kernel,
    "/v1/predict": _tool_predict_op,
    "/v1/size": _tool_size_workload,
    "/v1/certify": _tool_certify_receipt,
}


def dispatch_http_request(method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    """Pure HTTP router testable without opening a socket."""
    clean_path = urlparse(path).path.rstrip("/") or "/"
    method_up = method.upper()

    if method_up == "GET":
        if clean_path == "/health":
            return HTTPStatus.OK, {"status": "ok", "service": "gpudyno", "version": __version__}
        if clean_path == "/v1/hardware":
            return HTTPStatus.OK, {
                "gpus": {
                    k: {
                        "name": s.name,
                        "arch": s.arch,
                        "sm_count": s.sm_count,
                        "hbm_capacity_gb": s.hbm_capacity_gb,
                        "hbm_peak_tb_s": s.hbm_peak_tb_s,
                        "l2_cache_mib": round(s.l2_cache_bytes / (1024 * 1024), 1),
                        "sustained_tflops": s.sustained_tflops,
                        "abstention_threshold_pct": s.abstention_threshold * 100.0,
                        "hourly_rate_usd": DEFAULT_HOURLY_RATES.get(k),
                    }
                    for k, s in SPECS.items()
                }
            }
        if clean_path == "/v1/models":
            from dataclasses import asdict

            return HTTPStatus.OK, {"models": {k: asdict(v) for k, v in MODEL_CATALOG.items()}}
        return HTTPStatus.NOT_FOUND, {"error": "NotFound", "message": f"Unknown GET endpoint: {clean_path}"}

    if method_up == "POST":
        handler = POST_ROUTES.get(clean_path)
        if handler is None:
            return HTTPStatus.NOT_FOUND, {"error": "NotFound", "message": f"Unknown POST endpoint: {clean_path}"}
        try:
            res = handler(body or {})
            return HTTPStatus.OK, res
        except (ValueError, KeyError, FileNotFoundError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": type(exc).__name__, "message": str(exc)}
        except Exception as exc:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": type(exc).__name__, "message": str(exc)}

    return HTTPStatus.METHOD_NOT_ALLOWED, {"error": "MethodNotAllowed", "message": f"Unsupported method: {method_up}"}


class _GpudynoHTTPHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        status, payload = dispatch_http_request("GET", self.path)
        self._send_json(status, payload)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object.")
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "InvalidJSON", "message": str(exc)})
            return
        status, payload = dispatch_http_request("POST", self.path, body)
        self._send_json(status, payload)

    def log_message(self, fmt: str, *args: Any) -> None:  # pragma: no cover
        return


def create_http_server(host: str = "127.0.0.1", port: int = 8787) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), _GpudynoHTTPHandler)
