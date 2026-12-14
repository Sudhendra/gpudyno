"""Drop-in OpenAI-compatible traffic proxy and live JIT readiness analyzer.

Sit `gpudyno jit proxy` in front of any SGLang or vLLM endpoint with zero code changes:
  gpudyno jit proxy --upstream http://127.0.0.1:30000 --port 8080 --out traces/traffic.jsonl

- Transparently forwards `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/metrics`, `/health`.
- Supports both non-streaming JSON responses and streaming SSE (`stream: true`) while measuring
  real TTFT (time to first token chunk) and TPOT (time per output token).
- Exposes live JIT readiness stats at `GET /_gpudyno/status`.
- Optional `--redact` scrubs API keys, bearer tokens, emails, and phone numbers before writing.
"""

from __future__ import annotations

import http.client
import json
import math
import re
import threading
import time
import urllib.parse
import uuid
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..advisor import resolve_model
from ..hardware import SPECS
from .schema import (
    TrafficAnalysis,
    TrafficRecord,
    append_traffic_record,
    load_traffic_jsonl,
    stable_text_hash,
    utc_now_iso,
)

# Conservative PII / secret redaction patterns when `--redact` is enabled
_REDACT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(sk-[A-Za-z0-9_\-]{16,})\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(Bearer\s+[A-Za-z0-9._\-]{16,})\b", re.IGNORECASE), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[REDACTED_PHONE]"),
]

_CODE_OR_JSON_HINTS = (
    "```",
    '{"',
    "def ",
    "class ",
    "SELECT ",
    "INSERT ",
    "UPDATE ",
    "function ",
    "import ",
    "diff --git",
    "@@ ",
    "<tool_call>",
)


def redact_text(text: str) -> str:
    out = text
    for pat, repl in _REDACT_PATTERNS:
        out = pat.sub(repl, out)
    return out


def redact_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        item = dict(msg)
        if isinstance(item.get("content"), str):
            item["content"] = redact_text(item["content"])
        cleaned.append(item)
    return cleaned


def _approx_token_count(text: str) -> int:
    if not text:
        return 0
    return max(1, int(round(len(text) / 3.8)))


def _extract_messages_and_hashes(endpoint: str, req_body: dict[str, Any]) -> tuple[list[dict[str, Any]], str, str, str]:
    """Normalize chat/completion prompt into messages + (system_hash, prefix_hash, group_key)."""
    if endpoint.endswith("/chat/completions") and isinstance(req_body.get("messages"), list):
        messages = [
            {"role": str(m.get("role", "user")), "content": m.get("content", "")}
            for m in req_body["messages"]
            if isinstance(m, dict)
        ]
    else:
        prompt = req_body.get("prompt", "")
        if isinstance(prompt, list):
            prompt = "\n".join(str(x) for x in prompt)
        messages = [{"role": "user", "content": str(prompt)}]

    sys_parts = [str(m.get("content", "")) for m in messages if m.get("role") == "system"]
    sys_text = "\n".join(sys_parts)
    system_hash = stable_text_hash(sys_text) if sys_text else "no_system"

    # Prefix hash covers system prompt + leading prefix of the first user turn (for prefix-reuse measurement)
    first_user = next((str(m.get("content", "")) for m in messages if m.get("role") == "user"), "")
    prefix_basis = f"{sys_text}\n---\n{first_user[:256]}"
    prefix_hash = stable_text_hash(prefix_basis)

    # Group key for leak-proof 80/20 splits: tie together identical/near-identical user tasks or sessions
    # Using normalized first user prompt (first 160 chars) + system hash ensures multi-turn threads
    # from the same session stay on the same side of the train/holdout boundary.
    norm_user = " ".join(first_user.lower().split())[:160]
    group_key = stable_text_hash(f"{system_hash}|{norm_user}")
    return messages, system_hash, prefix_hash, group_key


def _compute_trigram_predictability(texts: list[str]) -> float:
    """Measure structural repetitiveness of model outputs via out-of-sample token trigram concentration.

    Higher values (0.45 - 0.85+) indicate strong recurring templates, code/JSON syntax,
    or domain phrasing where traffic-compiled EAGLE-3 draft heads achieve high acceptance lengths.
    """
    if len(texts) < 2:
        return 0.0
    # Split texts into first half (reference) and second half (probe) to avoid memorizing a single output
    mid = max(1, len(texts) // 2)
    ref_trigrams: Counter[tuple[str, str, str]] = Counter()
    for t in texts[:mid]:
        toks = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", t)[:512]
        for i in range(len(toks) - 2):
            ref_trigrams[(toks[i], toks[i + 1], toks[i + 2])] += 1

    if not ref_trigrams:
        return 0.0

    hits = 0
    total = 0
    for t in texts[mid:]:
        toks = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", t)[:512]
        for i in range(len(toks) - 2):
            total += 1
            if (toks[i], toks[i + 1], toks[i + 2]) in ref_trigrams:
                hits += 1
    if total == 0:
        return 0.0
    return round(min(1.0, max(0.0, hits / total)), 4)


def _estimate_eagle3_draft_gb(target_params_b: float, hidden_dim: int) -> float:
    """Approximate VRAM footprint of a single-layer EAGLE-3 / P-EAGLE draft head (BF16).

    An EAGLE-3 drafter typically consists of a feature-fusion projection + 1 transformer decoder layer
    (reusing the frozen target LM head/embeddings or a compact vocab subset), roughly 0.35B - 1.4B params.
    """
    # Rough parameter estimate: fusion proj + 1 layer + optional draft LM head projection
    layer_params_b = max(0.25, min(1.5, (hidden_dim / 4096.0) ** 2 * 0.45 + target_params_b * 0.008))
    return round(layer_params_b * 2.0 + 0.35, 2)  # BF16 weights + small activation/workspace buffer


def analyze_traffic_records(
    records: list[TrafficRecord],
    source_path: str = "<memory>",
    target_model: str | None = None,
    gpu_key: str = "h200",
    dtype: str = "fp8",
) -> TrafficAnalysis:
    """Analyze captured traffic to quantify JIT speculative-compilation readiness & modeled speedup."""
    gk = gpu_key.lower()
    hw = SPECS.get(gk, SPECS["h200"])
    valid = [r for r in records if r.status_code == 200 and r.completion_text.strip()]
    unique_models = sorted({r.model for r in valid if r.model})
    resolved_model_name = target_model or (unique_models[0] if unique_models else "llama-3.3-70b")
    mspec = resolve_model(resolved_model_name)

    bytes_per_param = {"bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "nvfp4": 0.55, "int4": 0.55}.get(dtype.lower(), 1.0)
    target_weights_gb = round(mspec.params_b * bytes_per_param, 2)
    draft_gb = _estimate_eagle3_draft_gb(mspec.params_b, mspec.hidden_dim)
    # Require weights + draft + >= 12 GB KV/runtime headroom
    draft_fits = (target_weights_gb + draft_gb + 12.0) <= hw.hbm_capacity_gb

    if not valid:
        return TrafficAnalysis(
            source_path=source_path,
            total_requests=len(records),
            valid_requests=0,
            unique_models=unique_models,
            target_model=resolved_model_name,
            gpu_key=gk,
            dtype=dtype,
            mean_prompt_tokens=0.0,
            mean_completion_tokens=0.0,
            p95_completion_tokens=0.0,
            mean_ttft_ms=None,
            mean_tpot_ms=None,
            unique_system_prompts=0,
            prefix_reuse_ratio=0.0,
            output_trigram_predictability=0.0,
            json_or_code_ratio=0.0,
            estimated_concurrency=0.0,
            regime="HBM_DECODE_SWEET_SPOT",
            target_weights_gb=target_weights_gb,
            eagle3_draft_gb=draft_gb,
            gpu_vram_gb=hw.hbm_capacity_gb,
            draft_fits_vram=draft_fits,
            breakeven_accept_len=1.35,
            projected_generic_accept_len=2.4,
            projected_compiled_accept_len=2.4,
            projected_lossless_speedup_range=[1.0, 1.0],
            jit_readiness="NEED_MORE_SAMPLES",
            recommendations=["Capture at least 100+ real traffic completions with `gpudyno jit proxy` before compiling."],
        )

    prompt_toks = [r.prompt_tokens or _approx_token_count(json.dumps(r.messages)) for r in valid]
    comp_toks = [r.completion_tokens or _approx_token_count(r.completion_text) for r in valid]
    ttfts = [r.ttft_ms for r in valid if r.ttft_ms is not None and r.ttft_ms > 0]
    tpots = [r.tpot_ms for r in valid if r.tpot_ms is not None and r.tpot_ms > 0]

    mean_p = sum(prompt_toks) / len(prompt_toks)
    mean_c = sum(comp_toks) / len(comp_toks)
    sorted_c = sorted(comp_toks)
    p95_c = float(sorted_c[min(len(sorted_c) - 1, int(math.ceil(0.95 * len(sorted_c))) - 1)])

    sys_counts = Counter(r.system_hash for r in valid if r.system_hash)
    prefix_counts = Counter(r.prefix_hash for r in valid if r.prefix_hash)
    repeated_prefix_reqs = sum(c for c in prefix_counts.values() if c > 1)
    # If system prompts are shared across many requests, also count that domain structure
    repeated_sys_reqs = sum(c for k, c in sys_counts.items() if k != "no_system" and c > 1)
    prefix_reuse = max(repeated_prefix_reqs, repeated_sys_reqs) / len(valid)

    trigram_pred = _compute_trigram_predictability([r.completion_text for r in valid])
    structured_hits = sum(
        1
        for r in valid
        if any(hint in r.completion_text for hint in _CODE_OR_JSON_HINTS)
        or (r.completion_text.lstrip().startswith("{") and r.completion_text.rstrip().endswith("}"))
    )
    json_code_ratio = structured_hits / len(valid)

    # Estimate effective concurrency from timestamps + total_ms if timestamps span > 1s
    est_conc = 1.0
    if len(valid) >= 4:
        try:
            times = sorted(datetime.fromisoformat(r.ts_utc.replace("Z", "+00:00")).timestamp() for r in valid)
            span_s = max(0.0, times[-1] - times[0])
            if span_s >= 1.0:
                total_busy_s = sum(max(0.01, r.total_ms / 1000.0) for r in valid)
                est_conc = round(max(1.0, total_busy_s / span_s), 2)
        except Exception:
            est_conc = 1.0

    # Determine physics regime
    if est_conc >= 48.0:
        regime = "HIGH_CONCURRENCY_COMPUTE_BOUND"
    elif mean_p > 8.0 * max(1.0, mean_c) and mean_c < 40.0:
        regime = "PREFILL_HEAVY"
    else:
        regime = "HBM_DECODE_SWEET_SPOT"

    # Breakeven acceptance length accounts for draft forward + tree verification overhead (~15-30%)
    draft_overhead = 0.22 if mspec.active_params_b >= 20.0 else 0.30
    breakeven_tau = round(1.0 + draft_overhead + 0.12, 2)

    # Honest MODELED projection of traffic-compiled EAGLE-3 acceptance length from structural signals
    generic_tau = round(2.2 + 0.6 * json_code_ratio, 2)
    compiled_tau = round(
        min(8.5, max(generic_tau + 0.4, 2.6 + 3.6 * trigram_pred + 1.4 * json_code_ratio + 0.8 * prefix_reuse)),
        2,
    )
    # Effective lossless decode speedup = tau / (1 + draft_overhead), attenuated by concurrency
    conc_atten = 1.0 if est_conc <= 8 else (0.80 if est_conc <= 24 else 0.55)
    est_speedup_mid = max(1.0, (compiled_tau / (1.0 + draft_overhead)) * conc_atten)
    speedup_lo = round(max(1.0, est_speedup_mid * 0.78), 2)
    speedup_hi = round(max(speedup_lo, est_speedup_mid * 1.15), 2)

    recs: list[str] = []
    if not draft_fits:
        readiness = "VRAM_OOM"
        recs.append(
            f"Target ({target_weights_gb:.1f} GB) + EAGLE-3 draft ({draft_gb:.1f} GB) exceeds 1x {gk.upper()} "
            f"({hw.hbm_capacity_gb:.0f} GB) with KV headroom. Use FP8/NVFP4 or TP=2."
        )
    elif len(valid) < 50:
        readiness = "NEED_MORE_SAMPLES"
        recs.append(
            f"Captured {len(valid)} completions. Capture >= 1,000 requests (minimum 50 for smoke tests) "
            "before compiling a production EAGLE-3 drafter."
        )
    elif regime == "HIGH_CONCURRENCY_COMPUTE_BOUND":
        readiness = "LOW_GAIN_EXPECTED"
        recs.append(
            f"Estimated concurrency ({est_conc:.1f}) sits in the compute-bound regime; speculative draft gains "
            "shrink at high batch sizes. Consider P-EAGLE (K=3) or model distillation."
        )
    elif regime == "PREFILL_HEAVY":
        readiness = "LOW_GAIN_EXPECTED"
        recs.append(
            f"Traffic is prefill-dominated (mean {mean_p:.0f} prompt vs {mean_c:.0f} output tokens). "
            "Enable SGLang RadixAttention / vLLM automatic prefix caching first; spec decode mainly accelerates decode."
        )
    else:
        readiness = "READY"
        recs.append(
            f"Strong JIT candidate: decode-heavy traffic with {trigram_pred*100:.0f}% trigram predictability "
            f"and {json_code_ratio*100:.0f}% structured/code outputs."
        )
        recs.append(
            f"Next step: run `gpudyno jit compile {source_path} --target-model {resolved_model_name} --gpu {gk}` "
            "to build the leak-proof 80/20 split and EAGLE-3 training pipeline."
        )

    return TrafficAnalysis(
        source_path=source_path,
        total_requests=len(records),
        valid_requests=len(valid),
        unique_models=unique_models,
        target_model=resolved_model_name,
        gpu_key=gk,
        dtype=dtype,
        mean_prompt_tokens=round(mean_p, 1),
        mean_completion_tokens=round(mean_c, 1),
        p95_completion_tokens=round(p95_c, 1),
        mean_ttft_ms=round(sum(ttfts) / len(ttfts), 2) if ttfts else None,
        mean_tpot_ms=round(sum(tpots) / len(tpots), 2) if tpots else None,
        unique_system_prompts=len(sys_counts),
        prefix_reuse_ratio=round(prefix_reuse, 4),
        output_trigram_predictability=trigram_pred,
        json_or_code_ratio=round(json_code_ratio, 4),
        estimated_concurrency=est_conc,
        regime=regime,
        target_weights_gb=target_weights_gb,
        eagle3_draft_gb=draft_gb,
        gpu_vram_gb=hw.hbm_capacity_gb,
        draft_fits_vram=draft_fits,
        breakeven_accept_len=breakeven_tau,
        projected_generic_accept_len=generic_tau,
        projected_compiled_accept_len=compiled_tau,
        projected_lossless_speedup_range=[speedup_lo, speedup_hi],
        jit_readiness=readiness,
        recommendations=recs,
    )


def analyze_traffic_jsonl(
    path: Path,
    target_model: str | None = None,
    gpu_key: str = "h200",
    dtype: str = "fp8",
) -> TrafficAnalysis:
    records = load_traffic_jsonl(path)
    return analyze_traffic_records(
        records,
        source_path=str(path),
        target_model=target_model,
        gpu_key=gpu_key,
        dtype=dtype,
    )


class JITProxyState:
    """Thread-safe live proxy capture & stats coordinator."""

    def __init__(
        self,
        upstream_url: str,
        output_jsonl: Path,
        redact: bool = False,
        target_model: str | None = None,
        gpu_key: str = "h200",
        dtype: str = "fp8",
    ) -> None:
        parsed = urllib.parse.urlparse(upstream_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid upstream URL: {upstream_url!r}")
        self.upstream_url = upstream_url.rstrip("/")
        self.upstream_scheme = parsed.scheme
        self.upstream_host = parsed.hostname
        self.upstream_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.upstream_base_path = parsed.path.rstrip("/")
        self.output_jsonl = Path(output_jsonl)
        self.redact = redact
        self.target_model = target_model
        self.gpu_key = gpu_key
        self.dtype = dtype
        self._lock = threading.Lock()
        self.records: list[TrafficRecord] = []
        self.started_utc = utc_now_iso()

    def record(self, rec: TrafficRecord) -> None:
        with self._lock:
            self.records.append(rec)
            append_traffic_record(rec, self.output_jsonl)

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = list(self.records)
        analysis = analyze_traffic_records(
            snap,
            source_path=str(self.output_jsonl),
            target_model=self.target_model,
            gpu_key=self.gpu_key,
            dtype=self.dtype,
        )
        return {
            "status": "ok",
            "started_utc": self.started_utc,
            "upstream": self.upstream_url,
            "output_jsonl": str(self.output_jsonl),
            "redact_enabled": self.redact,
            "analysis": analysis.to_dict(),
        }


def _open_upstream_conn(state: JITProxyState, timeout_s: float = 300.0) -> http.client.HTTPConnection:
    if state.upstream_scheme == "https":
        return http.client.HTTPSConnection(state.upstream_host, state.upstream_port, timeout=timeout_s)
    return http.client.HTTPConnection(state.upstream_host, state.upstream_port, timeout=timeout_s)


def _forward_headers(raw_headers: Any) -> dict[str, str]:
    hop_by_hop = {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
    out: dict[str, str] = {}
    for k, v in raw_headers.items():
        if k.lower() not in hop_by_hop:
            out[k] = v
    return out


def create_jit_proxy_server(
    upstream_url: str,
    output_jsonl: Path,
    host: str = "127.0.0.1",
    port: int = 8080,
    redact: bool = False,
    target_model: str | None = None,
    gpu_key: str = "h200",
    dtype: str = "fp8",
) -> tuple[ThreadingHTTPServer, JITProxyState]:
    """Create a thread-safe OpenAI-compatible JIT capture proxy server."""
    state = JITProxyState(
        upstream_url=upstream_url,
        output_jsonl=output_jsonl,
        redact=redact,
        target_model=target_model,
        gpu_key=gpu_key,
        dtype=dtype,
    )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if path == "/_gpudyno/status":
                self._send_json(200, state.status_snapshot())
                return
            self._passthrough("GET", b"")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            path = urllib.parse.urlparse(self.path).path
            if path in ("/v1/chat/completions", "/v1/completions"):
                self._handle_completion(path, body)
                return
            self._passthrough("POST", body)

        def _passthrough(self, method: str, body: bytes) -> None:
            conn = _open_upstream_conn(state)
            try:
                hdrs = _forward_headers(self.headers)
                if body:
                    hdrs["Content-Length"] = str(len(body))
                upstream_path = f"{state.upstream_base_path}{self.path}"
                conn.request(method, upstream_path, body=body if body else None, headers=hdrs)
                resp = conn.getresponse()
                data = resp.read()
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
            except Exception as exc:
                self._send_json(502, {"error": f"upstream_error: {exc}"})
            finally:
                conn.close()

        def _handle_completion(self, path: str, body: bytes) -> None:
            t0 = time.perf_counter()
            try:
                req_json = json.loads(body.decode("utf-8"))
            except Exception:
                self._passthrough("POST", body)
                return

            is_stream = bool(req_json.get("stream", False))
            req_model = str(req_json.get("model") or state.target_model or "unknown")
            messages, sys_hash, prefix_hash, group_key = _extract_messages_and_hashes(path, req_json)
            req_id = f"req_{uuid.uuid4().hex[:12]}"

            conn = _open_upstream_conn(state)
            try:
                hdrs = _forward_headers(self.headers)
                hdrs["Content-Length"] = str(len(body))
                upstream_path = f"{state.upstream_base_path}{self.path}"
                conn.request("POST", upstream_path, body=body, headers=hdrs)
                resp = conn.getresponse()

                if not is_stream:
                    raw_resp = resp.read()
                    total_ms = (time.perf_counter() - t0) * 1000.0
                    self.send_response(resp.status)
                    for k, v in resp.getheaders():
                        if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                            self.send_header(k, v)
                    self.send_header("Content-Length", str(len(raw_resp)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw_resp)

                    comp_text = ""
                    finish_reason = "stop"
                    p_toks = 0
                    c_toks = 0
                    resp_model = req_model
                    if resp.status == 200:
                        try:
                            rj = json.loads(raw_resp.decode("utf-8"))
                            resp_model = str(rj.get("model") or req_model)
                            choices = rj.get("choices") or []
                            if choices and isinstance(choices[0], dict):
                                ch0 = choices[0]
                                finish_reason = str(ch0.get("finish_reason") or "stop")
                                if "message" in ch0 and isinstance(ch0["message"], dict):
                                    comp_text = str(ch0["message"].get("content") or "")
                                else:
                                    comp_text = str(ch0.get("text") or "")
                            usage = rj.get("usage") or {}
                            p_toks = int(usage.get("prompt_tokens") or 0)
                            c_toks = int(usage.get("completion_tokens") or 0)
                        except Exception:
                            pass

                    if c_toks <= 0 and comp_text:
                        c_toks = _approx_token_count(comp_text)
                    tpot_ms = (total_ms / max(c_toks, 1)) if c_toks > 0 else None
                    final_msgs = redact_messages(messages) if state.redact else messages
                    final_comp = redact_text(comp_text) if state.redact else comp_text
                    state.record(
                        TrafficRecord(
                            request_id=req_id,
                            ts_utc=utc_now_iso(),
                            endpoint=path,
                            model=resp_model,
                            messages=final_msgs,
                            completion_text=final_comp,
                            finish_reason=finish_reason,
                            prompt_tokens=p_toks,
                            completion_tokens=c_toks,
                            ttft_ms=None,
                            tpot_ms=round(tpot_ms, 3) if tpot_ms is not None else None,
                            total_ms=round(total_ms, 3),
                            stream=False,
                            status_code=resp.status,
                            system_hash=sys_hash,
                            prefix_hash=prefix_hash,
                            group_key=group_key,
                            redacted=state.redact,
                            temperature=req_json.get("temperature"),
                            max_tokens=req_json.get("max_tokens"),
                        )
                    )
                    return

                # Streaming SSE path: forward line-by-line immediately while capturing exact TTFT & TPOT
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                        self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()

                ttft_ms: float | None = None
                chunks: list[str] = []
                finish_reason = "stop"
                p_toks = 0
                c_toks = 0
                resp_model = req_model
                token_events = 0

                while True:
                    line = resp.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
                    decoded = line.decode("utf-8", errors="replace").strip()
                    if not decoded.startswith("data:"):
                        continue
                    data_str = decoded[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        evt = json.loads(data_str)
                    except Exception:
                        continue
                    if evt.get("model"):
                        resp_model = str(evt["model"])
                    usage = evt.get("usage")
                    if isinstance(usage, dict):
                        p_toks = int(usage.get("prompt_tokens") or p_toks)
                        c_toks = int(usage.get("completion_tokens") or c_toks)
                    choices = evt.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        ch0 = choices[0]
                        if ch0.get("finish_reason"):
                            finish_reason = str(ch0["finish_reason"])
                        delta = ch0.get("delta") or {}
                        piece = ""
                        if isinstance(delta, dict) and delta.get("content"):
                            piece = str(delta["content"])
                        elif ch0.get("text"):
                            piece = str(ch0["text"])
                        if piece:
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                            chunks.append(piece)
                            token_events += 1

                total_ms = (time.perf_counter() - t0) * 1000.0
                comp_text = "".join(chunks)
                if c_toks <= 0:
                    c_toks = max(token_events, _approx_token_count(comp_text))
                decode_ms = max(0.1, total_ms - (ttft_ms or 0.0))
                tpot_ms = (decode_ms / max(c_toks - 1, 1)) if c_toks > 1 else (total_ms if c_toks == 1 else None)

                final_msgs = redact_messages(messages) if state.redact else messages
                final_comp = redact_text(comp_text) if state.redact else comp_text
                state.record(
                    TrafficRecord(
                        request_id=req_id,
                        ts_utc=utc_now_iso(),
                        endpoint=path,
                        model=resp_model,
                        messages=final_msgs,
                        completion_text=final_comp,
                        finish_reason=finish_reason,
                        prompt_tokens=p_toks,
                        completion_tokens=c_toks,
                        ttft_ms=round(ttft_ms, 3) if ttft_ms is not None else None,
                        tpot_ms=round(tpot_ms, 3) if tpot_ms is not None else None,
                        total_ms=round(total_ms, 3),
                        stream=True,
                        status_code=resp.status,
                        system_hash=sys_hash,
                        prefix_hash=prefix_hash,
                        group_key=group_key,
                        redacted=state.redact,
                        temperature=req_json.get("temperature"),
                        max_tokens=req_json.get("max_tokens"),
                    )
                )
            except Exception as exc:
                try:
                    self._send_json(502, {"error": f"upstream_error: {exc}"})
                except Exception:
                    pass
            finally:
                conn.close()

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server, state
