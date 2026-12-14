"""gpudyno LLM JIT Compiler package (Apache-2.0).

Traffic-Compiled Inference:
  - `proxy`:   Drop-in OpenAI-compatible reverse proxy capturing live vLLM/SGLang traffic & TTFT/TPOT.
  - `analyze`: Computes traffic predictability, HBM decode regime, VRAM fit, and modeled speedup.
  - `compile`: Builds leak-proof 80/20 splits, nested scaling-law slices, and SpecForge/Speculators EAGLE-3 pipelines.
  - `verify`:  Anti-cheat interleaved paired dyno verifier proving lossless parity + hardware-normalized speedup.
  - `signing`: Canonical SHA-256 + Ed25519 detached signatures for tamper-evident receipts.
"""

from .compiler import (
    GENERIC_EAGLE3_BASELINES,
    CompileBuildResult,
    compile_traffic_draft,
    generate_synthetic_domain_trace,
    split_traffic_leak_proof,
)
from .proxy import (
    JITProxyState,
    analyze_traffic_jsonl,
    analyze_traffic_records,
    create_jit_proxy_server,
    redact_messages,
    redact_text,
)
from .schema import (
    ArmMetrics,
    LosslessParityReport,
    SplitManifest,
    TrafficAnalysis,
    TrafficRecord,
    load_traffic_jsonl,
    write_traffic_jsonl,
)
from .signing import (
    attach_integrity,
    compute_canonical_sha256,
    generate_ed25519_keypair,
    verify_receipt_integrity,
)
from .verifier import (
    bootstrap_paired_speedup_ci,
    evaluate_lossless_parity,
    extract_spec_metrics_delta,
    render_dyno_markdown,
    verify_jit_endpoints,
)

__all__ = [
    "ArmMetrics",
    "CompileBuildResult",
    "GENERIC_EAGLE3_BASELINES",
    "JITProxyState",
    "LosslessParityReport",
    "SplitManifest",
    "TrafficAnalysis",
    "TrafficRecord",
    "analyze_traffic_jsonl",
    "analyze_traffic_records",
    "attach_integrity",
    "bootstrap_paired_speedup_ci",
    "compile_traffic_draft",
    "compute_canonical_sha256",
    "create_jit_proxy_server",
    "evaluate_lossless_parity",
    "extract_spec_metrics_delta",
    "generate_ed25519_keypair",
    "generate_synthetic_domain_trace",
    "load_traffic_jsonl",
    "redact_messages",
    "redact_text",
    "render_dyno_markdown",
    "split_traffic_leak_proof",
    "verify_jit_endpoints",
    "verify_receipt_integrity",
    "write_traffic_jsonl",
]
