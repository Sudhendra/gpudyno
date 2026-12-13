"""Live HuggingFace `config.json` architecture resolver for gpudyno.

Fetches ONLY the ~2-8 KB `config.json` metadata file from HuggingFace Hub (or a
local `config.json` path) with zero weight downloads, parses dense/GQA/MoE/MLA
architectures, and computes exact total and active parameter counts.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .advisor import ModelSpec

_HF_CACHE: dict[str, "ModelSpec"] = {}


def parse_hf_config(cfg: dict[str, Any], repo_id: str) -> "ModelSpec":
    """Convert a HuggingFace `config.json` dictionary into a gpudyno `ModelSpec`."""
    from .advisor import ModelSpec

    # Multimodal models (Llama-4, Qwen-VL, Gemma-3, Pixtral) nest LLM dims under `text_config`
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg

    n_layers = int(text_cfg.get("num_hidden_layers") or text_cfg.get("n_layer") or text_cfg.get("num_layers") or 32)
    hidden = int(text_cfg.get("hidden_size") or text_cfg.get("n_embd") or text_cfg.get("d_model") or 4096)
    n_q_heads = int(text_cfg.get("num_attention_heads") or text_cfg.get("n_head") or max(1, hidden // 128))
    n_kv_heads = int(text_cfg.get("num_key_value_heads") or text_cfg.get("num_kv_heads") or n_q_heads)
    head_dim = int(text_cfg.get("head_dim") or max(64, hidden // max(n_q_heads, 1)))
    inter = int(text_cfg.get("intermediate_size") or text_cfg.get("n_inner") or int(hidden * 3.5))
    vocab = int(text_cfg.get("vocab_size") or cfg.get("vocab_size") or 32000)
    tie_emb = bool(text_cfg.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False)))

    # Detect Mixture-of-Experts (Mixtral, Qwen3-MoE, DeepSeek-V3/R1, Llama-4)
    n_routed = int(
        text_cfg.get("n_routed_experts")
        or text_cfg.get("num_local_experts")
        or text_cfg.get("num_experts")
        or 0
    )
    is_moe = n_routed > 1
    top_k = int(text_cfg.get("num_experts_per_tok") or text_cfg.get("top_k") or (2 if is_moe else 1))
    n_shared = int(text_cfg.get("n_shared_experts") or 0)
    moe_inter = int(text_cfg.get("moe_intermediate_size") or inter)
    first_dense = int(text_cfg.get("first_k_dense_replace") or 0)

    # Attention parameter count per layer (handle DeepSeek MLA vs standard GQA)
    kv_lora_rank = int(text_cfg.get("kv_lora_rank") or 0)
    q_lora_rank = int(text_cfg.get("q_lora_rank") or 0)
    qk_nope = int(text_cfg.get("qk_nope_head_dim") or 0)
    qk_rope = int(text_cfg.get("qk_rope_head_dim") or 0)
    v_head_dim = int(text_cfg.get("v_head_dim") or head_dim)

    if kv_lora_rank > 0:
        # Multi-Head Latent Attention (DeepSeek-V2 / V3 / R1)
        q_params = (
            hidden * q_lora_rank + q_lora_rank * n_q_heads * (qk_nope + qk_rope)
            if q_lora_rank > 0
            else hidden * n_q_heads * (qk_nope + qk_rope)
        )
        kv_params = hidden * (kv_lora_rank + qk_rope) + kv_lora_rank * n_q_heads * (qk_nope + v_head_dim)
        o_params = (n_q_heads * v_head_dim) * hidden
        attn_per_layer = q_params + kv_params + o_params
        # Compress effective KV heads so standard 2 * n_kv_heads * head_dim approximates MLA latent cache
        eff_kv_total = kv_lora_rank + qk_rope
        n_kv_heads = max(1, round(eff_kv_total / max(head_dim * 2, 1)))
    else:
        q_dim = n_q_heads * head_dim
        kv_dim = n_kv_heads * head_dim
        attn_per_layer = hidden * (q_dim + 2 * kv_dim) + q_dim * hidden

    # MLP parameter count per layer (SwiGLU / gated MLP uses 3 matrices; non-gated uses 2)
    act = str(text_cfg.get("hidden_act") or text_cfg.get("activation_function") or "silu").lower()
    mlp_mats = 3 if any(k in act for k in ("silu", "swiglu", "geglu", "gelu_pytorch_tanh")) or is_moe else 2
    dense_mlp = mlp_mats * hidden * inter

    if is_moe:
        n_moe_layers = max(1, n_layers - first_dense)
        n_dense_layers = max(0, n_layers - n_moe_layers)
        routed_all = n_routed * mlp_mats * hidden * moe_inter
        routed_active = min(top_k, n_routed) * mlp_mats * hidden * moe_inter
        shared_mlp = n_shared * mlp_mats * hidden * moe_inter
        router_params = hidden * n_routed
        total_mlp = n_dense_layers * dense_mlp + n_moe_layers * (routed_all + shared_mlp + router_params)
        active_mlp = n_dense_layers * dense_mlp + n_moe_layers * (routed_active + shared_mlp + router_params)
    else:
        total_mlp = n_layers * dense_mlp
        active_mlp = total_mlp

    emb_params = vocab * hidden * (1 if tie_emb else 2)
    norms_params = n_layers * 2 * hidden + hidden

    total_params = emb_params + n_layers * attn_per_layer + total_mlp + norms_params
    active_params = emb_params + n_layers * attn_per_layer + active_mlp + norms_params

    # Infer default dtype from quantization_config / torch_dtype
    qcfg = cfg.get("quantization_config") or text_cfg.get("quantization_config") or {}
    qmethod = str(qcfg.get("quant_method") or "").lower()
    if "fp8" in qmethod or "fbgemm_fp8" in qmethod:
        default_dtype = "fp8"
    elif any(k in qmethod for k in ("awq", "gptq", "fp4", "mxfp4", "nvfp4", "bitsandbytes")):
        default_dtype = "nvfp4"
    else:
        default_dtype = "bf16"

    display = repo_id.split("/")[-1] if "/" in repo_id else Path(repo_id).stem
    return ModelSpec(
        name=f"{display} (HF)",
        params_b=round(total_params / 1e9, 2),
        active_params_b=round(active_params / 1e9, 2),
        n_layers=n_layers,
        hidden_dim=hidden,
        inter_dim=moe_inter if is_moe else inter,
        n_q_heads=n_q_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        default_dtype=default_dtype,
        is_moe=is_moe,
    )


def fetch_hf_model_spec(model_id: str, timeout_s: float = 6.0) -> "ModelSpec":
    """Resolve a HuggingFace repo ID (`org/model`) or local `config.json` path into a `ModelSpec`."""
    raw_id = model_id.strip()
    if raw_id.startswith("hf://"):
        raw_id = raw_id[len("hf://"):]

    if raw_id in _HF_CACHE:
        return _HF_CACHE[raw_id]

    local_p = Path(raw_id)
    if raw_id.endswith(".json") and local_p.is_file():
        cfg = json.loads(local_p.read_text(encoding="utf-8"))
        spec = parse_hf_config(cfg, raw_id)
        _HF_CACHE[raw_id] = spec
        return spec

    import re

    if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", raw_id):
        raise ValueError(f"Expected HuggingFace repo ID 'org/model' (e.g. Qwen/Qwen2.5-72B-Instruct) or local config.json path, got '{model_id}'.")

    url = f"https://huggingface.co/{raw_id}/raw/main/config.json"
    headers = {"User-Agent": "gpudyno/0.4.0", "Accept": "application/json"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            cfg = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            # HuggingFace returns HTTP 401 for BOTH gated repos AND nonexistent/partial repo IDs.
            # Probe the lightweight public model info/search API to give an accurate, helpful error.
            is_gated = False
            try:
                info_req = urllib.request.Request(
                    f"https://huggingface.co/api/models/{raw_id}",
                    headers={"User-Agent": "gpudyno/0.4.0", "Accept": "application/json"},
                )
                with urllib.request.urlopen(info_req, timeout=3.0) as ir:
                    info = json.loads(ir.read().decode("utf-8"))
                    is_gated = bool(info.get("gated"))
            except Exception:
                pass

            if is_gated:
                raise ValueError(
                    f"HuggingFace repo '{raw_id}' is gated (requires HF_TOKEN). "
                    "Set HF_TOKEN in your environment or use a non-gated mirror or built-in alias (e.g. llama-3.3-70b)."
                ) from exc

            suggestions: list[str] = []
            try:
                import urllib.parse

                sq = urllib.parse.urlencode({"search": raw_id, "sort": "downloads", "direction": "-1", "limit": 3})
                sreq = urllib.request.Request(
                    f"https://huggingface.co/api/models?{sq}",
                    headers={"User-Agent": "gpudyno/0.4.0", "Accept": "application/json"},
                )
                with urllib.request.urlopen(sreq, timeout=3.0) as sr:
                    items = json.loads(sr.read().decode("utf-8"))
                    suggestions = [str(it["id"]) for it in items if isinstance(it, dict) and it.get("id")]
            except Exception:
                pass

            hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else " Check the full org/model spelling."
            raise ValueError(
                f"HuggingFace repo '{raw_id}' not found (or private/missing config.json).{hint}"
            ) from exc
        raise ValueError(f"HuggingFace Hub returned HTTP {exc.code} for '{raw_id}'.") from exc
    except Exception as exc:
        raise ValueError(f"Failed to fetch HuggingFace config.json for '{raw_id}': {exc}") from exc

    spec = parse_hf_config(cfg, raw_id)
    _HF_CACHE[raw_id] = spec
    return spec
