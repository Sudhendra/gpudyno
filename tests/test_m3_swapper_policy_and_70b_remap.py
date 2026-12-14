"""CPU unit tests for Milestone 3 building blocks:
1. Cross-dimensional JIT Draft-Vocab Remapping (Llama-3.3-70B `target_hidden=8192 -> draft_hidden=6144`)
   with Ridge linear projection + draft-owned `embed_tokens`.
2. Zero-downtime Blue/Green SSE upstream hot-swap (`POST /_gpudyno/swap`) with active
   in-flight SSE stream draining and 0 dropped requests.
3. Empirical Concurrency Crossover summarizer (`policy.py`).
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from gpudyno.jit import (
    CheckpointKeyLayout,
    ConcurrencyPoint,
    Eagle3DraftConfig,
    Eagle3DraftModel,
    OnlineAdaptConfig,
    OnlineEAGLE3Adapter,
    PreparedSample,
    create_jit_proxy_server,
    remap_eagle3_draft_vocab,
    summarize_concurrency_crossover,
    trigger_proxy_swap,
)


def _start_mock_sse_backend(label: str, chunk_delay_s: float) -> tuple[ThreadingHTTPServer, str, list[str]]:
    seen_ids: list[str] = []
    lock = threading.Lock()

    class MockBackend(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(n) if n > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
            tag = str(req.get("messages", [{}])[-1].get("content", ""))
            with lock:
                seen_ids.append(tag)

            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for idx, tok in enumerate((f"{label}:", "chunk1 ", "chunk2 ", "end")):
                    if chunk_delay_s > 0:
                        time.sleep(chunk_delay_s)
                    evt = {
                        "id": f"cmpl-{label}-{idx}",
                        "model": f"model-{label}",
                        "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                done_evt = {
                    "id": f"cmpl-{label}-done",
                    "model": f"model-{label}",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 4},
                }
                self.wfile.write(f"data: {json.dumps(done_evt)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                payload = json.dumps(
                    {
                        "id": f"cmpl-{label}",
                        "model": f"model-{label}",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": f"{label}:ok"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 2},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockBackend)
    srv.daemon_threads = True
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}", seen_ids


def _stream_sse_request(proxy_url: str, prompt: str) -> tuple[int, str, bool]:
    body = json.dumps(
        {
            "model": "test-model",
            "stream": True,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{proxy_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks: list[str] = []
    saw_done = False
    with urllib.request.urlopen(req, timeout=15) as resp:
        status = resp.status
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            evt = json.loads(data_str)
            delta = (evt.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content"):
                chunks.append(str(delta["content"]))
    return status, "".join(chunks), saw_done


def test_cross_dim_vocab_remap_and_embed_tokens_70b_layout(tmp_path: Path) -> None:
    """Verify Llama-3.3-70B style asymmetric draft (`hidden=48`, `target_hidden=64`, own `embed_tokens`)."""
    torch.manual_seed(7)
    v_target = 512
    v_draft = 256
    h_draft = 48
    h_target = 64

    cfg = Eagle3DraftConfig(
        hidden_size=h_draft,
        target_hidden_size=h_target,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=v_target,
        draft_vocab_size=v_draft,
        torch_dtype="float32",
    )
    draft = Eagle3DraftModel(cfg, include_embed_tokens=True)

    # Initial hot tokens: [0..255]; OOV hot domain tokens: [400, 401, 402, 403]
    init_hot = torch.arange(v_draft, dtype=torch.long)
    draft.d2t.copy_(torch.zeros(v_draft, dtype=torch.long))
    draft.t2d.zero_()
    draft.t2d[init_hot] = True

    # True linear map W_true: R^{64} -> R^{48} so Ridge projection should recover it accurately!
    w_true = torch.randn(h_target, h_draft) * 0.25
    target_lm_head = torch.randn(v_target, h_target)
    with torch.no_grad():
        draft.lm_head.weight.copy_(target_lm_head[init_hot] @ w_true)

    train_seqs = [
        (torch.tensor([10, 400, 401, 402, 403, 400, 401, 400], dtype=torch.long), torch.ones(8, dtype=torch.bool))
        for _ in range(4)
    ]
    replay_seqs = [
        (torch.tensor([250, 251, 252, 253, 254, 255], dtype=torch.long), torch.ones(6, dtype=torch.bool))
    ]

    rep = remap_eagle3_draft_vocab(
        draft_model=draft,
        target_lm_head_weight=target_lm_head,
        train_token_seqs=train_seqs,
        replay_token_seqs=replay_seqs,
        max_remap_tokens=16,
        min_oov_freq=2,
        protect_low_id_below=64,
        norm_match_lm_head=False,
    )
    assert rep.applied is True
    assert rep.tokens_remapped == 4
    assert rep.monotonic_d2t_verified is True
    assert rep.t2d_bijection_verified is True
    assert rep.train_oov_rate_after == 0.0

    # Protected replay tokens (250..255) must NEVER be evicted
    new_hot = set(draft.hot_token_ids.tolist())
    for tid in range(250, 256):
        assert tid in new_hot
    for tid in (400, 401, 402, 403):
        assert tid in new_hot

    # Check Ridge-projected lm_head row cosine similarity against ground-truth linear map
    hot_list = draft.hot_token_ids.tolist()
    for tid in (400, 401, 402, 403):
        slot = hot_list.index(tid)
        got = draft.lm_head.weight[slot]
        expected = target_lm_head[tid] @ w_true
        cos = float(nn.functional.cosine_similarity(got.unsqueeze(0), expected.unsqueeze(0)).item())
        assert cos > 0.99, f"Expected Ridge projection cosine > 0.99, got {cos}"

    # Verify OnlineEAGLE3Adapter trains cleanly using draft.embed_tokens ([512, 48]) with aux [S, 3*64]
    assert draft.embed_tokens is not None
    t2d_idx = draft.build_target_to_draft_index()
    samples = []
    for _ in range(4):
        ids = torch.tensor([10, 400, 401, 402, 403, 12, 13, 14, 15, 16], dtype=torch.long)
        mask = torch.tensor([False, True, True, True, True, True, True, True, True, False], dtype=torch.bool)
        aux = torch.randn(10, 3 * h_target)
        # Put ground-truth next token in top-k slot 0
        nxt = torch.cat([ids[1:], ids[-1:]])
        topk_ids = torch.stack([t2d_idx[nxt], torch.zeros_like(nxt)], dim=-1)
        topk_probs = torch.tensor([[0.9, 0.1]] * 10, dtype=torch.float32)
        samples.append(
            PreparedSample(
                input_ids=ids,
                aux_hidden_states=aux,
                loss_mask=mask,
                target_draft_topk_ids=topk_ids,
                target_draft_topk_probs=topk_probs,
            )
        )

    adapter = OnlineEAGLE3Adapter(
        draft_model=draft,
        layout=CheckpointKeyLayout(has_embed_tokens=True),
        embed_tokens=draft.embed_tokens,
        config=OnlineAdaptConfig(adapt_mode="full_draft", epochs=2, batch_size=2, grad_accum_steps=1, ttt_steps=3),
        device="cpu",
    )
    out_dir = tmp_path / "exported_70b_mini"
    run_rep = adapter.fit_prepared(samples, out_dir=out_dir)
    assert run_rep.status == "ADAPTED_OK"
    assert (out_dir / "model.safetensors").exists()


def test_zero_downtime_blue_green_sse_swap(tmp_path: Path) -> None:
    """Prove 0 dropped SSE requests when hot-swapping Blue -> Green mid-stream."""
    blue_srv, blue_url, blue_seen = _start_mock_sse_backend("BLUE", chunk_delay_s=0.06)
    green_srv, green_url, green_seen = _start_mock_sse_backend("GREEN", chunk_delay_s=0.01)
    proxy_srv, proxy_state = create_jit_proxy_server(
        upstream_url=blue_url,
        output_jsonl=tmp_path / "live_swap_trace.jsonl",
        host="127.0.0.1",
        port=0,
    )
    proxy_port = proxy_srv.server_address[1]
    proxy_url = f"http://127.0.0.1:{proxy_port}"
    proxy_thread = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    proxy_thread.start()

    try:
        # 1. Start 4 concurrent streaming SSE requests against BLUE
        pre_results: list[tuple[int, str, bool]] = []
        pre_lock = threading.Lock()

        def _worker(tag: str, bucket: list[tuple[int, str, bool]]) -> None:
            res = _stream_sse_request(proxy_url, tag)
            with pre_lock:
                bucket.append(res)

        pre_threads = [threading.Thread(target=_worker, args=(f"pre-{i}", pre_results)) for i in range(4)]
        for t in pre_threads:
            t.start()

        # Wait briefly so all 4 SSE streams are actively in-flight on BLUE
        time.sleep(0.05)

        # 2. Trigger atomic zero-downtime swap Blue -> Green MID-STREAM!
        swap_rcpt = trigger_proxy_swap(proxy_url, green_url, label="jit_compiled", health_check=True, drain_timeout_s=10.0)
        assert swap_rcpt.status == "swapped"
        assert swap_rcpt.from_url == blue_url
        assert swap_rcpt.to_url == green_url
        assert swap_rcpt.generation == 1
        assert swap_rcpt.inflight_on_old_at_swap >= 1
        assert swap_rcpt.drained_cleanly is True
        assert swap_rcpt.remaining_inflight_after_drain == 0

        for t in pre_threads:
            t.join(timeout=10.0)

        # Every pre-swap stream completed cleanly with ZERO drops!
        assert len(pre_results) == 4
        for status, text, saw_done in pre_results:
            assert status == 200
            assert saw_done is True
            assert text == "BLUE:chunk1 chunk2 end"

        # 3. Post-swap SSE requests all route to GREEN
        post_results = [_stream_sse_request(proxy_url, f"post-{i}") for i in range(4)]
        for status, text, saw_done in post_results:
            assert status == 200
            assert saw_done is True
            assert text == "GREEN:chunk1 chunk2 end"

        assert len(blue_seen) == 4
        assert len(green_seen) == 4

        # 4. Unhealthy swap target is safely rejected without breaking GREEN
        with pytest.raises(Exception):
            trigger_proxy_swap(proxy_url, "http://127.0.0.1:1", label="bad", health_check=True, health_timeout_s=0.5)
        assert proxy_state.upstream_url == green_url
        st, txt, done = _stream_sse_request(proxy_url, "after-failed-swap")
        assert st == 200 and done and txt.startswith("GREEN:")
    finally:
        proxy_srv.shutdown()
        blue_srv.shutdown()
        green_srv.shutdown()


def test_concurrency_crossover_summary() -> None:
    """Verify honest crossover detection across concurrency sweep points."""
    stock = [
        ConcurrencyPoint("stock", 1, 10, 10, 10.0, 400, 40.0, 40.0, 25.0, 28.0, 40.0, 34.65),
        ConcurrencyPoint("stock", 8, 16, 16, 6.0, 1600, 266.7, 33.3, 30.0, 35.0, 50.0, 5.20),
        ConcurrencyPoint("stock", 32, 32, 32, 5.0, 3200, 640.0, 20.0, 50.0, 60.0, 90.0, 2.16),
    ]
    generic = [
        ConcurrencyPoint("generic", 1, 10, 10, 5.0, 400, 80.0, 80.0, 12.5, 14.0, 40.0, 17.32, 2.5, 0.30),
        ConcurrencyPoint("generic", 8, 16, 16, 4.0, 1600, 400.0, 50.0, 20.0, 24.0, 52.0, 3.46, 2.4, 0.28),
        ConcurrencyPoint("generic", 32, 32, 32, 5.5, 3200, 581.8, 18.2, 55.0, 65.0, 95.0, 2.38, 2.2, 0.24),
    ]
    jit = [
        ConcurrencyPoint("jit", 1, 10, 10, 3.33, 400, 120.0, 120.0, 8.3, 9.5, 40.0, 11.55, 3.9, 0.58),
        ConcurrencyPoint("jit", 8, 16, 16, 2.8, 1600, 571.4, 71.4, 14.0, 17.0, 51.0, 2.42, 3.7, 0.54),
        ConcurrencyPoint("jit", 32, 32, 32, 5.1, 3200, 627.5, 19.6, 51.0, 61.0, 92.0, 2.21, 3.4, 0.48),
    ]
    out = summarize_concurrency_crossover(stock, generic, jit)
    assert out["highest_concurrency_jit_beats_stock"] == 8
    assert out["first_concurrency_stock_catches_jit"] == 32
    assert out["rows"][0]["jit_vs_stock_agg_x"] == 3.0
    assert out["rows"][0]["jit_vs_generic_gain_pct"] == 50.0


def test_periodic_spec_accept_length_fixes_last_window_gauge_bias() -> None:
    """Verify periodic `/metrics` gauge averaging overrides noisy last-batch-window gauge while preferring cumulative counters."""
    from gpudyno.jit import extract_spec_metrics_delta

    # Case 1: SGLang gauge-only server where final prompt dropped to 2.0, while true run-wide samples averaged 4.5
    snaps = [
        {"sglang:spec_accept_length": 5.0, "sglang:spec_accept_rate": 0.65},
        {"sglang:spec_accept_length": 4.8, "sglang:spec_accept_rate": 0.62},
        {"sglang:spec_accept_length": 5.2, "sglang:spec_accept_rate": 0.68},
        {"sglang:spec_accept_length": 3.0, "sglang:spec_accept_rate": 0.35},
    ]
    d_periodic = extract_spec_metrics_delta(
        before={"sglang:spec_accept_length": 0.0},
        after={"sglang:spec_accept_length": 2.0, "sglang:spec_accept_rate": 0.14},
        periodic_samples=snaps,
    )
    assert d_periodic["mean_accept_length"] == 4.5
    assert d_periodic["spec_metrics_source"] == "periodic_gauge_mean(n=4)"

    # Case 2: Cumulative counters take priority over periodic gauges when available
    d_cum = extract_spec_metrics_delta(
        before={"vllm:spec_decode_num_accepted_tokens_total": 100.0, "vllm:spec_decode_num_drafts_total": 50.0},
        after={"vllm:spec_decode_num_accepted_tokens_total": 400.0, "vllm:spec_decode_num_drafts_total": 150.0},
        periodic_samples=snaps,
    )
    assert d_cum["mean_accept_length"] == 4.0
    assert d_cum["spec_metrics_source"] == "cumulative_counters"

