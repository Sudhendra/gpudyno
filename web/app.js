"use strict";

const PRESETS = {
  llama_fused: {
    filename: "llama_block_fused.py",
    code: `import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, hidden=4096, inter=14336, n_q=32, n_kv=8, head_dim=128):
        super().__init__()
        self.n_q, self.n_kv, self.head_dim = n_q, n_kv, head_dim
        self.norm1_w = nn.Parameter(torch.ones(hidden))
        self.norm2_w = nn.Parameter(torch.ones(hidden))
        self.qkv = nn.Linear(hidden, (n_q + 2 * n_kv) * head_dim, bias=False)
        self.o_proj = nn.Linear(n_q * head_dim, hidden, bias=False)
        self.gate_up = nn.Linear(hidden, 2 * inter, bias=False)
        self.down = nn.Linear(inter, hidden, bias=False)

    def forward(self, x):
        b, s, _ = x.shape
        h = F.rms_norm(x, (x.shape[-1],), self.norm1_w, 1e-6)
        qkv = self.qkv(h)
        qd, kvd = self.n_q * self.head_dim, self.n_kv * self.head_dim
        q, k, v = torch.split(qkv, [qd, kvd, kvd], dim=-1)
        q = q.view(b, s, self.n_q, self.head_dim).transpose(1, 2)
        k = k.view(b, s, self.n_kv, self.head_dim).transpose(1, 2)
        v = v.view(b, s, self.n_kv, self.head_dim).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        x = x + self.o_proj(a.transpose(1, 2).contiguous().view(b, s, qd))
        h2 = F.rms_norm(x, (x.shape[-1],), self.norm2_w, 1e-6)
        g, u = self.gate_up(h2).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)

def get_inputs():
    return [torch.randn(4, 512, 4096, dtype=torch.bfloat16)]
`,
  },
  llama_unfused: {
    filename: "llama_block_unfused.py",
    code: `import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, hidden=4096, inter=14336, n_q=32, n_kv=8, head_dim=128):
        super().__init__()
        self.n_q, self.n_kv, self.head_dim = n_q, n_kv, head_dim
        self.norm1_w = nn.Parameter(torch.ones(hidden))
        self.norm2_w = nn.Parameter(torch.ones(hidden))
        self.qkv = nn.Linear(hidden, (n_q + 2 * n_kv) * head_dim, bias=False)
        self.o_proj = nn.Linear(n_q * head_dim, hidden, bias=False)
        self.gate_up = nn.Linear(hidden, 2 * inter, bias=False)
        self.down = nn.Linear(inter, hidden, bias=False)

    def _unfused_rms(self, x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * w

    def forward(self, x):
        b, s, _ = x.shape
        h = self._unfused_rms(x, self.norm1_w)
        qkv = self.qkv(h)
        qd, kvd = self.n_q * self.head_dim, self.n_kv * self.head_dim
        q, k, v = torch.split(qkv, [qd, kvd, kvd], dim=-1)
        q = q.view(b, s, self.n_q, self.head_dim).transpose(1, 2)
        k = k.view(b, s, self.n_kv, self.head_dim).transpose(1, 2)
        v = v.view(b, s, self.n_kv, self.head_dim).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        x = x + self.o_proj(a.transpose(1, 2).contiguous().view(b, s, qd))
        h2 = self._unfused_rms(x, self.norm2_w)
        g, u = self.gate_up(h2).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)

def get_inputs():
    return [torch.randn(4, 512, 4096, dtype=torch.bfloat16)]
`,
  },
  buggy_shape: {
    filename: "buggy_model.py",
    code: `import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4096, 8192, bias=False)
        self.out = nn.Linear(4096, 4096, bias=False)  # Bug: expects 8192, not 4096!

    def forward(self, x):
        return self.out(self.proj(x))

def get_inputs():
    return [torch.randn(4, 512, 4096, dtype=torch.bfloat16)]
`,
  },
  triton_gemm: {
    filename: "hopper_gemm.py",
    code: `import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}, num_stages=3, num_warps=4),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def gemm_kernel(a_ptr, b_ptr, c_ptr, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        acc += tl.dot(tl.load(a_ptr), tl.load(b_ptr))
    tl.store(c_ptr, acc)
`,
  },
};

let activePresetKey = "llama_fused";

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function makeMetricCard(label, value, sub, statusClass) {
  const card = el("div", "metric-card");
  card.appendChild(el("div", "metric-label", label));
  card.appendChild(el("div", "metric-val" + (statusClass ? " " + statusClass : ""), value));
  if (sub) card.appendChild(el("div", "metric-sub", sub));
  return card;
}

function makeTable(captionText, headers, rows, numericCols) {
  const wrap = el("div", "table-wrapper");
  wrap.tabIndex = 0;
  wrap.setAttribute("role", "region");
  wrap.setAttribute("aria-label", captionText);

  const tbl = el("table");
  const thead = el("thead");
  const htr = el("tr");
  headers.forEach((h, i) => {
    const th = el("th", numericCols.has(i) ? "num" : "", h);
    htr.appendChild(th);
  });
  thead.appendChild(htr);
  tbl.appendChild(thead);

  const tbody = el("tbody");
  rows.forEach((r) => {
    const tr = el("tr", r.highlight ? "highlight" : "");
    r.cells.forEach((c, i) => {
      const td = el("td", numericCols.has(i) ? "num" : "", c);
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  tbl.appendChild(tbody);
  wrap.appendChild(tbl);
  return wrap;
}

async function postJson(endpoint, payload) {
  const res = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.message || data.error || `HTTP ${res.status}`);
  }
  return data;
}

async function runDryRun() {
  const btn = document.getElementById("btn-run-dryrun");
  const timing = document.getElementById("dryrun-timing");
  const out = document.getElementById("dryrun-results");
  const code = document.getElementById("dryrun-code").value;
  const gpu = document.getElementById("dryrun-gpu").value;
  const dtype = document.getElementById("dryrun-dtype").value;
  const backward = document.getElementById("dryrun-backward").checked;
  const filename = (PRESETS[activePresetKey] && PRESETS[activePresetKey].filename) || "model.py";

  btn.disabled = true;
  out.replaceChildren(el("p", "empty-state", "Tracing on CPU..."));
  const t0 = performance.now();

  try {
    if (code.includes("@triton.jit")) {
      const ir = await postJson("/v1/kernel/analyze", { code, filename, gpu, run_ptxas: false });
      const elapsed = Math.round(performance.now() - t0);
      timing.textContent = `Analyzed on CPU in ${elapsed} ms`;

      const frag = document.createDocumentFragment();
      const grid = el("div", "metrics-grid");
      grid.appendChild(makeMetricCard("IR Score", `${ir.ir_score} / 100`, ir.analysis_mode, ir.ir_score >= 70 ? "status-ok" : "status-warn"));
      grid.appendChild(makeMetricCard("SMEM Footprint", `${ir.resources.smem_kib} KiB`, `Limit: 228 KiB`));
      grid.appendChild(makeMetricCard("Occupancy", `${ir.resources.theoretical_occupancy_pct}%`, `${ir.resources.max_ctas_per_sm} CTA/SM`));
      grid.appendChild(makeMetricCard("WGMMA / TMA", `${ir.instructions.wgmma_ops} / ${ir.instructions.tma_ops}`, `Spills: ${ir.resources.spill_bytes} B`));
      frag.appendChild(grid);

      (ir.strengths || []).forEach((s) => frag.appendChild(el("div", "banner banner-ok", `Good: ${s}`)));
      (ir.hazards || []).forEach((h) => frag.appendChild(el("div", "banner banner-warn", `Trap: ${h}`)));
      out.replaceChildren(frag);
      return;
    }

    const [dr, sol] = await Promise.all([
      postJson("/v1/dryrun", { code, filename, gpu, dtype, backward }),
      postJson("/v1/sol", { code, filename, gpu, dtype, backward }),
    ]);
    const elapsed = Math.round(performance.now() - t0);
    timing.textContent = `Traced on CPU in ${elapsed} ms (${dr.trace_mode})`;

    const frag = document.createDocumentFragment();
    if (dr.status === "CRASH_DETECTED") {
      const b = el("div", "banner banner-err", `CRASH CAUGHT ON CPU (${dr.crash.type}): ${dr.crash.message}`);
      frag.appendChild(b);
      if (dr.crash.location) {
        frag.appendChild(el("p", "muted-meta", `Location: ${dr.crash.location}`));
      }
      out.replaceChildren(frag);
      return;
    }

    const grid = el("div", "metrics-grid");
    grid.appendChild(
      makeMetricCard(
        "Predicted Step",
        `${Number(dr.total_us).toLocaleString()} us`,
        `95% CI: ${dr.ci_95_us[0]} .. ${dr.ci_95_us[1]} us`
      )
    );
    grid.appendChild(
      makeMetricCard(
        "Peak VRAM",
        `${dr.vram_gb.toFixed(2)} GB`,
        dr.fits_h200_141gb ? "Fits H200 (141 GB)" : "OOM on H200!",
        dr.fits_h200_141gb ? "status-ok" : "status-err"
      )
    );
    grid.appendChild(
      makeMetricCard(
        "Speed-of-Light",
        `${sol.overall_sol_pct}%`,
        `Priority: ${sol.optimization_priority}`,
        sol.stop_optimizing ? "status-ok" : "status-warn"
      )
    );
    grid.appendChild(
      makeMetricCard(
        "Bottleneck",
        dr.primary_bottleneck,
        `1k steps: $${dr.est_cost_usd.toFixed(4)}`
      )
    );
    frag.appendChild(grid);

    const bClass = sol.stop_optimizing ? "banner banner-ok" : "banner banner-warn";
    frag.appendChild(el("div", bClass, `SOL Agent Guidance: ${sol.agent_guidance}`));

    if (dr.ops && dr.ops.length > 0) {
      const rows = dr.ops.slice(0, 12).map((o) => ({
        cells: [o.label, `${o.predicted_us.toFixed(1)} us`, `${o.sol_efficiency_pct}%`, o.bottleneck],
      }));
      frag.appendChild(makeTable("Traced Operators", ["Operator", "Pred", "SOL %", "Bottleneck"], rows, new Set([1, 2])));
    }
    out.replaceChildren(frag);
  } catch (err) {
    out.replaceChildren(el("div", "banner banner-err", `Error: ${err.message}`));
  } finally {
    btn.disabled = false;
  }
}

async function runSize(event) {
  if (event) event.preventDefault();
  const out = document.getElementById("size-results");
  out.replaceChildren(el("p", "empty-state", "Evaluating multi-GPU configurations..."));
  try {
    const rep = await postJson("/v1/size", {
      model: document.getElementById("size-model").value,
      dtype: document.getElementById("size-dtype").value,
      users: Number(document.getElementById("size-users").value),
      context_len: Number(document.getElementById("size-context").value),
      hours: Number(document.getElementById("size-hours").value),
    });
    const frag = document.createDocumentFragment();
    const mem = rep.memory_gb;
    frag.appendChild(
      el(
        "div",
        "banner banner-ok",
        `VRAM Required: ${mem.total_required.toFixed(1)} GB (weights ${mem.weights.toFixed(1)} GB, KV cache ${mem.kv_cache.toFixed(1)} GB) | Recommendation: ${rep.verdict}`
      )
    );

    const rows = rep.options.map((o) => ({
      highlight: o.gpu_key === rep.recommended,
      cells: [
        `${o.gpu_count}x ${o.gpu_key.toUpperCase()} (${o.total_vram_gb} GB)`,
        o.single_gpu_fits ? "FITS 1 GPU" : `OOM (need ${o.gpu_count}x)`,
        `${o.tok_s_per_user.toFixed(1)}`,
        `${Math.round(o.ttft_ms)} ms`,
        `$${o.cost_per_hr.toFixed(2)}`,
        `$${o.cost_per_1m_tokens.toFixed(3)}`,
      ],
    }));
    frag.appendChild(
      makeTable(
        "Multi-GPU LLM Sizing Comparison",
        ["Config", "1-GPU Fit", "Tok/s/User", "TTFT", "$/hr", "$/1M Tok"],
        rows,
        new Set([2, 3, 4, 5])
      )
    );
    out.replaceChildren(frag);
  } catch (err) {
    out.replaceChildren(el("div", "banner banner-err", `Error: ${err.message}`));
  }
}

async function runDiff() {
  const btn = document.getElementById("btn-run-diff");
  const out = document.getElementById("diff-results");
  btn.disabled = true;
  out.replaceChildren(el("p", "empty-state", "Running zero-GPU A/B diff & PR gate..."));
  try {
    const rep = await postJson("/v1/diff", {
      before_code: document.getElementById("diff-before").value,
      after_code: document.getElementById("diff-after").value,
      before_filename: "baseline.py",
      after_filename: "candidate.py",
      max_latency_regression_pct: Number(document.getElementById("diff-max-reg").value),
      fleet_gpus: Number(document.getElementById("diff-fleet").value),
      fail_on_oom: document.getElementById("diff-fail-oom").checked,
      include_markdown: true,
    });
    const frag = document.createDocumentFragment();
    const grid = el("div", "metrics-grid");
    grid.appendChild(
      makeMetricCard(
        "CI Gate",
        rep.gate.passed ? "PASS" : "BLOCKED",
        rep.verdict,
        rep.gate.passed ? "status-ok" : "status-err"
      )
    );
    grid.appendChild(
      makeMetricCard(
        "Latency Delta",
        `${rep.delta_pct >= 0 ? "+" : ""}${rep.delta_pct}%`,
        `${rep.before.us} us -> ${rep.after.us} us (${rep.speedup}x)`,
        rep.delta_pct > 6 ? "status-err" : rep.delta_pct < -6 ? "status-ok" : ""
      )
    );
    grid.appendChild(
      makeMetricCard(
        "VRAM Delta",
        `${rep.vram_delta_gb >= 0 ? "+" : ""}${rep.vram_delta_gb.toFixed(2)} GB`,
        `${rep.before.vram_gb.toFixed(2)} -> ${rep.after.vram_gb.toFixed(2)} GB`
      )
    );
    const mo = rep.economics.monthly_fleet_delta_usd;
    grid.appendChild(
      makeMetricCard(
        `${rep.economics.fleet_gpus}x H200 / mo`,
        `${mo >= 0 ? "+" : "-"}$${Math.abs(Math.round(mo)).toLocaleString()}`,
        `$${rep.economics.hourly_rate_usd}/hr @ 70% duty`,
        mo > 0 ? "status-err" : mo < 0 ? "status-ok" : ""
      )
    );
    frag.appendChild(grid);

    if (rep.markdown) {
      frag.appendChild(el("div", "field-label", "Generated Sticky GitHub PR Comment"));
      frag.appendChild(el("pre", "pr-preview", rep.markdown));
    }
    out.replaceChildren(frag);
  } catch (err) {
    out.replaceChildren(el("div", "banner banner-err", `Error: ${err.message}`));
  } finally {
    btn.disabled = false;
  }
}

function setupTabs() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  function activate(tab, moveFocus) {
    tabs.forEach((t) => {
      const selected = t === tab;
      t.setAttribute("aria-selected", String(selected));
      t.tabIndex = selected ? 0 : -1;
      const panel = document.getElementById(t.dataset.panel);
      if (panel) panel.hidden = !selected;
    });
    if (moveFocus) tab.focus();
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activate(tab, false));
    tab.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        e.preventDefault();
        activate(tabs[(idx + 1) % tabs.length], true);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        activate(tabs[(idx - 1 + tabs.length) % tabs.length], true);
      } else if (e.key === "Home") {
        e.preventDefault();
        activate(tabs[0], true);
      } else if (e.key === "End") {
        e.preventDefault();
        activate(tabs[tabs.length - 1], true);
      }
    });
  });
}

function setupCopyButtons() {
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copy);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.textContent);
        const orig = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = orig; }, 1400);
      } catch {
        btn.textContent = "Select & Copy";
      }
    });
  });
}

document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  setupCopyButtons();

  const codeEl = document.getElementById("dryrun-code");
  codeEl.value = PRESETS.llama_fused.code;
  document.getElementById("diff-before").value = PRESETS.llama_fused.code;
  document.getElementById("diff-after").value = PRESETS.llama_unfused.code;

  document.querySelectorAll(".chip[data-preset]").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll(".chip[data-preset]").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      activePresetKey = chip.dataset.preset;
      codeEl.value = PRESETS[activePresetKey].code;
      runDryRun();
    });
  });

  document.getElementById("btn-run-dryrun").addEventListener("click", runDryRun);
  document.getElementById("size-form").addEventListener("submit", runSize);
  document.getElementById("btn-run-diff").addEventListener("click", runDiff);

  // Auto-run initial dry-run & sizer so landing on the page shows live H200 telemetry immediately
  runDryRun();
  runSize();
});
