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

// Recorded with the local gpudyno router and PyTorch 2.9.1. Only for the unchanged default when offline.
const sampleTrace = {
  "total_us": 1370.93,
  "ci_95_us": [
    1255.79,
    1486.07
  ],
  "vram_gb": 1.397,
  "vram_breakdown_gb": {
    "weights": 0.436,
    "inputs": 0.017,
    "activations_peak": 0.377,
    "optimizer": 0.0,
    "overhead": 0.566
  },
  "primary_bottleneck": "TENSOR_COMPUTE",
  "est_cost_usd": 0.0017,
  "ops": [
    {
      "label": "F.rms_norm((4, 512, 4096), bf16)",
      "op_type": "reduction",
      "predicted_us": 16.52,
      "sol_efficiency_pct": 60.6,
      "bottleneck": "HBM_BANDWIDTH",
      "vram_mb": 16.78,
      "sol_us": 10.02
    },
    {
      "label": "gemm(2048x4096 @ 4096x6144, bf16)",
      "op_type": "gemm",
      "predicted_us": 139.56,
      "sol_efficiency_pct": 98.8,
      "bottleneck": "TENSOR_COMPUTE",
      "vram_mb": 25.17,
      "sol_us": 137.84
    },
    {
      "label": "F.sdpa(B=4, H=32/8, Q=512, KV=512, D=128)",
      "op_type": "attention",
      "predicted_us": 19.71,
      "sol_efficiency_pct": 61.4,
      "bottleneck": "TENSOR_COMPUTE",
      "vram_mb": 16.78,
      "sol_us": 12.11
    },
    {
      "label": "gemm(2048x4096 @ 4096x4096, bf16)",
      "op_type": "gemm",
      "predicted_us": 93.51,
      "sol_efficiency_pct": 98.3,
      "bottleneck": "TENSOR_COMPUTE",
      "vram_mb": 16.78,
      "sol_us": 91.89
    },
    {
      "label": "aten.add((4, 512, 4096))",
      "op_type": "elementwise",
      "predicted_us": 12.39,
      "sol_efficiency_pct": 60.4,
      "bottleneck": "HBM_BANDWIDTH",
      "vram_mb": 16.78,
      "sol_us": 7.49
    },
    {
      "label": "F.rms_norm((4, 512, 4096), bf16)",
      "op_type": "reduction",
      "predicted_us": 10.54,
      "sol_efficiency_pct": 47.4,
      "bottleneck": "LAUNCH_LATENCY",
      "vram_mb": 16.78,
      "sol_us": 4.99
    },
    {
      "label": "gemm(2048x4096 @ 4096x28672, bf16)",
      "op_type": "gemm",
      "predicted_us": 659.13,
      "sol_efficiency_pct": 97.6,
      "bottleneck": "TENSOR_COMPUTE",
      "vram_mb": 117.44,
      "sol_us": 643.26
    },
    {
      "label": "aten.silu((4, 512, 14336))",
      "op_type": "elementwise",
      "predicted_us": 35.06,
      "sol_efficiency_pct": 81.8,
      "bottleneck": "HBM_BANDWIDTH",
      "vram_mb": 58.72,
      "sol_us": 28.68
    },
    {
      "label": "aten.mul((4, 512, 14336))",
      "op_type": "elementwise",
      "predicted_us": 49.15,
      "sol_efficiency_pct": 84.4,
      "bottleneck": "HBM_BANDWIDTH",
      "vram_mb": 58.72,
      "sol_us": 41.5
    },
    {
      "label": "gemm(2048x14336 @ 14336x4096, bf16)",
      "op_type": "gemm",
      "predicted_us": 322.97,
      "sol_efficiency_pct": 99.6,
      "bottleneck": "TENSOR_COMPUTE",
      "vram_mb": 16.78,
      "sol_us": 321.63
    },
    {
      "label": "aten.add((4, 512, 4096))",
      "op_type": "elementwise",
      "predicted_us": 12.39,
      "sol_efficiency_pct": 60.4,
      "bottleneck": "HBM_BANDWIDTH",
      "vram_mb": 16.78,
      "sol_us": 7.49
    }
  ]
};
const sampleSol = {
  "overall_sol_pct": 95.3,
  "stop_optimizing": true,
  "optimization_priority": "STOP",
  "max_recoverable_us": 64.03,
  "agent_guidance": "STOP kernel optimization: workload is already at 95.3% of NVIDIA H200 SXM (141GB HBM3e) SOL (only 64.0 us / 4.7% theoretical headroom left, fusion savings 0.0 us). Only algorithmic or precision changes (e.g., FP8/sparsity) can move latency meaningfully."
};

const $ = id => document.getElementById(id);
const value = id => $(id).value;
const number = id => Number(value(id));
const fmt = (n, digits = 2) => n.toLocaleString("en-US", {maximumFractionDigits: digits});
const clean = text => String(text).replaceAll("\u2014", "-");

function el(tag, cls = "", text) {
  const node = document.createElement(tag);
  node.className = cls;
  if (text != null) node.textContent = clean(text);
  return node;
}
function box(cls, ...children) {
  const node = el("div", cls);
  node.append(...children);
  return node;
}
function svg(tag, attrs = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, val] of Object.entries(attrs)) node.setAttribute(key, val);
  return node;
}
function notice(title, message, tone = "blue") {
  return box("notice " + tone, el("b", "", title), el("div", "", message));
}
function metrics(...entries) {
  return box("metrics", ...entries.map(([label, amount, unit, sub, tone]) => {
    const strong = el("strong", tone, amount);
    if (unit) strong.append(el("span", "", " " + unit));
    return box("", el("small", "", label), strong, el("p", "", sub));
  }));
}
function table(headers, rows, selected = -1) {
  const t = el("table");
  const head = t.createTHead().insertRow();
  headers.forEach(h => head.append(el("th", "", h)));
  const body = t.createTBody();
  rows.forEach((row, i) => {
    const tr = body.insertRow();
    if (i === selected) tr.className = "recommended";
    row.forEach(cell => tr.append(el("td", "", cell)));
  });
  const wrap = box("scroll", t);
  wrap.tabIndex = 0;
  return wrap;
}

async function request(route, payload) {
  let res;
  try {
    res = await fetch(route, payload ? {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)
    } : {cache:"no-store"});
  } catch {
    throw new Error("API unavailable. Open this page on the gpudyno server.");
  }
  if (res.status === 404 || !res.headers.get("content-type")?.includes("json")) throw new Error("API unavailable. Start the gpudyno server.");
  const data = await res.json();
  if (!res.ok) throw new Error(data.message || data.error || "HTTP " + res.status);
  return data;
}

let hardware = {};
function updateSpecs() {
  const gpu = value("gpu");
  const h = hardware[gpu];
  $("arch").textContent = h?.arch.split(" ")[0] || ({h200:"sm_90a",h100:"sm_90a",a100:"sm_80",l40s:"sm_89"})[gpu];
  $("spec").textContent = h ? [gpu.toUpperCase(), h.sm_count + " SMs", h.hbm_capacity_gb + " GB", h.hbm_peak_tb_s + " TB/s"].join("  ·  ") : "";
}
async function health() {
  try {
    hardware = (await request("/v1/hardware")).gpus;
    updateSpecs();
    $("health").textContent = "API live";
    $("health").className = "live";
  } catch {
    hardware = {};
    updateSpecs();
    $("health").textContent = "Offline";
    $("health").className = "error";
  }
}

function copyButton(button, read, icon = false) {
  if (icon) {
    const mark = svg("svg", {viewBox:"0 0 24 24"});
    mark.append(svg("path",{d:"M9 9h11v12H9zM5 15H3V3h12v2"}));
    button.append(mark);
  }
  const children = [...button.childNodes];
  button.onclick = async () => {
    const text = read();
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied";
    } catch {
      window.prompt("Copy manually", text);
    }
    setTimeout(() => button.replaceChildren(...children), 1200);
  };
}
document.querySelectorAll("[data-copy]").forEach(b => {
  b.title = b.dataset.copy;
  copyButton(b, () => b.dataset.copy, true);
});
copyButton($("copyCode"), () => value("code"), true);
copyButton($("copyPR"), () => $("comment").textContent);
copyButton($("copyYaml"), () => $("yaml").textContent);
$("theme").onclick = () => {
  const root = document.documentElement;
  const current = root.style.colorScheme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  root.style.colorScheme = current === "dark" ? "light" : "dark";
};
const modes = document.querySelectorAll("nav button");
modes.forEach(btn => btn.onclick = () => {
  modes.forEach(b => {
    b.setAttribute("aria-pressed", b === btn);
    $(b.getAttribute("aria-controls")).hidden = b !== btn;
  });
  $("spec").hidden = $("trace").hidden;
  if (!$("diff").hidden && !$("comparison").childElementCount) $("gate").requestSubmit();
});

const code = $("code");
function cursor() {
  const prefix = code.value.slice(0,code.selectionStart);
  $("cursor").textContent = "Ln " + prefix.split("\n").length + ", Col " + (prefix.length - prefix.lastIndexOf("\n"));
}
function syncScroll() {
  $("highlight").scrollTop = $("lines").scrollTop = code.scrollTop;
  $("highlight").scrollLeft = code.scrollLeft;
}
function highlight() {
  const content = document.createDocumentFragment();
  const tokens = /(#.*|".*?"|'.*?'|\b(?:import|as|class|def|return|for|in|from|if|else|True|False|None|super)\b|\b\d+(?:\.\d+)?(?:e-?\d+)?\b|\b[A-Za-z_]\w*(?=\())/g;
  code.value.split(tokens).forEach((t, i) => {
    if (i % 2 === 0) content.append(t);
    else content.append(el("span", t.startsWith("#") ? "muted" : /^["'\d]/.test(t) ? "literal" :
      /^[A-Z_]|^forward$|^get_inputs$/.test(t) ? "warm" : "keyword", t));
  });
  content.append("\n");
  $("highlight").replaceChildren(content);
  $("lines").textContent = code.value.split("\n").map((_,i) => i+1).join("\n");
  const kernel = code.value.includes("@triton.jit");
  $("dtype").disabled = $("backward").disabled = kernel;
  syncScroll();
  cursor();
}
code.onscroll = syncScroll;
code.onkeyup = code.onclick = code.onselect = cursor;
code.onkeydown = e => {
  if (e.key === "Tab" && !e.shiftKey) {
    e.preventDefault();
    code.setRangeText("    ", code.selectionStart, code.selectionEnd, "end");
    code.dispatchEvent(new Event("input"));
  }
};
document.addEventListener("keydown", e => {
  if (!$("trace").hidden && (e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    run();
  }
});

const blue = "var(--ascii-blue)", warm = "var(--ascii-warm)", gray = "var(--muted)";
function key(label, color, tick = false) {
  const mark = el("i", tick ? "tick" : "");
  mark.style.color = color;
  return box("key", mark, label);
}
function chart(ops, gpu) {
  const title = box("row title", el("h3", "", "Operator latency"),
    box("legend", key("Compute",blue), key("HBM",warm), key("Other",gray), key("SOL ceiling","",true)));
  const sorted = ops.map((op,index) => ({...op,index})).sort((a,b) => b.predicted_us - a.predicted_us);
  const raw = Math.max(sorted[0].predicted_us, .01) / 4;
  const step = 10 ** Math.floor(Math.log10(raw));
  const limit = Math.ceil(raw/step) * step * 4;
  const scale = box("scale", ...[0,1,2,3,4].map(i => el("span","",fmt(i*limit/4,4))));
  const axis = box("plot axis",el("span","","OPERATOR"),scale,el("span","","TIME µs"),el("span","","SOL %"));
  const plot = box("block",title,axis);
  const rows = sorted.map(o => {
    const name = o.label.split("(")[0].replace(/^(F|aten)\./,"");
    const color = /HBM|MEMORY/.test(o.bottleneck) ? warm : /COMPUTE|MUFU/.test(o.bottleneck) ? blue : gray;
    const row = el("button","plot");
    const bar = svg("svg",{"aria-hidden":"true"});
    for (let x=0;x<=100;x+=25) bar.append(svg("line",{x1:x+"%",x2:x+"%",y2:"100%",stroke:"var(--line)","stroke-dasharray":x?"2 3":"0"}));
    const width = 100*o.predicted_us/limit;
    const sol = o.sol_us ?? o.predicted_us*o.sol_efficiency_pct/100;
    const marker = 100*sol/limit + "%";
    bar.append(svg("rect",{y:9,height:14,width:width+"%",fill:color}));
    for (const stroke of ["var(--panel)","var(--fg)"]) {
      bar.append(svg("line",{x1:marker,x2:marker,y1:6,y2:26,stroke,"stroke-width":stroke==="var(--fg)" ? 1.6:3.5}));
    }
    const label = el("span","","");
    label.append(el("span","muted",String(o.index+1).padStart(2,"0")+" "),name);
    const dims = /^gemm\((\d+)x\d+ @ \d+x(\d+)/.exec(o.label);
    if (dims) label.append(el("small","muted"," "+dims[1]+"×"+dims[2]));
    row.append(label, bar, el("span","",o.predicted_us.toFixed(2)),el("span","",o.sol_efficiency_pct.toFixed(1)+"%"));
    row.title = clean(o.label+" · "+o.bottleneck+" · SOL "+fmt(sol)+" µs");
    row.setAttribute("aria-expanded","false");
    const detail = el("div","detail",row.title+" · "+fmt(Math.max(0,o.predicted_us-sol))+" µs headroom");
    detail.hidden = true;
    row.onclick = () => {
      detail.hidden = !detail.hidden;
      row.setAttribute("aria-expanded", !detail.hidden);
    };
    return box("",row,detail);
  });
  plot.append(...rows);
  if (rows.length>7) {
    const more = el("button","link");
    function show(all) {
      rows.slice(7).forEach(r => r.hidden = !all);
      more.textContent = all ? "Show top 7 ↑" : "Show all " + rows.length + " operators ↓";
      more.onclick = () => show(!all);
    }
    show(false);
    plot.append(more);
  }
  const h = hardware[gpu];
  const peak = h?.sustained_tflops?.[value("dtype").toLowerCase()];
  if (peak && h.hbm_peak_tb_s) {
    const toggle = el("button","link",gpu.toUpperCase()+" roofline ↗");
    title.firstChild.textContent = "Latency breakdown";
    const curve = box("detail");
    const ridge = peak/h.hbm_peak_tb_s;
    // Estimate logical traffic from one read of each operand and one output write.
    // The API provides GEMM dimensions, not hardware traffic counters.
    const points = [];
    for (const o of sorted) {
      const match = /^gemm\((\d+)x(\d+) @ \d+x(\d+), (\w+)\)/.exec(o.label);
      if (!match || !o.predicted_us) continue;
      const [,m,k,n] = match.map(Number);
      const bytes = {bf16:2,fp16:2,fp32:4,fp8:1}[match[4]];
      if (!bytes) continue;
      const flops = 2*m*k*n;
      points.push({op:o.index+1, intensity:flops/(bytes*(m*k+k*n+m*n)), rate:flops/o.predicted_us/1e6});
    }
    const maxX = Math.max(ridge*2,...points.map(p=>p.intensity))*1.08;
    const maxY = Math.max(peak,...points.map(p=>p.rate));
    const x = v => 20+460*v/maxX;
    const y = v => 130-100*v/maxY;
    const graph = svg("svg",{viewBox:"0 0 500 160",role:"group","aria-label":"Compute and memory roofline with predicted GEMM throughput"});
    graph.append(svg("path",{d:"M20 10V130H480M20 "+y(peak)+"H"+x(ridge)+"V130",stroke:"var(--line)",fill:"none"}),
      svg("path",{d:"M20 130L"+x(ridge)+" "+y(peak),stroke:warm,"stroke-width":3}),
      svg("path",{d:"M"+x(ridge)+" "+y(peak)+"H480",stroke:blue,"stroke-width":3}));
    for (const [left,top,text] of [[24,17,h.hbm_peak_tb_s+" TB/s"],[330,17,peak+" TFLOP/s"],[20,149,"0"],[Math.max(36,x(ridge)-15),149,fmt(ridge)+" FLOP/B"],[422,149,fmt(maxX,0)]]) {
      const t = svg("text",{x:left,y:top,fill:"currentColor"});
      t.textContent = text;
      graph.append(t);
    }
    const hint = el("div","muted");
    const explain = () => hint.textContent = points.length ?
      "Predicted GEMMs · Logical bytes count each input and output once." : "No GEMM dimensions available for this trace.";
    explain();
    for (const p of points) {
      const label = "Op "+p.op+" · "+fmt(p.intensity)+" FLOP/B · "+fmt(p.rate)+" TFLOP/s";
      const dot = svg("circle",{cx:x(p.intensity),cy:y(p.rate),r:5,fill:"var(--fg)",stroke:"var(--panel)","stroke-width":1.5,tabindex:0,"aria-label":label});
      dot.onfocus = dot.onmouseenter = dot.onclick = () => hint.textContent = label;
      dot.onblur = dot.onmouseleave = explain;
      graph.append(dot);
    }
    curve.append("Empirical "+gpu.toUpperCase()+" roofline · "+value("dtype"),graph,hint);
    curve.hidden = true;
    toggle.onclick = () => {
      curve.hidden = !curve.hidden;
      toggle.textContent = curve.hidden ? gpu.toUpperCase()+" roofline ↗" : "Hide roofline ↑";
    };
    const actions = box("row");
    if (plot.lastChild.classList.contains("link")) actions.append(plot.lastChild);
    actions.append(toggle);
    plot.append(actions,curve);
  }
  return plot;
}

function memory(dr) {
  const total = dr.vram_gb;
  const read = el("span","readout");
  const reset = () => read.textContent = total.toFixed(3)+" GB peak";
  reset();
  const section = box("block memory",box("row title",el("h3","","VRAM breakdown"),read));
  const breakdown = dr.vram_breakdown_gb || {};
  const stack = svg("svg",{class:"stack","aria-label":"VRAM components"}), legend = box("legend");
  const parts = [
    ["Weights","weights",blue],["Inputs","inputs","light-dark(#8eb6d4,#386c8d)"],
    ["Activations","activations_peak",warm],["Optimizer","optimizer","var(--ascii-rust)"],["Overhead","overhead",gray]
  ];
  const sum = parts.reduce((v,[,prop])=>v+(breakdown[prop]||0),0);
  let offset = 0;
  for (const [name,prop,color] of parts) {
    const amount = breakdown[prop] || 0;
    const item = el("button","key",name);
    const swatch = el("i");
    swatch.style.color = color;
    item.prepend(swatch);
    legend.append(item);
    const nodes = [item];
    if (amount) {
      const segment = svg("rect",{x:offset/sum*100+"%",width:amount/sum*100+"%",height:15,fill:color,stroke:"var(--panel)"});
      offset += amount;
      stack.append(segment);
      nodes.push(segment);
    }
    for (const node of nodes) {
      const label = name+" · "+amount.toFixed(3)+" GB";
      node.setAttribute("aria-label",label);
      node.onfocus = node.onmouseenter = node.onclick = () => read.textContent = label;
      node.onblur = node.onmouseleave = reset;
    }
  }
  if (stack.childElementCount) section.append(stack,legend);
  else section.append(el("div","muted","No component data for this trace."));
  const scale = Math.max(141,total);
  const graph = svg("svg",{class:"capacity",role:"img","aria-label":total+" GB compared with H100 and H200 limits"});
  graph.append(svg("rect",{width:"100%",height:6,y:13,fill:"var(--soft)"}),
    svg("rect",{width:total/scale*100+"%",height:6,y:13,fill:total>141?"var(--ascii-rust)":blue}));
  for (const [gb,name] of [[0,"0 GB"],[80,"H100 · 80 GB"],[141,"H200 · 141 GB"]]) {
    const x = gb/scale*100+"%";
    const label = svg("text",{x,y:36,fill:total>gb && gb?"var(--ascii-rust)":gray,"font-size":10,"text-anchor":gb?"end":"start"});
    label.textContent = name;
    graph.append(svg("line",{x1:x,x2:x,y1:9,y2:23,stroke:"var(--fg)"}),label);
  }
  section.append(graph);
  return section;
}

function traceReport(dr,sol,gpu) {
  if (dr.crash) return notice("Crash detected · "+dr.crash.type,[dr.crash.message,dr.crash.location].filter(Boolean).join(" · "),"error");
  if (!dr.ops?.length) return notice("No operators traced",sol.agent_guidance || dr.notes?.join(" "),"warm");
  const cap = hardware[gpu]?.hbm_capacity_gb || {h200:141,h100:80,a100:80,l40s:48}[gpu];
  const oom = dr.vram_gb > cap;
  const ops = dr.ops.map((op,i) => ({...op,sol_us:sol.ops?.[i]?.sol_us ?? op.sol_us}));
  const result = document.createDocumentFragment();
  result.append(metrics(
    ["Predicted step",fmt(dr.total_us),"µs","95% CI "+dr.ci_95_us.map(x=>fmt(x,0)).join(" to ")],
    ["Peak VRAM",dr.vram_gb.toFixed(2),"GB",(oom?"OOM":"Fits")+" · "+gpu.toUpperCase()+" "+cap+" GB",oom?"error":""],
    ["SOL efficiency",sol.overall_sol_pct+"%","",dr.primary_bottleneck.toLowerCase().replaceAll("_"," "),"blue"]
  ));
  if (oom) result.append(notice("Out of memory",fmt(dr.vram_gb-cap)+" GB over selected capacity","error"));
  result.append(chart(ops,gpu),memory(dr),
    notice(sol.stop_optimizing?"SOL verdict · Stop optimizing":"SOL verdict · "+sol.optimization_priority+" priority",sol.agent_guidance,sol.stop_optimizing?"blue":"warm"),
    box("block",box("row title",el("h3","","Traced operators"),el("span","readout","$"+dr.est_cost_usd.toFixed(4)+" / "+fmt(dr.steps||1000)+" steps")),
    table(["Operator","µs","SOL %","Limit","MB"],ops.map(o => [o.label,o.predicted_us,o.sol_efficiency_pct,o.bottleneck,o.vram_mb]))));
  return result;
}
function kernelReport(ir) {
  const r = ir.resources;
  const grid = metrics(["IR score",ir.ir_score,"/ 100",ir.analysis_mode],["SMEM",r.smem_kib,"KiB","Shared memory"],
    ["Occupancy",r.theoretical_occupancy_pct+"%","",r.max_ctas_per_sm+" CTA/SM"],
    ["WGMMA / TMA",ir.instructions.wgmma_ops+" / "+ir.instructions.tma_ops,"",r.spill_bytes+" B spilled"]);
  grid.classList.add("kernel");
  return box("",grid,...ir.strengths.map(s=>notice("Strength",s)),...ir.hazards.map(s=>notice("Hazard",s,"warm")));
}
let revision = 0;
const timing = $("timing"), report = $("report");
async function run() {
  const id = ++revision;
  const start = performance.now();
  const gpu = value("gpu"), filename = PRESETS[value("preset")].filename;
  const payload = {code:code.value,filename,gpu,dtype:value("dtype").toLowerCase(),backward:$("backward").checked};
  $("export").disabled = $("run").disabled = true;
  timing.className = "";
  timing.textContent = "Tracing on CPU";
  report.replaceChildren();
  try {
    let data, output;
    if (payload.code.includes("@triton.jit")) {
      data = await request("/v1/kernel/analyze",{code:payload.code,filename,gpu,run_ptxas:false});
      output = kernelReport(data);
    } else {
      const dr = await request("/v1/dryrun",payload);
      if (revision !== id) return;
      const sol = dr.crash ? {} : await request("/v1/sol",payload);
      data = {dr,sol};
      output = traceReport(dr,sol,gpu);
    }
    if (revision !== id) return;
    report.replaceChildren(output);
    timing.className = data.dr?.crash?"error":"live";
    timing.textContent = "CPU · "+Math.round(performance.now()-start)+" ms";
    timing.title = data.dr?.trace_mode || data.analysis_mode || "";
    $("export").disabled = false;
    $("export").onclick = () => {
      const link = el("a");
      link.href = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
      link.download = filename+".json";
      link.click();
      setTimeout(()=>URL.revokeObjectURL(link.href),1000);
    };
  } catch (err) {
    if (revision !== id) return;
    timing.className = "error";
    if (err.message.startsWith("API unavailable") && gpu==="h200" && payload.dtype==="bf16" && !payload.backward && payload.code===PRESETS.llama_fused.code) {
      timing.textContent = "Offline · Sample";
      report.replaceChildren(traceReport(sampleTrace,sampleSol,gpu));
    } else {
      timing.textContent = "Trace failed";
      report.replaceChildren(notice("Trace error",err.message,"error"));
    }
  } finally {
    if (revision === id) $("run").disabled = false;
  }
}
function loadPreset() {
  const preset = PRESETS[value("preset")];
  $("filename").textContent = preset.filename;
  code.value = preset.code;
  code.setSelectionRange(0,0);
  code.scrollTop = code.scrollLeft = 0;
  highlight();
  run();
}
code.oninput = () => {
  revision++;
  $("run").disabled = false;
  $("export").disabled = true;
  timing.className = "";
  timing.textContent = "Source changed";
  report.replaceChildren(el("div","detail","Run trace to analyze the edited source."));
  highlight();
};
$("run").onclick = run;
$("reset").onclick = $("preset").onchange = loadPreset;
for (const id of ["gpu","dtype","backward"]) $(id).onchange = () => { updateSpecs(); run(); };

function sizeReport(rep) {
  const m = rep.memory_gb;
  const bars = box("block",el("h3","","Cost per 1M tokens"));
  const max = Math.max(...rep.options.map(o=>o.cost_per_1m_tokens),.001);
  const rows = rep.options.map(o => {
    const gpu = o.gpu_key.toUpperCase();
    const name = o.gpu_count+"× "+gpu;
    const bar = el("i");
    bar.style.width = 100*o.cost_per_1m_tokens/max+"%";
    bar.style.color = gpu==="H200"?blue:gray;
    bars.append(box("cost",el("span","",name),box("row",bar),el("span","","$"+o.cost_per_1m_tokens.toFixed(3))));
    return [name,o.total_vram_gb,o.single_gpu_fits?"Fits":"OOM",o.tok_s_per_user.toFixed(1),Math.round(o.ttft_ms)+" ms","$"+o.cost_per_hr.toFixed(2),"$"+(o.cost_per_hr*number("hours")).toFixed(2)];
  });
  return box("", metrics(["Required",fmt(m.total_required),"GB","Peak VRAM"],["Weights",fmt(m.weights),"GB","Model"],["KV cache",fmt(m.kv_cache),"GB","All users"]),
    notice("Recommendation",rep.verdict),bars,table(["GPU","GB","1 GPU","Tok/s/user","TTFT","$/hr","Run cost"],rows,rep.options.findIndex(o=>o.gpu_key===rep.recommended)));
}
function workflow() {
  $("yaml").textContent = `name: gpudyno
on: pull_request
permissions:
  contents: read
  pull-requests: write
jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0
      - uses: Sudhendra/gpudyno@v0.2.0
        with:
          target-file: model.py
          max-latency-regression: "${number("limit")}"
          fleet-gpus: "${number("fleet")}"
          fail-on-oom: "${$("oom").checked}"
          post-comment: "true"`;
}
function diffReport(rep) {
  const e = rep.economics;
  const cost = e.monthly_fleet_delta_usd;
  const signed = n => (n>=0?"+":"")+fmt(n);
  const verdict = notice(rep.gate.passed?"PASS":"BLOCKED",rep.verdict,rep.gate.passed?"blue":"error");
  verdict.firstChild.className = "stamp";
  $("comment").textContent = clean(rep.markdown || "No PR comment returned.");
  $("copyPR").disabled = !rep.markdown;
  return box("",metrics(
    ["Latency",signed(rep.delta_pct)+"%","",rep.before.us+" → "+rep.after.us+" µs",rep.delta_pct>6?"error":""],
    ["VRAM",signed(rep.vram_delta_gb),"GB",fmt(rep.before.vram_gb)+" → "+fmt(rep.after.vram_gb)+" GB"],
    ["Fleet / mo",(cost>=0?"+":"-")+"$"+fmt(Math.abs(cost)),"",e.fleet_gpus+"× H200 · $"+e.hourly_rate_usd+"/hr",cost>0?"error":"blue"]
  ),verdict);
}
function bindReport(formId,outputId,route,payload,render) {
  const form = $(formId), out = $(outputId);
  let version = 0;
  function invalidate() {
    version++;
    out.replaceChildren(el("div","detail","Inputs changed. Run again to update results."));
    if (formId==="gate") {
      workflow();
      $("comment").textContent = "Run the gate to preview the comment.";
      $("copyPR").disabled = true;
    }
  }
  form.oninput = invalidate;
  if (formId==="gate") $("before").oninput = $("after").oninput = invalidate;
  form.onsubmit = async event => {
    event.preventDefault();
    invalidate();
    const current = version;
    out.replaceChildren(el("div","detail","Evaluating on CPU..."));
    try {
      const result = await request(route,payload());
      if (version===current) out.replaceChildren(render(result));
    } catch (err) {
      if (version===current) out.replaceChildren(notice("Request failed",err.message,"error"));
    }
  };
}
$("before").value = PRESETS.llama_fused.code;
$("after").value = PRESETS.llama_unfused.code;
bindReport("gate","comparison","/v1/diff",()=>({
  before_code:value("before"),after_code:value("after"),before_filename:"baseline.py",after_filename:"candidate.py",
  max_latency_regression_pct:number("limit"),fleet_gpus:number("fleet"),fail_on_oom:$("oom").checked,include_markdown:true
}),diffReport);
bindReport("sizer","matrix","/v1/size",()=>({
  model:value("model"),dtype:value("precision").toLowerCase(),users:number("users"),context_len:number("context"),hours:number("hours")
}),sizeReport);
workflow();
health();
setInterval(health,30000);
loadPreset();
$("sizer").requestSubmit();
