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

const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const value = id => $(id).value;
const num = id => $(id).valueAsNumber;
const clean = s => String(s ?? "").replaceAll("\u2014", "·");
function make(tag, text, cls = "") {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = clean(text);
  return node;
}

// Package plate. Project each layer from the same square coordinate system.
function drawPackage() {
  const ink = "currentColor", paper = "var(--bg)", steel = "var(--ascii-blue)";
  function svg(parent, tag, attrs, text) {
    const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k,v] of Object.entries(attrs)) n.setAttribute(k,v);
    if (text) n.textContent = text;
    parent.append(n);
    return n;
  }
  const path = (p,d,stroke=ink,width=.8,fill="none") =>
    svg(p,"path",{d,stroke,"stroke-width":width,fill});
  const plate = $("package");
  const grid = svg(plate,"g",{stroke:"var(--border)"});
  for (let x=30;x<=430;x+=40) {
    for (let y=14;y<=294;y+=40) {
      const r = (x===30 || x===430) && (y===14 || y===294) ? 5 : 1;
      path(grid,`M${x-r} ${y}h${2*r}M${x} ${y-r}v${2*r}`,r===5?"var(--muted)":"var(--border)");
    }
  }
  function slab(size,y,depth,base=false) {
    const w=size*.94, h=size*.46;
    const g=svg(plate,"g",{transform:`translate(230 ${y})`});
    path(g,`M${-w} ${h}l${w} ${h} ${w} ${-h}v${depth}l${-w} ${h} ${-w} ${-h}Z`,ink,1,paper);
    let hatch="";
    for(let i=-w+1;i<w;i+=base?2:3)
      hatch+=`M${i} ${2*h-Math.abs(i)*h/w}v${depth}`;
    path(g,hatch,ink,base?1.25:.65);
    const top=svg(g,"g",{transform:"matrix(.94 .46 -.94 .46 0 0)"});
    svg(top,"rect",{width:size,height:size,fill:paper,stroke:ink,"stroke-width":1.4});
    return top;
  }
  const base=slab(192,94,10,true);
  let contacts="";
  for (let i=5;i<188;i+=4) {
    for(const j of [4,9,14,178,183,188]) contacts+=`M${i} ${j}h1.8M${j} ${i}h1.8`;
  }
  path(base,contacts,ink,1.8);
  const guides=svg(plate,"g",{"stroke-dasharray":"3 3"});
  path(guides,"M50 88v94M410 88v94M230 176v95","var(--muted)");
  const board=slab(178,60,7);
  for(let i=4;i<175;i+=4) {
    path(board,`M${i} 2v10l8 8M2 ${i}h10l8 8M${i} 176v-10l-8 -8M176 ${i}h-10l-8 -8`,ink,.6);
  }
  const die=slab(146,26,12);
  for(const x of [4,111]) {
    for(const y of [5,52,99]) {
      svg(die,"rect",{x,y,width:31,height:42,stroke:ink,fill:"var(--soft)"});
      let lines="";
      for(let i=2;i<30;i+=2) lines+=`M${x+i} ${y+2}v38`;
      path(die,lines,ink,.9);
      path(die,`M${x} ${y+21}h31`,paper,2);
    }
  }
  svg(die,"rect",{x:39,y:5,width:68,height:136,fill:steel,stroke:ink});
  for(let x=41;x<105;x+=17) {
    for(let y=8;y<138;y+=11) {
      path(die,`M${x} ${y}h13v8h-13ZM${x+3} ${y}v8m3 -8v8m3 -8v8`,paper,.85);
    }
  }
  path(die,"M73 5v136M39 73h68",ink,2);
  for(const [x,y,dx,dy,label] of [[169,86,-60,-50,"HBM3e"],[249,78,83,-43,"GPU DIE"],[329,219,38,42,"SUBSTRATE"]]) {
    const end=dx<0?30:430;
    path(plate,`M${x} ${y}l${dx} ${dy}H${end}`,steel,1);
    svg(plate,"circle",{cx:x,cy:y,r:3,fill:steel,stroke:paper});
    svg(plate,"text",{x:end,y:y+dy-6,fill:steel,"text-anchor":dx<0?"start":"end"},label);
  }
}
drawPackage();

const commands = [
  $("command").textContent,
  "claude mcp add --transport http gpudyno https://gpudyno.dev/mcp",
  "npx skills add Sudhendra/gpudyno",
  "uses: Sudhendra/gpudyno@v0.4.0",
];
const copyLabel = $("copy").querySelector("span");

Array.from($("tabs").children).forEach((tab,i) => {
  tab.onclick = () => {
    for(const t of $("tabs").children) t.setAttribute("aria-pressed", String(t===tab));
    $("command").textContent = commands[i];
    $("prompt").textContent = i===3 ? "-" : "$";
    copyLabel.textContent = "Copy";
  };
});

const tabs = all('[role=tab]');
function activate(tab) {
  for (const t of tabs) {
    t.setAttribute("aria-selected", t === tab);
    t.tabIndex = t === tab ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = t !== tab;
  }
  tab.focus();
}
tabs.forEach((tab, i) => {
  tab.onclick = () => activate(tab);
  tab.onkeydown = e => {
    const next = {Home:0, End:2, ArrowRight:(i+1)%3, ArrowLeft:(i+2)%3}[e.key];
    if (Number.isInteger(next)) {
      e.preventDefault();
      activate(tabs[next]);
    }
  };
});

document.addEventListener("click", async e => {
  const button = e.target.closest("[data-copy]");
  if (!button) return;
  const target = $(button.dataset.copy);
  try {
    await navigator.clipboard.writeText(target.textContent);
    button.querySelector("span")?.replaceChildren("Copied");
    if (button.dataset.copy === "markdown") button.textContent = "Copied";
    $("copied").textContent = "Copied to clipboard";
    setTimeout(() => {
      if (button.id === "copy") copyLabel.textContent = "Copy";
      else button.textContent = "Copy Markdown";
      $("copied").textContent = "";
    }, 1600);
  } catch {
    const range = document.createRange();
    range.selectNodeContents(target);
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    $("copied").textContent = "Text selected. Use your copy shortcut.";
  }
});

const editor = $("code");
const isTriton = () => editor.value.includes("@triton.jit");
function paint() {
  const frag = document.createDocumentFragment();
  editor.value.split("\n").forEach((line, index) => {
    const row = make("span");
    row.dataset.line = index + 1;
    for (const word of line.split(/(#.*|\b(?:from|import|as|class|def|return|for|in|True|False|self|\d+|\w+(?=\())\b)/g)) {
      if (!word) continue;
      if (/^(from|import|as|class|def|return|for|in|True|False|\d+)$/.test(word)) row.append(make("span",word,"rust"));
      else if (/^\w+$/.test(word)) row.append(make("span",word,"blue"));
      else row.append(word);
    }
    frag.append(row,"\n");
  });
  $("paint").replaceChildren(frag);
  editor.onscroll();
  $("back").disabled = $("dtype").disabled = $("adviseBtn").disabled = isTriton();
  $("runLabel").textContent = isTriton() ? "Analyze kernel" : "Run trace";
}
editor.onscroll = () => $("paint").scrollTo(editor.scrollLeft,editor.scrollTop);
editor.oninput = paint;
$("expand").onclick = () => {
  const expanded = editor.closest(".editor").classList.toggle("expanded");
  $("expand").setAttribute("aria-expanded",expanded);
  $("expand").title = expanded ? "Collapse editor" : "Expand editor";
  $("expand").setAttribute("aria-label",$("expand").title);
};
function preset() {
  const p = PRESETS[value("preset")];
  $("filename").textContent = p.filename;
  editor.value = p.code;
  editor.scrollTo(0,0);
  paint();
}
$("before").value = PRESETS.llama_fused.code;
$("after").value = PRESETS.llama_unfused.code;
$("preset").onchange = () => { preset(); $("trace").requestSubmit(); };
editor.onkeydown = e => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") $("trace").requestSubmit();
};

function metrics(...items) {
  const grid = make("div","","metrics");
  for (const [label, main, sub, warn] of items) {
    const item = make("div");
    item.append(make("small",label),make("strong",main,warn ? "rust" : ""),clean(sub));
    grid.append(item);
  }
  return grid;
}
function table(name, headers, rows) {
  const wrap = make("div","","scroll");
  wrap.tabIndex = 0;
  wrap.setAttribute("role","region");
  wrap.setAttribute("aria-label",name);
  const tbl = make("table");
  tbl.setAttribute("aria-label",name);
  const head = tbl.createTHead().insertRow();
  headers.forEach(h => head.append(make("th",h)));
  const body = tbl.createTBody();
  for (const [cells,highlight] of rows) {
    const tr = body.insertRow();
    if (highlight) tr.className = "blue";
    cells.forEach(c => tr.append(make("td",c)));
  }
  wrap.append(tbl);
  return wrap;
}
function mdTable(title, headers, rows, footer = "") {
  const sep = headers.map((_, i) => i === 0 ? ":---" : "---:").join(" | ");
  const lines = [
    `### ${title}`,
    `| ${headers.join(" | ")} |`,
    `| ${sep} |`,
    ...rows.map(r => `| ${r.join(" | ")} |`),
  ];
  if (footer) lines.push("", footer);
  lines.push("", "_Predicted on CPU by [gpudyno.dev](https://gpudyno.dev)_");
  return lines.join("\n");
}
function shareBar(title, mdText) {
  const id = "md_" + Math.random().toString(36).slice(2, 8);
  const header = make("div", "", "line");
  const copy = make("button", "Copy Markdown", "secondary");
  copy.type = "button";
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(mdText);
      copy.textContent = "Copied";
      $("copied").textContent = "Markdown copied to clipboard";
      setTimeout(() => { copy.textContent = "Copy Markdown"; $("copied").textContent = ""; }, 1600);
    } catch {
      $("copied").textContent = "Clipboard unavailable";
    }
  };
  header.append(make("strong", title), copy);
  header.dataset.mdId = id;
  return header;
}
const note = (text, warn=false) => make("p",text,warn ? "error" : "note");
async function api(route, body, signal) {
  let res, data;
  try {
    res = await fetch("/v1/"+route, body ? {
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body),signal
    } : {signal});
    data = await res.json();
  } catch {
    throw Error("Cannot reach the gpudyno API. Start gpudyno api and open /options/final/index.html on that server.");
  }
  if (!res.ok) throw Error(data.message || data.error || "HTTP "+res.status);
  return data;
}

// Only the latest request for each panel can update it.
function bind(id, compute) {
  const form = $(id), status = form.querySelector("[role=status]");
  const results = form.querySelector(".results");
  const run = form.querySelector(".run");
  let pending;
  form.oninput = () => {
    pending?.abort();
    pending = null;
    results.replaceChildren();
    status.textContent = "Inputs changed";
    run.disabled = false;
    if (id === "trace") telemetry("Idle");
  };
  form.onsubmit = async event => {
    event.preventDefault();
    pending?.abort();
    const request = pending = new AbortController();
    const timer = setTimeout(() => request.abort(), 60000);
    const start = performance.now();
    results.replaceChildren();
    run.disabled = true;
    status.textContent = "Running on CPU…";
    if (id === "trace") {
      telemetry("Tracing");
      refreshHardware();
    }
    try {
      const report = await compute(request.signal);
      if (pending !== request) return;
      results.replaceChildren(...report.nodes);
      status.textContent = clean(report.mode || "Complete") + " · " + Math.round(performance.now()-start) + " ms";
      if (id === "trace") telemetry(...report.load);
    } catch (err) {
      if (pending !== request) return;
      if (id === "trace") telemetry("Unavailable");
      const msg = request.signal.aborted ? "Request timed out. Try again." : err.message;
      const box = note(msg,true);
      box.append(" ",reportIssueLink("Workbench request failed ("+id+")",msg,id==="trace"?editor.value:""));
      results.replaceChildren(box);
      status.textContent = "Request failed";
    } finally {
      clearTimeout(timer);
      if (pending === request) run.disabled = false;
    }
  };
}
function reportIssueLink(title, details, snippet) {
  const params = new URLSearchParams({
    template: "bug_report.yml",
    title: title.slice(0, 100),
    surface: "Web Workbench (gpudyno.dev)",
    repro: (snippet || "").slice(0, 1800),
    actual: (details || "").slice(0, 800),
    env: "gpudyno.dev",
  });
  const a = make("a", "Report unexpected bug on GitHub ↗");
  a.href = "https://github.com/Sudhendra/gpudyno/issues/new?" + params.toString();
  a.target = "_blank";
  a.rel = "noopener";
  a.style.marginLeft = "8px";
  a.style.textDecoration = "underline";
  return a;
}

const pretty = s => clean(s).toLowerCase().replaceAll("_"," ")
  .replace(/^./,c=>c.toUpperCase()).replace(/\b(ast|hbm|sm|l2|cuda|vram)\b/gi,c=>c.toUpperCase());
let traceMode = "trace";
$("adviseBtn").onclick = () => { traceMode = "advise"; $("trace").requestSubmit(); };
$("trace").querySelector(".run").onclick = () => { traceMode = "trace"; };

bind("trace",async signal => {
  const modeNow = traceMode;
  traceMode = "trace";
  const source = {code:editor.value,filename:PRESETS[value("preset")].filename,gpu:value("gpu")};
  if (modeNow === "advise" && !isTriton()) {
    const r = await api("advise",{code:source.code,filename:source.filename,dtype:value("dtype"),backward:$("back").checked,optimize:"cost"},signal);
    if (r.crash || r.status === "CRASH_DETECTED") {
      const detail = [r.crash?.type,r.crash?.message,r.crash?.location].filter(Boolean).join(" · ") || "CPU trace failed";
      const box = note(detail,true);
      box.append(" ",reportIssueLink("Advise crash: "+(r.crash?.type || "Error"),detail,source.code));
      return {mode:"Crash detected",load:["Crash"],nodes:[box]};
    }
    const best = r.options.find(o => o.gpu_key === r.recommended_gpu) || r.options[0];
    const rows = r.options.map(o => [[
      o.min_gpus+"× "+o.gpu_key.toUpperCase(),
      o.step_us.toLocaleString()+" µs",
      o.overall_sol_pct+"%",
      "$"+o.total_hourly_usd.toFixed(2),
      "$"+o.cost_per_1m_steps_usd.toFixed(2),
      o.pareto_optimal ? "Yes" : "No",
      o.calibration_status === "bare_metal_blind_validated" ? "Blind-val" : "Calibrated"
    ], o.gpu_key === r.recommended_gpu]);
    const md = mdTable(
      `5-GPU Pareto Advisor (${source.filename}, ${value("dtype").toUpperCase()})`,
      ["GPU","Step","SOL","$/hr","$/1M steps","Pareto","Calibration"],
      rows.map(([c]) => c),
      `**Verdict:** ${r.verdict}`
    );
    return {
      mode: "5-GPU Pareto · " + pretty(r.trace_mode),
      load: ["Traced", [best.overall_sol_pct, null, null]],
      nodes: [
        metrics(
          ["Best cost GPU", best.min_gpus+"× "+best.gpu_key.toUpperCase(), "$"+best.cost_per_1m_steps_usd.toFixed(2)+" / 1M steps"],
          ["Step latency", best.step_us.toLocaleString()+" µs", best.steps_per_sec.toLocaleString()+" steps/s"],
          ["Peak VRAM", r.vram_gb.toFixed(2)+" GB", best.fits_single_gpu ? "Fits 1 GPU" : "Needs "+best.min_gpus+"×"],
          ["Pareto frontier", (r.pareto_gpus || []).map(g=>g.toUpperCase()).join(", "), r.savings_vs_h200_pct != null ? Math.round(r.savings_vs_h200_pct)+"% vs H200" : ""]
        ),
        note(r.verdict),
        shareBar("5-GPU cost and latency comparison", md),
        table("5-GPU Pareto advisor",["GPU","Step","SOL","$/hr","$/1M steps","Pareto","Calibration"],rows),
        ...(r.notes || []).map(n => note(n))
      ]
    };
  }
  if (isTriton()) {
    const ir = await api("kernel/analyze",{...source,run_ptxas:false},signal);
    const r = ir.resources, i = ir.instructions;
    return {mode:ir.analysis_mode,load:["Kernel",[r.theoretical_occupancy_pct,null,null]],nodes:[
      metrics(["IR score",ir.ir_score+" / 100"],["Shared memory",r.smem_kib+" KiB"],
        ["Occupancy",r.theoretical_occupancy_pct+"%",r.max_ctas_per_sm+" CTA/SM"],
        ["WGMMA / TMA",i.wgmma_ops+" / "+i.tma_ops,r.spill_bytes+" B spills"]),
      ...(ir.strengths || []).map(s=>note(s)),...(ir.hazards || []).map(s=>note(s,true))
    ]};
  }
  const payload = {...source,dtype:value("dtype"),backward:$("back").checked};
  const [dry,oracle] = await Promise.allSettled(["dryrun","sol"].map(route=>api(route,payload,signal)));
  if (dry.status === "rejected") throw dry.reason;
  const d = dry.value, s = oracle.value;
  if (d.crash || d.status === "CRASH_DETECTED") {
    const detail = [d.crash?.type,d.crash?.message,d.crash?.location].filter(Boolean).join(" · ") || "CPU trace failed";
    const box = note(detail,true);
    box.append(" ",reportIssueLink("Tracer crash: "+(d.crash?.type || "Error"),detail,source.code));
    return {mode:"Crash detected",load:["Crash"],nodes:[box]};
  }
  const ops = s?.ops?.length ? s.ops : d.ops || [];
  const capacity = hardware[source.gpu]?.hbm_capacity_gb ?? ({b200:180,h200:141,h100:80,a100:80,l40s:48})[source.gpu];
  const oom = d.status === "OOM" || d.vram_gb > capacity;
  const nodes = [metrics(
    ["Predicted step",d.total_us+" µs","95% CI "+d.ci_95_us.join(" to ")+" µs"],
    ["Peak VRAM",d.vram_gb.toFixed(2)+" GB",oom ? "Out of memory" : capacity ? "of "+capacity+" GB" : "",oom],
    ["Speed of light",s ? s.overall_sol_pct+"%" : "N/A",s?.optimization_priority && pretty(s.optimization_priority)+" priority"],
    ["Bottleneck",pretty(d.primary_bottleneck),"$"+d.est_cost_usd.toFixed(4)+" / "+(d.steps || 1000)+" steps"]
  )];
  if (d.trace_mode === "ast_fallback") nodes.push(note("Static AST estimate. Dynamic shapes and runtime errors may be missed."));
  if (s) nodes.push(note("SOL Oracle · "+s.agent_guidance));
  else nodes.push(note("SOL unavailable. "+oracle.reason.message,true));
  if (ops.length) {
    const opRows = ops.map(o=>[o.label,o.predicted_us+" µs",o.sol_efficiency_pct+"%",pretty(o.bottleneck)]);
    const md = mdTable(
      `gpudyno Trace (${source.filename} on ${source.gpu.toUpperCase()})`,
      ["Operator","Predicted","SOL","Bottleneck"],
      opRows,
      `Step: **${d.total_us} µs** (95% CI ${d.ci_95_us.join(" to ")} µs) | VRAM: **${d.vram_gb.toFixed(2)} GB**`
    );
    nodes.push(shareBar("Traced operators", md));
    nodes.push(table("Traced operators",["Operator","Predicted","SOL","Bottleneck"],opRows.map(c=>[c,false])));
  }
  else nodes.push(note("No operators detected.",true));
  const total = ops.reduce((n,o)=>n+o.predicted_us,0);
  const weighted = metric => total ? ops.reduce((n,o)=>n+metric(o)*o.predicted_us,0)/total : null;
  const bars = [
    ops.every(o=>Number.isFinite(o.wave_efficiency_pct)) ? weighted(o=>o.wave_efficiency_pct) : null,
    weighted(o=>/hbm|memory/i.test(o.bottleneck) ? o.sol_efficiency_pct : 0),
    weighted(o=>/gemm|matmul|attention|conv|linear/i.test(o.op_type || o.label) ? o.sol_efficiency_pct : 0)
  ];
  return {mode:"CPU · "+pretty(d.trace_mode),nodes,load:[oom ? "OOM" : total ? "Traced" : "No ops",bars,ops]};
});

let sizeMode = "size";
$("slaBtn").onclick = () => { sizeMode = "serve"; $("size").requestSubmit(); };
$("size").querySelector(".run").onclick = () => { sizeMode = "size"; };

bind("size",async signal => {
  const modeNow = sizeMode;
  sizeMode = "size";
  if (modeNow === "serve") {
    const targetGpu = value("gpu") || "h200";
    const r = await api("serve",{
      model: value("model"),
      gpu: targetGpu,
      dtype: value("precision"),
      kv_dtype: value("precision") === "fp8" ? "fp8" : "bf16",
      prompt_len: Math.min(num("context"), 32768),
      output_len: 512,
    }, signal);
    const m = r.memory_gb;
    const rows = r.sweep.map(p => [[
      String(p.concurrency),
      p.total_vram_gb.toFixed(1)+" GB",
      Math.round(p.ttft_ms)+" ms",
      p.tpot_ms.toFixed(1)+" ms",
      p.tok_s_per_user.toFixed(1),
      "$"+p.cost_per_1m_output_tokens_usd.toFixed(3),
      !p.fits_kv_cache ? "OOM" : (p.sla_met ? "PASS" : "MISS")
    ], p.sla_met && p.concurrency === r.max_sla_concurrency]);
    const md = mdTable(
      `Serving SLA Sweep (${r.model} on ${r.tp}× ${r.gpu_key.toUpperCase()}, ${r.dtype.toUpperCase()})`,
      ["Conc","VRAM","TTFT","TPOT","Tok/s/usr","$/1M out","SLA"],
      rows.map(([c]) => c),
      `**Verdict:** ${r.verdict}`
    );
    return {
      mode: "Serving SLA · " + r.gpu_key.toUpperCase(),
      nodes: [
        metrics(
          ["KV OOM cliff", r.max_concurrent_before_oom+" users", m.available_kv+" GB KV free"],
          ["Max SLA users", r.max_sla_concurrency+" users", "TTFT <= 1s · TPOT <= 50ms"],
          ["Weights VRAM", m.weights+" GB", m.kv_per_request+" GB KV / req"],
          ["Hourly rate", "$"+r.total_hourly_usd.toFixed(2)+"/hr", r.tp+"× "+r.gpu_key.toUpperCase()]
        ),
        note(r.verdict, r.max_concurrent_before_oom === 0),
        shareBar("Continuous-batching concurrency sweep ("+r.gpu_key.toUpperCase()+")", md),
        table("Serving SLA sweep",["Conc","VRAM","TTFT","TPOT","Tok/s/usr","$/1M out","SLA"],rows),
        ...(r.notes || []).map(n => note(n))
      ]
    };
  }
  const r = await api("size",{model:value("model"),dtype:value("precision"),users:num("users"),context_len:num("context"),hours:num("hours")},signal);
  const m = r.memory_gb;
  const rows = r.options.map(o=>[[o.gpu_count+"× "+o.gpu_key.toUpperCase()+" · "+o.total_vram_gb+" GB",o.single_gpu_fits?"Yes":"No",o.tok_s_per_user,Math.round(o.ttft_ms)+" ms","$"+o.cost_per_hr.toFixed(2),"$"+o.cost_per_1m_tokens.toFixed(3)],o.gpu_key === (r.recommended?.gpu_key || r.recommended)]);
  const md = mdTable(
    `5-GPU Sizing (${r.model}, ${r.dtype.toUpperCase()}, ${r.users} users @ ${r.context_len} ctx)`,
    ["Configuration","Fits 1 GPU","Tok/s/user","TTFT","$/hr","$/1M tok"],
    rows.map(([c]) => c),
    `**Recommendation:** ${r.verdict}`
  );
  return {nodes:[
    metrics(["VRAM required",m.total_required+" GB"],["Weights",m.weights+" GB"],["KV cache",m.kv_cache+" GB"],["Overhead",(m.overhead ?? (m.total_required-m.weights-m.kv_cache).toFixed(1))+" GB"]),
    note(r.verdict),
    shareBar("5-GPU fleet comparison", md),
    table("Fleet configurations",["Configuration","Fits one","Tok/s/user","TTFT","$/hr","$/1M tok"],rows)
  ]};
});
const signed = n => (n>=0?"+":"")+n;
bind("diff",async signal => {
  const r = await api("diff",{before_code:value("before"),after_code:value("after"),before_filename:"baseline.py",after_filename:"candidate.py",
    max_latency_regression_pct:num("reg"),fleet_gpus:num("fleet"),fail_on_oom:$("oom").checked,include_markdown:true},signal);
  const cost = r.economics.monthly_fleet_delta_usd;
  const nodes = [metrics(["PR gate",r.gate.passed?"Pass":"Blocked","",!r.gate.passed],
    ["Latency",signed(r.delta_pct)+"%",r.before.us+" → "+r.after.us+" µs"],
    ["VRAM",signed(r.vram_delta_gb.toFixed(2))+" GB",r.before.vram_gb+" → "+r.after.vram_gb+" GB"],
    ["Fleet / month",(cost>=0?"+":"-")+"$"+Math.abs(Math.round(cost)).toLocaleString(),r.economics.fleet_gpus+"× H200"]),note(r.verdict,!r.gate.passed)];
  if (r.markdown) {
    const header = make("div","","line"), copy = make("button","Copy Markdown");
    copy.type = "button";
    copy.dataset.copy = "markdown";
    header.append(make("strong","Sticky PR comment"),copy);
    const preview = make("pre",r.markdown,"preview");
    preview.id = "markdown";
    preview.tabIndex = 0;
    nodes.push(header,preview);
  }
  return {nodes};
});

let hardware = {};
const memories = {b200:"HBM3e",h200:"HBM3e",h100:"HBM3",a100:"HBM2e",l40s:"GDDR6"};
function profile() {
  const key = value("gpu"), h = hardware[key];
  $("chip").textContent = {b200:"Blackwell B200 SXM",h200:"Hopper H200 SXM",h100:"Hopper H100 SXM5",a100:"Ampere A100",l40s:"Ada L40S"}[key];
  $("memory").textContent = memories[key];
  $("spec").replaceChildren();
  if (roof) draw();
  if (!h) {
    $("spec").append(make("dt","Profile unavailable"));
    return;
  }
  for (const [label,metric] of [
    ["Architecture",h.arch.split(" ")[0]],["Multiprocessors",h.sm_count+" SMs"],
    ["Memory",h.hbm_capacity_gb+" GB "+memories[key]],["Peak bandwidth",h.hbm_peak_tb_s+" TB/s"],
    ["L2 cache",h.l2_cache_mib+" MiB"]]) {
    $("spec").append(make("dt",label),make("dd",metric));
  }
}
const meters = all(".meter");
for (const meter of meters) {
  for (let j=0;j<34;j++) meter.querySelector("div").append(make("i"));
}
let bars = [], points = [], flash = 0;
function telemetry(state, readings=[], ops=[]) {
  profile();
  bars = readings;
  points = ops;
  flash = performance.now();
  $("signal").textContent = state;
  meters[0].firstElementChild.textContent = state === "Kernel" ? "Occupancy" : "SM waves";
  meters.forEach((meter,i) => {
    const v = readings[i];
    meter.querySelector("output").textContent = v == null ? "N/A" : v.toFixed(1)+"%";
    meter.querySelectorAll("i").forEach((tick,n)=>tick.style.backgroundColor = n < Math.round(v*.34) ? "" : "transparent");
  });
  draw();
}

const canvas = document.querySelector("canvas");
const ctx = canvas.getContext("2d");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
let paused = reduced.matches, roof = false, pointer = null, colors;
function theme(choice) {
  document.documentElement.style.colorScheme = choice === "system" ? "light dark" : choice;
  for (const b of all("[data-theme]")) b.setAttribute("aria-pressed",b.dataset.theme === choice);
  const probe = make("span");
  document.body.append(probe);
  colors = ["fg","ascii-blue","ascii-warm","ascii-rust","muted","border","bg"].map(name=>{
    probe.style.color = "var(--"+name+")";
    return getComputedStyle(probe).color;
  });
  probe.remove();
  draw();
}
let choice = "system";
try { choice = localStorage.getItem("gpudyno-theme") || choice; } catch {}
for (const b of all("[data-theme]")) b.onclick = () => {
  theme(choice = b.dataset.theme);
  try { localStorage.setItem("gpudyno-theme",choice); } catch {}
};
matchMedia("(prefers-color-scheme: dark)").onchange = () => theme(choice);
function motion() {
  $("motion").textContent = paused ? "▷" : "Ⅱ";
  $("motion").title = paused ? "Play animation" : "Pause animation";
  $("motion").setAttribute("aria-label",$("motion").title);
}
$("motion").onclick = () => {paused = !paused; motion();};
function view(showRoof) {
  roof = showRoof;
  canvas.closest("aside").classList.toggle("plot",roof);
  $("roof").setAttribute("aria-pressed",roof);
  $("die").setAttribute("aria-pressed",!roof);
  draw();
}
$("roof").onclick = () => view(true);
$("die").onclick = () => view(false);
$("figure").onclick = () => view(!roof);
canvas.onpointermove = e => {
  pointer = [e.offsetX/canvas.clientWidth*80,e.offsetY/canvas.clientHeight*48];
  draw();
};
canvas.onpointerleave = () => {pointer = null; draw();};

// A fixed character lattice keeps the tiny package traces aligned at any display scale.
function draw() {
  ctx.clearRect(0,0,640,512);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = "bold 12px Menlo, monospace";
  const now = performance.now();
  const phase = paused ? 0 : Math.floor(now/115);
  const sweep = paused ? -10 : (now-flash)/18;
  function glyph(x,y,c,ink=0,opacity=1) {
    const near = pointer && Math.hypot(x-pointer[0],y-pointer[1])<5;
    ctx.fillStyle = colors[near ? 1 : ink];
    ctx.globalAlpha = near || Math.abs(sweep-x)<3 ? 1 : opacity;
    ctx.fillText(c,x*8+4,y*10.6+6);
  }
  if (roof) {
    drawRoof();
    return;
  }
  for (let y=0;y<48;y++) for (let x=0;x<80;x++) {
    const a = Math.min(x,79-x), b = Math.min(y,47-y);
    const seed = (x*31+y*17+x*y*3)%41;
    if ((a===1 && b<3)||(b===1 && a<3)) glyph(x,y,a===b?"+":b===1?"-":"|",4,.65);
    else if (a<5 || b<3) glyph(x,y,"·",4,.32);
    else if (a===5 || b===3) glyph(x,y,a===5?":":"=",0,.65);
    else if (a<10 || b<7) {
      if (a<10 && b<7) glyph(x,y,a===7&&b===5?"◎":"·",2,.85);
      else if (a<10) glyph(x,y,y%3===0?"·":a===7?"=":"-",0,.57);
      else glyph(x,y,x%3===0?"·":b===5?"!":"|",0,.55);
    } else if (a===10 || b===7) glyph(x,y,a===10?"|":"=",0,.95);
    else if (a<23) {
      const row = (y-9+33)%11;
      if (a<12 || a>20 || row>8) glyph(x,y,a===22?":":"·",0,.5);
      else if (a===12 || a===20 || row===0 || row===8) glyph(x,y,"+",2,.95);
      else glyph(x,y,"#%+=#"[seed%5],2,(phase+y)%11===0?1:.58+(bars[1]||0)/300+seed/170);
    } else if (b===8 || a===23) glyph(x,y,a===23?"|":"=",0,.9);
    else if (b>=22) glyph(x,y,b===22?"=":x%4===0?"|":"#",3,.75);
    else if (a>=38) glyph(x,y,a===38?"|":":",0,.78);
    else {
      const u=(a-24)%7, v=(b-9)%7;
      const tensor = (u===2 || u===3) && (v===2 || v===3);
      const ink = tensor ? 3 : 1;
      const load = bars[tensor?2:0] || 0;
      const pulse = (phase+Math.floor(x/7)*3+Math.floor(y/7))%17===0;
      if (u===6 || v===6) glyph(x,y,"·",4,.55);
      else glyph(x,y,tensor?"@":(u===0||v===0)?"#":"%+*#="[seed%5],ink,pulse?1:.52+seed/190+load/420);
    }
  }
  ctx.globalAlpha = 1;
}
function drawRoof() {
  const h = hardware[value("gpu")];
  const dtype = value("dtype");
  const peak = h?.sustained_tflops?.[dtype];
  ctx.globalAlpha = 1;
  ctx.font = "20px Menlo, monospace";
  ctx.textAlign = "left";
  ctx.fillStyle = colors[0];
  if (!peak || !h.hbm_peak_tb_s || isTriton()) {
    ctx.fillText(isTriton() ? "Select a PyTorch model for roofline" : "Hardware profile unavailable",30,246,580);
    return;
  }
  // A logarithmic intensity axis shows both the memory slope and compute plateau.
  const ridge = peak / h.hbm_peak_tb_s;
  const x = intensity => 80 + Math.log2(intensity)*52;
  const y = intensity => 275 - 203*Math.min(1,intensity/ridge);
  ctx.fillText(dtype.toUpperCase()+" · "+peak+" TFLOP/s",16,24);
  ctx.fillStyle = colors[4];
  ctx.fillText(h.hbm_peak_tb_s+" TB/s",472,24);
  for (let i=0;i<=10;i+=2) {
    const intensity = 2**i;
    ctx.strokeStyle = colors[5];
    ctx.beginPath();
    ctx.moveTo(x(intensity),62);
    ctx.lineTo(x(intensity),275);
    ctx.stroke();
    ctx.fillText(intensity,x(intensity)-10,299);
  }
  ctx.fillText("0",32,275);
  ctx.fillText(peak,8,72,64);
  ctx.fillText("Arithmetic intensity (FLOP/byte)",111,334);
  ctx.strokeStyle = colors[4];
  ctx.beginPath();
  ctx.moveTo(80,275);
  ctx.lineTo(600,275);
  ctx.stroke();
  ctx.lineWidth = 4;
  ctx.strokeStyle = colors[2];
  ctx.beginPath();
  for (let i=1;i<ridge;i*=1.02) ctx.lineTo(x(i),y(i));
  ctx.lineTo(x(ridge),72);
  ctx.stroke();
  ctx.strokeStyle = colors[1];
  ctx.beginPath();
  ctx.moveTo(x(ridge),72);
  ctx.lineTo(600,72);
  ctx.stroke();
  ctx.lineWidth = 1;
  const intensity = pointer && pointer[1]<30 ? 2**Math.max(0,Math.min(10,(pointer[0]*8-80)/52)) : ridge;
  ctx.fillStyle = colors[3];
  ctx.fillRect(x(intensity)-6,y(intensity)-6,12,12);
  ctx.fillText(intensity.toFixed(1)+" F/B · "+Math.min(peak,intensity*h.hbm_peak_tb_s).toFixed(1)+" TFLOP/s",90,120,455);
  ctx.fillStyle = colors[0];
  if (!points.length) ctx.fillText("Run a trace for operator efficiency",24,410,570);
  [...points].sort((a,b)=>b.predicted_us-a.predicted_us).slice(0,3).forEach((op,i)=>{
    const top = 384+i*44;
    ctx.fillStyle = colors[0];
    ctx.fillText(clean(op.label).slice(0,23),12,top,275);
    ctx.fillText(op.sol_efficiency_pct+"% SOL",503,top,130);
    ctx.fillStyle = colors[5];
    ctx.fillRect(306,top-5,180,10);
    ctx.fillStyle = colors[/hbm/i.test(op.bottleneck)?2:1];
    ctx.fillRect(306,top-5,1.8*Math.min(100,op.sol_efficiency_pct),10);
  });
}
theme(choice);
motion();
setInterval(()=>{if (!paused && !roof && !document.hidden) draw();},120);
preset();
let loadingHardware = false;
async function refreshHardware() {
  if (loadingHardware || hardware[value("gpu")]) return;
  loadingHardware = true;
  try {
    const data = await api("hardware",null,AbortSignal.timeout(12000));
    hardware = data.gpus || {};
  } catch {
    // The trace remains usable even when the device catalog is offline.
  } finally {
    loadingHardware = false;
    profile();
  }
}
$("trace").requestSubmit();
$("size").requestSubmit();
