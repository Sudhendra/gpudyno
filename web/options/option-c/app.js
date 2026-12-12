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
const value = id => $(id).value;
const number = id => $(id).valueAsNumber;
function element(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = String(text).replaceAll("\u2014", "·");
  if (cls) node.className = cls;
  return node;
}

// Package plate. Project each layer from the same square coordinate system.
function drawPackage() {
  const ink = "currentColor", paper = "var(--paper)", steel = "var(--steel)";
  function svg(parent, tag, attrs, text) {
    const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k,v] of Object.entries(attrs)) n.setAttribute(k,v);
    if (text) n.textContent = text;
    parent.append(n);
    return n;
  }
  const path = (p,d,stroke=ink,width=.8,fill="none") =>
    svg(p,"path",{d,stroke,"stroke-width":width,fill});
  const plate = $("chip");
  const grid = svg(plate,"g",{stroke:"var(--line)"});
  for (let x=30;x<=430;x+=40) {
    for (let y=14;y<=294;y+=40) {
      const r = (x===30 || x===430) && (y===14 || y===294) ? 5 : 1;
      path(grid,`M${x-r} ${y}h${2*r}M${x} ${y-r}v${2*r}`,r===5?"var(--muted)":"var(--line)");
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

function setTheme(dark) {
  document.documentElement.style.colorScheme = dark ? "dark" : "light";
  $("theme").setAttribute("aria-pressed",String(dark));
}
setTheme(matchMedia("(prefers-color-scheme: dark)").matches);
$("theme").onclick = () => setTheme(document.documentElement.style.colorScheme !== "dark");

const commands = [ $("command").textContent, "claude mcp add gpudyno -- gpudyno mcp", "uses: Sudhendra/gpudyno@v0.2.0" ];
const copyLabel = $("copy").querySelector("span");
let copyTimer;
Array.from($("tabs").children).forEach((tab,i) => {
  tab.onclick = () => {
    for(const t of $("tabs").children) t.setAttribute("aria-pressed", String(t===tab));
    $("command").textContent = commands[i];
    $("prompt").textContent = i===2 ? "-" : "$";
    copyLabel.textContent = "Copy";
  };
});
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("command").textContent);
    copyLabel.textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents($("command"));
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    copyLabel.textContent = "Selected";
  }
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => copyLabel.textContent="Copy",1600);
};

function stats(rows) {
  const group = element("div",null,"stats");
  for (const [label,value,hint] of rows) {
    const cell = element("div",label);
    cell.append(element("strong",value));
    if (hint) cell.append(element("small",hint));
    group.append(cell);
  }
  return group;
}
function table(headers,rows,selected=-1) {
  const wrap = element("div",null,"scroll");
  wrap.tabIndex = 0;
  const t = element("table");
  const head = t.createTHead().insertRow();
  for (const label of headers) head.append(element("th",label));
  const body = t.createTBody();
  rows.forEach((cells,i) => {
    const row = body.insertRow();
    if(i===selected) row.className="pick";
    for(const cell of cells) row.append(element("td",cell));
  });
  wrap.append(t);
  return wrap;
}
function notice(text,kind="") {
  return element("p",text,"notice "+kind);
}
async function request(route,payload,signal) {
  const response = await fetch("/v1/"+route, payload ? {
    method:"POST", headers:{"Content-Type":"application/json"},body:JSON.stringify(payload),signal
  } : {});
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) throw new Error(data?.message || data?.error || "Check the gpudyno API connection ("+response.status+").");
  return data;
}

// Each form owns its request, so a slower previous response cannot overwrite edits.
function connect(formId,outId,compute) {
  const form=$(formId), out=$(outId);
  let controller,timer;
  function schedule(delay=0) {
    clearTimeout(timer);
    controller?.abort();
    if(formId==="trace") {
      $("operators").replaceChildren();
      $("timing").textContent="";
    }
    const valid=form.checkValidity();
    out.replaceChildren(notice(valid?"Computing…":"Enter values within the allowed range.",valid?"":"warn"));
    if(!valid) return;
    timer=setTimeout(async () => {
      controller=new AbortController();
      const {signal}=controller;
      try {
        const render=await compute((route,data)=>request(route,data,signal));
        if(!signal.aborted) render(out);
      } catch(error) {
        if(!signal.aborted) out.replaceChildren(notice(error.message,"error"));
      }
    },delay);
  }
  form.onsubmit=e=>{e.preventDefault();schedule()};
  form.oninput=()=>schedule(220);
  schedule.cancel=()=>{
    clearTimeout(timer);
    controller?.abort();
  };
  schedule();
  return schedule;
}

let hardware={};
function showSpec() {
  const gpu=value("gpu"), spec=hardware[gpu];
  $("spec").textContent=gpu.toUpperCase()+(spec ? ` · ${spec.hbm_capacity_gb} GB · ${spec.sm_count} SMs`:"");
}
request("hardware").then(data=>{hardware=data.gpus;showSpec()}).catch(showSpec);

function memory(parts) {
  const box=element("div","VRAM breakdown","tag");
  const track=element("div",null,"track"), legend=element("div",null,"legend");
  const colors=["var(--steel)","var(--ochre)","var(--rust)","var(--ink)","var(--muted)"];
  Object.entries(parts).forEach(([key,gb],i)=>{
    if(gb<=0) return;
    const segment=element("span"), swatch=element("i");
    segment.style.flexGrow=gb*1000;
    segment.style.background=swatch.style.background=colors[i%colors.length];
    const label=element("span",(key==="activations_peak"?"activations":key)+" "+gb+" GB");
    label.prepend(swatch);
    legend.append(label);
    track.append(segment);
  });
  if(track.childElementCount) box.append(track);
  else legend.textContent="Component estimates unavailable for this trace.";
  return [box,legend];
}
async function trace(post) {
  const code=value("code"), gpu=value("gpu"), filename=$("filename").textContent;
  const start=performance.now();
  const finish=mode=>$("timing").textContent=`CPU · ${mode} · ${Math.round(performance.now()-start)} ms`;
  if(code.includes("@triton.jit")) {
    const ir=await post("kernel/analyze",{code,filename,gpu,run_ptxas:false});
    return out=>{
      const r=ir.resources;
      finish(ir.analysis_mode);
      out.replaceChildren(stats([
        ["IR score",ir.ir_score+" / 100"],["Shared memory",r.smem_kib+" KiB"],
        ["Occupancy",r.theoretical_occupancy_pct+"%",r.max_ctas_per_sm+" CTA/SM"],
        ["WGMMA / TMA",ir.instructions.wgmma_ops+" / "+ir.instructions.tma_ops,r.spill_bytes+" B spilled"]
      ]));
      for(const s of ir.strengths||[]) out.append(notice(s));
      for(const h of ir.hazards||[]) out.append(notice(h,"warn"));
    };
  }
  const payload={code,filename,gpu,dtype:value("dtype"),backward:$("backward").checked};
  const dr=await post("dryrun",payload);
  if(dr.status==="CRASH_DETECTED") return out=>{
    finish("Crash detected");
    out.replaceChildren(notice([dr.crash.type,dr.crash.message,dr.crash.location].filter(Boolean).join(" · "),"error"));
  };
  const sol=await post("sol",payload);
  return out=>{
    finish(dr.trace_mode);
    const capacity=hardware[gpu]?.hbm_capacity_gb;
    const fit=capacity ? (dr.vram_gb<=capacity?"Fits":"OOM")+" · "+capacity+" GB available" : gpu.toUpperCase();
    out.replaceChildren(stats([
      ["Predicted step",dr.total_us.toLocaleString("en-US")+" µs","95% CI "+dr.ci_95_us.join(" to ")+" µs"],
      ["Peak VRAM",dr.vram_gb.toFixed(2)+" GB",fit],
      ["Speed of light",sol.overall_sol_pct+"%","Priority · "+sol.optimization_priority],
      ["Bottleneck",dr.primary_bottleneck,"$"+dr.est_cost_usd.toFixed(4)+" / "+dr.steps+" steps"]
    ]),...memory(dr.vram_breakdown_gb||{}),notice("SOL · "+sol.agent_guidance,sol.stop_optimizing?"":"warn"));
    if(dr.ops?.length) {
      const details=element("details");
      details.append(element("summary","Traced operators ("+dr.ops.length+")"),
        table(["Operator","Predicted","SOL","Bottleneck"],dr.ops.map(o=>[o.label,o.predicted_us.toFixed(1)+" µs",o.sol_efficiency_pct+"%",o.bottleneck])));
      $("operators").append(details);
    }
  };
}

async function size(post) {
  const report=await post("size",{
    model:value("model"),dtype:value("precision"),users:number("users"),
    context_len:number("context"),hours:number("hours")
  });
  return out=>{
    const mem=report.memory_gb;
    const rows=report.options.map(o=>[
      o.gpu_count+"× "+o.gpu_key.toUpperCase(),o.total_vram_gb+" GB",o.single_gpu_fits?"Fits":"OOM",
      o.tok_s_per_user.toFixed(1),Math.round(o.ttft_ms)+" ms","$"+o.cost_per_hr.toFixed(2),
      "$"+o.total_run_cost.toFixed(2),"$"+o.cost_per_1m_tokens.toFixed(3)
    ]);
    out.replaceChildren(element("div",`${mem.total_required.toFixed(1)} GB required · Weights ${mem.weights.toFixed(1)} GB · KV cache ${mem.kv_cache.toFixed(1)} GB`,"tag"),
      table(["Configuration","VRAM","1 GPU","Tok/s/user","TTFT","Hourly","Run total","$/1M tok"],rows,
        report.options.findIndex(o=>o.gpu_key===report.recommended)),
      notice("Recommendation · "+report.verdict));
  };
}
function signed(n) {return (n>=0?"+":"")+n}
// Render the fixed comment structure as text and table cells, never as HTML.
function commentPreview(markdown) {
  const preview=element("article",null,"preview");
  const lines=markdown.split("\n");
  const cells=line=>line.slice(1,-1).split("|").map(cell=>cell.trim().replaceAll("**",""));
  for(let i=0;i<lines.length;i++) {
    const line=lines[i].trim();
    if(!line || line.startsWith("<!--")) continue;
    if(line.startsWith("| Metric |")) {
      const rows=[];
      i++;
      while(lines[i+1]?.startsWith("|")) rows.push(cells(lines[++i]));
      preview.append(table(cells(line),rows));
      continue;
    }
    const text=line.replace(/^### |^> /,"").replaceAll("**","").replaceAll("`","").replace(/^_(.*)_$/,"$1");
    preview.append(element(line.startsWith("###")?"strong":"div",text));
  }
  return preview;
}

async function diff(post) {
  const identical=value("before")===value("after");
  const r=await post("diff",{
    before_code:value("before"),after_code:value("after"),before_filename:"baseline.py",
    after_filename:"candidate.py",max_latency_regression_pct:number("limit"),
    fleet_gpus:number("fleet"),fail_on_oom:$("oom").checked,include_markdown:true
  });
  return out=>{
    const e=r.economics, mo=e.monthly_fleet_delta_usd;
    const rows=[["CI gate",r.gate.passed?"PASS":"BLOCKED",r.verdict]];
    if(r.verdict!=="CRASH_DETECTED") rows.push(
      ["Latency",signed(r.delta_pct)+"%",r.before.us+" → "+r.after.us+" µs"],
      ["Peak VRAM",signed(r.vram_delta_gb)+" GB",r.before.vram_gb+" → "+r.after.vram_gb+" GB"],
      ["Monthly fleet cost",(mo<0?"-":"+")+"$"+Math.abs(mo).toLocaleString("en-US"),e.fleet_gpus+"× H200 · "+Math.round(e.duty_cycle*100)+"% duty"]
    );
    out.replaceChildren(stats(rows));
    if(rows.length>1) out.append(notice(r.within_noise_floor?
      `Abstain · Within the ${r.noise_floor_pct}% noise floor. Verify with paired GPU runs.`:
      `Outside the ${r.noise_floor_pct}% noise floor · ${r.speedup}× predicted speedup.`,r.within_noise_floor?"warn":""));
    if(identical && r.vram_delta_gb!==0) {
      out.append(notice("The API returned different VRAM estimates for identical source. Treat the memory delta as measurement variation.","warn"));
    }
    for(const reason of r.gate.failure_reasons) out.append(notice(reason,"error"));
    if(r.markdown) out.append(element("h3","GitHub PR comment preview"),commentPreview(r.markdown));
  };
}

function updateEditor() {
  const kernel=value("code").includes("@triton.jit");
  $("backward").disabled=$("dtype").disabled=kernel;
  $("runLabel").textContent=kernel?"Analyze IR":"Run trace";
  $("lines").textContent=value("code").split("\n").map((_,i)=>i+1).join("\n");
}
function preset() {
  const p=PRESETS[value("preset")];
  $("filename").textContent=p.filename;
  $("code").value=p.code;
  $("code").scrollTo(0,0);
  updateEditor();
}
$("code").onscroll=()=>$("lines").style.transform=`translateY(-${$("code").scrollTop}px)`;
$("code").oninput=updateEditor;
$("preset").oninput=preset;
$("gpu").oninput=showSpec;
preset();
showSpec();
$("before").value=PRESETS.llama_fused.code;
$("after").value=PRESETS.llama_unfused.code;
function markEdited(editor,output,action,cancel) {
  $(editor).addEventListener("input",()=>{
    cancel();
    $(output).replaceChildren(notice("Source edited. "+action+" to refresh estimates.","warn"));
  });
}
const runTrace=connect("trace","result",trace);
$("reset").onclick=()=>{preset();runTrace()};
connect("size","options",size);
const runDiff=connect("diff","comparison",diff);
markEdited("code","result","Run the analysis",runTrace.cancel);
$("code").addEventListener("input",()=>{
  $("operators").replaceChildren();
  $("timing").textContent="";
});
for(const editor of ["before","after"]) markEdited(editor,"comparison","Run diff",runDiff.cancel);
