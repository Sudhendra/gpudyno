"""Clean, high-craft terminal visualizations for gpudyno (zero emojis).

Provides:
1. 11x12 Hopper GH100 SM Die Floorplan (132 SMs) showing Wave 1 vs Wave Tail occupancy
   alongside live subsystem telemetry gauges (HBM3e, 50 MiB L2, Tensor Pipe, MUFU, Clock/Power).
2. 2D Unicode Log-Log Empirical Roofline Chart (Datasheet Peak vs Measured H200 SXM Curve)
   with workload markers plotted directly on the curve.
3. Horizontal Fleet Burn-Rate Timeline Bars (Before vs After waste collapse) scaled to
   annualized cluster dollars.
4. Side-by-Side What-If Counterfactual & Honest Abstention panels.
"""

from __future__ import annotations

import math
from typing import Any

from rich import box
from rich.columns import Columns
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .analytical import SimResult
from .hardware import H200_SXM, H200Spec


def gauge_bar(frac: float, width: int = 22, invert: bool = False) -> str:
    """Crisp single-line utilization bar without emojis."""
    f = max(0.0, min(1.0, frac))
    filled = int(round(f * width))
    if invert:
        color = "bright_red" if f >= 0.75 else "yellow" if f >= 0.45 else "bright_cyan"
    else:
        color = "bright_green" if f >= 0.75 else "yellow" if f >= 0.45 else "bright_red"
    return f"[{color}]{'█' * filled}[/{color}][dim]{'░' * (width - filled)}[/dim] {f*100:5.1f}%"


def _build_sm_grid(
    active_sms: int,
    total_sms: int = 132,
    rows: int = 11,
    cols: int = 12,
    active_style: str = "bold bright_green",
    stalled_sms: int = 0,
    title: str = "WAVE",
) -> Panel:
    """Render an 11x12 physical floorplan of the 132 Hopper SMs."""
    active_sms = max(0, min(total_sms, active_sms))
    stalled_sms = max(0, min(active_sms, stalled_sms))
    clean_active = active_sms - stalled_sms

    lines: list[Text] = []
    idx = 0
    for _ in range(rows):
        row_txt = Text(" ")
        for c in range(cols):
            if idx < clean_active:
                row_txt.append("██", style=active_style)
            elif idx < active_sms:
                row_txt.append("▓▓", style="bold yellow")
            else:
                row_txt.append("··", style="dim bright_black")
            if c < cols - 1:
                row_txt.append(" ")
            idx += 1
        lines.append(row_txt)

    body = Text("\n").join(lines)
    util_pct = (active_sms / max(total_sms, 1)) * 100.0
    sub = f"{active_sms}/{total_sms} SMs active ({util_pct:.0f}%)"
    border = "bright_green" if util_pct >= 80 else "yellow" if util_pct >= 40 else "bright_red"
    return Panel(
        body,
        title=f"[bold white]{title}[/bold white]",
        subtitle=f"[dim]{sub}[/dim]",
        border_style=border,
        box=box.ROUNDED,
        padding=(0, 1),
    )


def render_sm_die_view(res: SimResult, hw: H200Spec = H200_SXM) -> Panel:
    """Render the full 132-SM die floorplan (Wave 1 + Final Wave Tail) + Subsystem Telemetry."""
    ctas = int(res.details.get("ctas", hw.sm_count))
    waves = max(1, int(res.details.get("waves", math.ceil(ctas / hw.sm_count))))

    wave1_active = min(hw.sm_count, ctas)
    rem = ctas % hw.sm_count
    tail_active = hw.sm_count if (rem == 0 and ctas > 0) else rem

    # Color active SMs by bottleneck health
    w1_style = "bold bright_green" if res.bottleneck in ("TENSOR_COMPUTE", "HBM_BANDWIDTH") else "bold bright_cyan"
    stalled = int(wave1_active * 0.25) if res.bottleneck in ("L2_WRITE_EPILOGUE", "DEQUANT_ALU", "MUFU_SOFTMAX") else 0

    g1 = _build_sm_grid(
        wave1_active,
        total_sms=hw.sm_count,
        active_style=w1_style,
        stalled_sms=stalled,
        title="WAVE 1 (MAIN)",
    )
    if waves > 1:
        tail_style = "bold bright_green" if tail_active >= 100 else "bold yellow" if tail_active >= 48 else "bold bright_red"
        g2 = _build_sm_grid(
            tail_active,
            total_sms=hw.sm_count,
            active_style=tail_style,
            title=f"WAVE {waves} (TAIL)",
        )
        die_section = Columns([g1, g2], equal=True, expand=False)
    else:
        die_section = g1

    # Subsystem Telemetry Gauges
    hbm_frac = res.achieved_tb_s / max(res.hbm_ceiling_tb_s, 1e-6)
    tc_frac = res.achieved_tflops / max(res.compute_ceiling_tflops, 1e-6) if res.compute_ceiling_tflops > 0 else 0.0
    clk_frac = res.effective_clock_mhz / hw.max_sm_clock_mhz
    mufu_us = res.breakdown_us.get("mufu_softmax", 0.0)
    mufu_frac = min(1.0, mufu_us / max(res.predicted_us, 1e-6))
    l2_ep_us = res.breakdown_us.get("epilogue_l2", 0.0)
    l2_wr_frac = min(1.0, l2_ep_us / max(res.predicted_us * 0.5, 1e-6))

    tel = Table(box=box.SIMPLE, show_header=True, expand=True, padding=(0, 1))
    tel.add_column("SUBSYSTEM", style="bold cyan", width=22)
    tel.add_column("UTILIZATION / LOAD", width=31)
    tel.add_column("TELEMETRY", style="white")

    tel.add_row(
        "HBM3e Memory",
        gauge_bar(hbm_frac),
        f"{res.achieved_tb_s:.2f} / {res.hbm_ceiling_tb_s:.2f} TB/s (size-matched)",
    )
    tel.add_row(
        "Tensor Core Pipe",
        gauge_bar(tc_frac),
        f"{res.achieved_tflops:,.1f} / {res.compute_ceiling_tflops:,.0f} TFLOP/s",
    )
    tel.add_row(
        "50 MiB L2 Cache",
        gauge_bar(res.l2_hit_rate),
        f"hit {res.l2_hit_rate*100:.0f}%  |  epilogue wr pressure {l2_wr_frac*100:.0f}%",
    )
    tel.add_row(
        "SM Wave Efficiency",
        gauge_bar(res.wave_efficiency),
        f"{ctas} CTAs across {hw.sm_count} SMs ({waves} wave{'s' if waves != 1 else ''})",
    )
    if mufu_us > 0.01:
        tel.add_row(
            "MUFU exp2 Unit",
            gauge_bar(mufu_frac, invert=True),
            f"{mufu_us:,.1f} us softmax floor (16 ops/clk/SM)",
        )
    clk_state = "BOOST" if res.effective_clock_mhz >= 1920 else "700W SUSTAINED" if res.effective_clock_mhz >= 1780 else "POWER/THERMAL THROTTLED"
    tel.add_row(
        "SM Clock & Power",
        gauge_bar(clk_frac),
        f"{res.effective_clock_mhz:.0f} / {hw.max_sm_clock_mhz:.0f} MHz  [{clk_state}]",
    )

    legend = Text.from_markup(
        "[bold bright_green]██[/bold bright_green] Active SM   "
        "[bold yellow]▓▓[/bold yellow] Stall / Contention   "
        "[bold bright_red]██[/bold bright_red] Sparse Wave Tail   "
        "[dim bright_black]··[/dim bright_black] Dark / Idle SM"
    )

    header = Text.from_markup(
        f"[bold white]{res.op_name}[/bold white]   "
        f"[dim]|[/dim]   Latency: [bold bright_cyan]{res.predicted_us:,.2f} us[/bold bright_cyan] "
        f"[dim](95% CI {res.ci_low_us:,.1f}..{res.ci_high_us:,.1f} us)[/dim]   "
        f"[dim]|[/dim]   SoL: [bold]{res.sol_efficiency*100:.1f}%[/bold]   "
        f"[dim]|[/dim]   Bottleneck: [bold magenta]{res.bottleneck}[/bold magenta]"
    )

    group = Group(header, Text(""), die_section, legend, Text(""), tel)
    return Panel(
        group,
        title=f"[bold bright_cyan]GH100 DIE TELEMETRY  [{hw.name}][/bold bright_cyan]",
        border_style="cyan",
        box=box.HEAVY,
        padding=(1, 2),
    )


def render_unicode_roofline(
    workloads: list[tuple[str, SimResult]],
    dtype: str = "bf16",
    hw: H200Spec = H200_SXM,
    width: int = 64,
    height: int = 16,
) -> Panel:
    """Draw a 2D Unicode log-log Roofline Chart comparing Datasheet Peak vs Measured H200 SXM."""
    # Log-log axes: AI in [1, 2048] FLOP/B, Perf in [1, 2500] TFLOP/s
    x_min, x_max = math.log10(1.0), math.log10(2048.0)
    y_min, y_max = math.log10(2.0), math.log10(2400.0)

    peak_tf = hw.peak_tflops.get(dtype.lower(), 989.5)
    sust_tf = hw.effective_tflops(dtype, sustained=True)
    peak_bw = hw.hbm_peak_tb_s
    meas_bw_small = hw.cold_hbm_bw_tb_s(66 * 1024 * 1024)  # 3.72 TB/s
    meas_bw_large = hw.cold_hbm_bw_tb_s(512 * 1024 * 1024)  # 4.52 TB/s

    grid = [[" " for _ in range(width)] for _ in range(height)]
    styles = [["" for _ in range(width)] for _ in range(height)]

    def to_xy(ai: float, tf: float) -> tuple[int, int]:
        lx = max(x_min, min(x_max, math.log10(max(ai, 1.0))))
        ly = max(y_min, min(y_max, math.log10(max(tf, 2.0))))
        col = int(round((lx - x_min) / (x_max - x_min) * (width - 1)))
        row = height - 1 - int(round((ly - y_min) / (y_max - y_min) * (height - 1)))
        return col, row

    # 1. Datasheet theoretical ceiling (dim dashed)
    for col in range(width):
        ai = 10 ** (x_min + (col / (width - 1)) * (x_max - x_min))
        tf = min(peak_tf, ai * peak_bw)
        _, row = to_xy(ai, tf)
        grid[row][col] = "┄"
        styles[row][col] = "dim white"

    # 2. Measured sustained H200 ceiling (solid bright cyan)
    for col in range(width):
        ai = 10 ** (x_min + (col / (width - 1)) * (x_max - x_min))
        # Blend size-matched HBM ceiling across AI regime
        bw = meas_bw_small if ai < 32 else meas_bw_large
        tf = min(sust_tf, ai * bw)
        _, row = to_xy(ai, tf)
        grid[row][col] = "━" if tf >= sust_tf * 0.98 else "╱"
        styles[row][col] = "bold bright_cyan"

    # 3. Plot workload markers
    markers = "ABCDEFGHIJ"
    legend_rows: list[tuple[str, str, SimResult]] = []
    for i, (label, res) in enumerate(workloads[: len(markers)]):
        m = markers[i]
        col, row = to_xy(max(res.arithmetic_intensity, 1.2), max(res.achieved_tflops, 2.5))
        grid[row][col] = m
        styles[row][col] = "bold bright_green" if res.sol_efficiency >= 0.70 else "bold yellow" if res.sol_efficiency >= 0.45 else "bold bright_red"
        legend_rows.append((m, label, res))

    # Build rendered plot with Y-axis ticks
    plot_lines: list[Text] = []
    for r in range(height):
        ly = y_max - (r / (height - 1)) * (y_max - y_min)
        y_val = 10**ly
        tick = f"{y_val:6.0f} │" if r in (0, 4, 8, 12, height - 1) else "       │"
        line = Text(tick, style="dim")
        for c in range(width):
            line.append(grid[r][c], style=styles[r][c] or "")
        plot_lines.append(line)

    axis_x = Text("       └" + "─" * width, style="dim")
    labels_x = Text(
        "        1        8         32        128       512      2048  FLOP/Byte",
        style="dim",
    )
    key_line = Text.from_markup(
        f"  [dim white]┄┄[/dim white] Datasheet Peak ({peak_bw:.1f} TB/s, {peak_tf:.0f} TF/s)    "
        f"[bold bright_cyan]━━[/bold bright_cyan] Measured H200 SXM ({meas_bw_small:.2f}-{meas_bw_large:.2f} TB/s, {sust_tf:.0f} TF/s @ 700W)"
    )

    # Legend table
    lt = Table(box=box.SIMPLE, show_header=True, expand=True, padding=(0, 1))
    lt.add_column("ID", style="bold white", width=4)
    lt.add_column("WORKLOAD", style="cyan")
    lt.add_column("AI (F/B)", justify="right")
    lt.add_column("ACHIEVED", justify="right", style="bold")
    lt.add_column("PREDICTED", justify="right")
    lt.add_column("SOL %", justify="right")
    lt.add_column("BOTTLENECK", style="magenta")
    for m, label, res in legend_rows:
        ach = f"{res.achieved_tflops:,.0f} TF/s" if res.bottleneck == "TENSOR_COMPUTE" else f"{res.achieved_tb_s:.2f} TB/s"
        lt.add_row(
            f"[{m}]",
            label,
            f"{res.arithmetic_intensity:.1f}",
            ach,
            f"{res.predicted_us:,.1f} us",
            f"{res.sol_efficiency*100:.0f}%",
            res.bottleneck,
        )

    body = Group(
        Text(" TFLOP/s", style="dim"),
        *plot_lines,
        axis_x,
        labels_x,
        Text(""),
        key_line,
        lt,
    )
    return Panel(
        body,
        title=f"[bold bright_cyan]EMPIRICAL H200 SXM ROOFLINE ({dtype.upper()})  —  DATASHEET VS MEASURED SILICON[/bold bright_cyan]",
        border_style="cyan",
        box=box.ROUNDED,
        padding=(1, 2),
    )


def render_whatif_panel(
    title: str,
    base_label: str,
    base: SimResult,
    alt_label: str,
    alt: SimResult,
    fleet_gpus: int = 128,
    rate_per_gpu_hr: float = 4.54,
    utilization: float = 0.70,
) -> Panel:
    """Side-by-side counterfactual translating silicon delta into annualized fleet dollars."""
    speedup = base.predicted_us / max(alt.predicted_us, 1e-6)
    delta_pct = (speedup - 1.0) * 100.0
    annual_fleet_usd = fleet_gpus * rate_per_gpu_hr * 24.0 * 365.0
    # Effective compute value recovered (or lost if slower) at constant throughput demand
    eff_dollar_delta = annual_fleet_usd * utilization * (1.0 - (alt.predicted_us / max(base.predicted_us, 1e-6)))

    t = Table(box=box.SIMPLE, show_header=True, expand=True)
    t.add_column("METRIC", style="cyan")
    t.add_column(base_label, justify="right")
    t.add_column(alt_label, justify="right", style="bold white")
    t.add_column("DELTA", justify="right", style="bold")

    lat_color = "bright_green" if alt.predicted_us < base.predicted_us else "bright_red"
    t.add_row(
        "Latency (median)",
        f"{base.predicted_us:,.2f} us",
        f"{alt.predicted_us:,.2f} us",
        f"[{lat_color}]{alt.predicted_us - base.predicted_us:+,.2f} us ({delta_pct:+.1f}%)[/{lat_color}]",
    )
    t.add_row(
        "Throughput",
        f"{base.achieved_tflops:,.1f} TF/s | {base.achieved_tb_s:.2f} TB/s",
        f"{alt.achieved_tflops:,.1f} TF/s | {alt.achieved_tb_s:.2f} TB/s",
        f"[{lat_color}]{speedup:.2f}x[/{lat_color}]",
    )
    t.add_row(
        "SM Clock",
        f"{base.effective_clock_mhz:.0f} MHz",
        f"{alt.effective_clock_mhz:.0f} MHz",
        f"{alt.effective_clock_mhz - base.effective_clock_mhz:+.0f} MHz",
    )
    t.add_row(
        "Speed-of-Light Eff.",
        f"{base.sol_efficiency*100:.1f}%",
        f"{alt.sol_efficiency*100:.1f}%",
        f"{(alt.sol_efficiency - base.sol_efficiency)*100:+.1f} pp",
    )
    t.add_row("Primary Bottleneck", base.bottleneck, alt.bottleneck, "")

    dollar_color = "bold bright_green" if eff_dollar_delta >= 0 else "bold bright_red"
    verb = "RECOVERED" if eff_dollar_delta >= 0 else "HIDDEN TAX"
    summary = Text.from_markup(
        f"\nFleet Impact ({fleet_gpus}x GPUs @ ${rate_per_gpu_hr:.2f}/GPU-hr, {utilization*100:.0f}% duty):  "
        f"[{dollar_color}]{verb}: ${abs(eff_dollar_delta):,.0f} / year[/{dollar_color}]"
    )
    return Panel(
        Group(t, summary),
        title=f"[bold white]WHAT-IF COUNTERFACTUAL  —  {title}[/bold white]",
        border_style="bright_green" if delta_pct > 2 else "bright_red" if delta_pct < -2 else "yellow",
        box=box.ROUNDED,
        padding=(0, 2),
    )


def render_burn_timeline_panel(
    useful_pct: float,
    overhead_pct: float,
    waste_pct: float,
    after_waste_pct: float,
    observed_spend_usd: float,
    observed_avoidable_usd: float,
    fleet_gpus: int = 128,
    rate_per_gpu_hr: float = 4.54,
) -> Panel:
    """Horizontal stacked timeline bar showing where GPU dollars die & annualized fleet recovery."""
    bar_w = 64

    def _stacked_bar(g_pct: float, a_pct: float, r_pct: float) -> Text:
        tot = max(g_pct + a_pct + r_pct, 1e-6)
        gw = int(round((g_pct / tot) * bar_w))
        aw = int(round((a_pct / tot) * bar_w))
        rw = max(0, bar_w - gw - aw)
        txt = Text("  ")
        txt.append("█" * gw, style="bright_green")
        txt.append("█" * aw, style="yellow")
        txt.append("█" * rw, style="bright_red")
        return txt

    before_bar = _stacked_bar(useful_pct, overhead_pct, waste_pct)
    # After collapsing avoidable waste, total bar shrinks proportionally
    saved_frac = max(0.0, (waste_pct - after_waste_pct) / 100.0)
    after_w = max(8, int(round(bar_w * (1.0 - saved_frac))))
    tot_after = max(useful_pct + overhead_pct + after_waste_pct, 1e-6)
    ag = int(round((useful_pct / tot_after) * after_w))
    aa = int(round((overhead_pct / tot_after) * after_w))
    ar = max(0, after_w - ag - aa)
    after_bar = Text("  ")
    after_bar.append("█" * ag, style="bright_green")
    after_bar.append("█" * aa, style="yellow")
    after_bar.append("█" * ar, style="bright_red")
    after_bar.append("░" * (bar_w - after_w), style="dim bright_green")

    annual_fleet = fleet_gpus * rate_per_gpu_hr * 24.0 * 365.0
    annual_recovered = annual_fleet * saved_frac

    body = Group(
        Text.from_markup(
            f"[bold white]BEFORE  (Actual Fleet Telemetry)[/bold white]   "
            f"[bright_green]Useful {useful_pct:.1f}%[/bright_green]  |  "
            f"[yellow]Control/Setup {overhead_pct:.1f}%[/yellow]  |  "
            f"[bright_red]Cold Boots + Orphans + Idle {waste_pct:.1f}%[/bright_red]"
        ),
        before_bar,
        Text(""),
        Text.from_markup(
            f"[bold white]AFTER   (Cached Boot + Warm Reuse + Gate Stop)[/bold white]   "
            f"[bold bright_green]Saved {saved_frac*100:.1f}% of GPU spend[/bold bright_green]  "
            f"[dim](residual waste {after_waste_pct:.1f}%)[/dim]"
        ),
        after_bar,
        Text(""),
        Text.from_markup(
            f"  Observed Session Replay:   [bold]${observed_spend_usd:,.2f}[/bold] spent  ->  "
            f"[bold bright_green]${observed_avoidable_usd:,.2f} avoidable ({saved_frac*100:.1f}%)[/bold bright_green]\n"
            f"  Scaled to {fleet_gpus}x H200 Fleet:  "
            f"[dim](${annual_fleet/1e6:.2f}M/yr baseline @ ${rate_per_gpu_hr:.2f}/GPU-hr)[/dim]  ->  "
            f"[bold bright_green]${annual_recovered:,.0f} / year recovered[/bold bright_green]"
        ),
    )
    return Panel(
        body,
        title="[bold bright_cyan]FLEET BURN-RATE REPLAY  —  WHERE GPU DOLLARS ACTUALLY DIE[/bold bright_cyan]",
        border_style="cyan",
        box=box.HEAVY,
        padding=(1, 2),
    )


def render_abstention_panel(
    name_a: str,
    us_a: float,
    name_b: str,
    us_b: float,
    hw: H200Spec = H200_SXM,
) -> Panel:
    """Honest Abstention Detector: flags candidate pairs inside the 6% H200 hardware noise floor."""
    rel_diff = abs(us_a - us_b) / max(min(us_a, us_b), 1e-6)
    abstain = rel_diff < hw.abstention_threshold
    winner = name_a if us_a < us_b else name_b
    if abstain:
        verdict = (
            f"[bold yellow]ABSTAIN — WITHIN {hw.abstention_threshold*100:.0f}% H200 HARDWARE NOISE FLOOR[/bold yellow]\n"
            f"Predicted delta is only [bold]{rel_diff*100:.2f}%[/bold] ({name_a}: {us_a:.2f} us vs {name_b}: {us_b:.2f} us).\n"
            "Cross-container H200 variance (1.2-4.6%) and single-case spread (~5%) exceed this gap.\n"
            "[bold white]Action:[/bold white] Dispatch paired A/B benchmark to a single real H200 container."
        )
        border = "yellow"
    else:
        verdict = (
            f"[bold bright_green]CONFIDENT RANKING  —  {winner} WINS BY {rel_diff*100:.1f}%[/bold bright_green]\n"
            f"{name_a}: {us_a:.2f} us  vs  {name_b}: {us_b:.2f} us  (exceeds {hw.abstention_threshold*100:.0f}% noise floor).\n"
            "[bold white]Action:[/bold white] Safe to prune slower candidate offline without renting an H200."
        )
        border = "bright_green"
    return Panel(
        verdict,
        title="[bold white]CALIBRATED CONFIDENCE & ABSTENTION GATE[/bold white]",
        border_style=border,
        box=box.ROUNDED,
        padding=(0, 2),
    )
