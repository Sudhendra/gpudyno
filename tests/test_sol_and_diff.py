"""Tests for Speed-of-Light (SOL) headroom engine, gpudyno diff, and CI PR gate."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from gpudyno.cli import app
from gpudyno.diff import PR_COMMENT_MARKER, GatePolicy, diff_files, render_pr_markdown
from gpudyno.sol import sol_headroom_file
from gpudyno.tracer import torch_available

runner = CliRunner()


def test_sol_headroom_fused_vs_unfused_and_cli():
    if not torch_available():
        return
    fused = sol_headroom_file("examples/sample_transformer_block.py")
    unfused = sol_headroom_file("examples/sample_unfused_block.py")

    assert fused.status == "OK"
    assert unfused.status == "OK"
    assert 0.0 < fused.overall_sol_pct <= 100.0
    assert unfused.fusion_recoverable_us > fused.fusion_recoverable_us
    assert unfused.fusion_recoverable_us > 50.0
    assert unfused.optimization_priority == "HIGH"
    assert "fusion" in unfused.agent_guidance.lower()

    # Very tight stop threshold should flip stop_optimizing to True when fusion savings are low
    low_thresh = sol_headroom_file("examples/sample_transformer_block.py", stop_threshold_pct=50.0)
    assert low_thresh.stop_optimizing is True
    assert low_thresh.optimization_priority == "STOP"

    # CLI json + human output
    r_json = runner.invoke(app, ["sol", "examples/sample_transformer_block.py", "--json"])
    assert r_json.exit_code == 0
    payload = json.loads(r_json.stdout)
    assert payload["overall_sol_pct"] > 0
    assert "agent_guidance" in payload

    r_human = runner.invoke(app, ["sol", "examples/sample_unfused_block.py"])
    assert r_human.exit_code == 0
    assert "priority=" in r_human.stdout


def test_sol_headroom_crash_returns_stop():
    if not torch_available():
        return
    rep = sol_headroom_file("examples/sample_buggy_block.py")
    assert rep.status == "CRASH_DETECTED"
    assert rep.stop_optimizing is True
    assert rep.optimization_priority == "STOP"
    r = runner.invoke(app, ["sol", "examples/sample_buggy_block.py", "--json"])
    assert r.exit_code == 1


def test_diff_regression_speedup_noise_abstention_and_ci_gate(tmp_path: Path):
    if not torch_available():
        return

    # 1. Fused -> Unfused is a >10% regression AND adds unfused chains
    gate = GatePolicy(max_latency_regression_pct=6.0, fail_on_oom=True, fail_on_new_fusion_chains=True)
    rep_reg = diff_files(
        "examples/sample_transformer_block.py",
        "examples/sample_unfused_block.py",
        gate_policy=gate,
    )
    assert rep_reg.delta_pct > 8.0
    assert rep_reg.delta_us > 0
    assert rep_reg.fusion_chains_after > rep_reg.fusion_chains_before
    assert rep_reg.gate_passed is False
    assert rep_reg.exit_code == 1
    assert len(rep_reg.failure_reasons) >= 2
    assert rep_reg.monthly_fleet_delta_usd > 0

    md = render_pr_markdown(rep_reg)
    assert PR_COMMENT_MARKER in md
    assert "FAIL" in md
    assert "Gate Failure Reasons" in md

    # 2. Unfused -> Fused is a speedup, passes gate cleanly
    rep_imp = diff_files(
        "examples/sample_unfused_block.py",
        "examples/sample_transformer_block.py",
        gate_policy=gate,
    )
    assert rep_imp.delta_pct < -7.0
    assert rep_imp.speedup > 1.08
    assert rep_imp.gate_passed is True
    assert rep_imp.exit_code == 0
    assert rep_imp.monthly_fleet_delta_usd < 0

    # 3. Same file vs itself sits inside 6% H200 noise floor -> ABSTAIN, gate PASS
    rep_same = diff_files(
        "examples/sample_transformer_block.py",
        "examples/sample_transformer_block.py",
        gate_policy=gate,
    )
    assert rep_same.within_noise_floor is True
    assert rep_same.verdict == "ABSTAIN"
    assert rep_same.gate_passed is True
    assert rep_same.exit_code == 0

    # 4. Buggy candidate -> CRASH_DETECTED with exit_code == 2
    rep_crash = diff_files(
        "examples/sample_transformer_block.py",
        "examples/sample_buggy_block.py",
        gate_policy=gate,
    )
    assert rep_crash.verdict == "CRASH_DETECTED"
    assert rep_crash.gate_passed is False
    assert rep_crash.exit_code == 2

    # 5. CLI combined --json + --comment-out (exact GitHub Action invocation pattern)
    comment_file = tmp_path / "pr_comment.md"
    r_cli = runner.invoke(
        app,
        [
            "diff",
            "examples/sample_transformer_block.py",
            "examples/sample_unfused_block.py",
            "--max-latency-regression",
            "6.0",
            "--fail-on-new-fusion-chains",
            "--comment-out",
            str(comment_file),
            "--json",
        ],
    )
    assert r_cli.exit_code == 1
    parsed = json.loads(r_cli.stdout)
    assert parsed["gate"]["passed"] is False
    assert comment_file.exists()
    assert PR_COMMENT_MARKER in comment_file.read_text()


def test_diff_oom_regression_gate(tmp_path: Path):
    if not torch_available():
        return
    small = tmp_path / "small.py"
    small.write_text(
        "import torch, torch.nn as nn\n"
        "class Model(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.fc = nn.Linear(1024, 1024, bias=False)\n"
        "    def forward(self, x):\n"
        "        return self.fc(x)\n"
        "def get_inputs(): return [torch.randn(8, 128, 1024, dtype=torch.bfloat16)]\n"
    )
    huge = tmp_path / "huge.py"
    huge.write_text(
        "import torch, torch.nn as nn\n"
        "class Model(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.fc = nn.Linear(32768, 32768, bias=False)\n"
        "        self.fc2 = nn.Linear(32768, 32768, bias=False)\n"
        "    def forward(self, x):\n"
        "        return self.fc2(self.fc(x))\n"
        "def get_inputs(): return [torch.randn(512, 2048, 32768, dtype=torch.bfloat16)]\n"
    )
    rep = diff_files(small, huge, gate_policy=GatePolicy(fail_on_oom=True, max_vram_gb=132.0))
    assert rep.after.fits_h200 is False
    assert rep.oom_regression is True
    assert rep.verdict == "OOM_REGRESSION"
    assert rep.gate_passed is False
    assert rep.exit_code == 1
