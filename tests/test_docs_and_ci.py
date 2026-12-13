"""Validation tests ensuring Scalar Docs, OpenAPI 3.1 spec, and GitHub Actions stay in sync with code."""

from __future__ import annotations

import json
import re
from pathlib import Path

from gpudyno.api_server import POST_ROUTES, dispatch_http_request


def test_scalar_config_and_guides_exist_and_clean():
    docs_dir = Path("docs")
    cfg_path = docs_dir / "scalar.config.json"
    assert cfg_path.exists()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["subdomain"] == "gpudyno"
    assert len(cfg["guides"]) >= 1
    assert len(cfg["references"]) >= 1

    sidebar = cfg["guides"][0]["sidebar"]
    assert len(sidebar) >= 7
    for entry in sidebar:
        fp = docs_dir / entry["path"]
        assert fp.exists(), f"Missing guide: {fp}"
        txt = fp.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {fp}"
        assert len(txt.strip()) > 200

    for ref in cfg["references"]:
        src = docs_dir / ref["path"]
        assert src.exists(), f"Missing OpenAPI source: {src}"

    assert (docs_dir / "index.html").exists()
    assert "\u2014" not in Path("README.md").read_text(encoding="utf-8")


def test_openapi_paths_match_live_api_server():
    spec_text = Path("docs/openapi.yaml").read_text(encoding="utf-8")
    assert "openapi: 3.1.0" in spec_text
    assert "\u2014" not in spec_text

    # Every POST route in api_server.py must be documented in docs/openapi.yaml
    for route in POST_ROUTES:
        assert f"  {route}:" in spec_text, f"API route {route} missing from docs/openapi.yaml"

    # Every GET route documented must respond 200
    for get_route in ("/health", "/v1/hardware", "/v1/models", "/v1/packs"):
        assert f"  {get_route}:" in spec_text
        code, _ = dispatch_http_request("GET", get_route)
        assert code == 200

    # Parse YAML cleanly if PyYAML is available
    try:
        import yaml  # type: ignore

        parsed = yaml.safe_load(spec_text)
        assert parsed["openapi"] == "3.1.0"
        assert len(parsed["paths"]) == len(POST_ROUTES) + 4
    except ImportError:
        pass


def test_github_actions_files_exist_and_parse():
    files = [
        Path("action.yml"),
        Path(".github/actions/gpudyno-gate/action.yml"),
        Path(".github/workflows/gpudyno-pr-gate.yml"),
        Path(".github/workflows/ci.yml"),
        Path(".github/workflows/release.yml"),
    ]
    for fp in files:
        assert fp.exists(), f"Missing CI file: {fp}"
        txt = fp.read_text(encoding="utf-8")
        assert len(txt.strip()) > 100
        try:
            import yaml  # type: ignore

            parsed = yaml.safe_load(txt)
            assert isinstance(parsed, dict)
        except ImportError:
            pass
    gate_txt = files[0].read_text(encoding="utf-8")
    assert "<!-- gpudyno-pr-gate -->" in gate_txt
    assert "--comment-out" in gate_txt

    for web_file in (Path("web/index.html"), Path("web/app.js")):
        assert "\u2014" not in web_file.read_text(encoding="utf-8"), f"Em dash found in {web_file}"
