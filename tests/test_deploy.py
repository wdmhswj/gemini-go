from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import deploy  # noqa: E402


def _args(base: list[str], ws: Path, state: Path, cfg: Path, gdir: Path | None = None) -> list[str]:
    cmd = base + ["--workspace", str(ws), "--state-root", str(state), "--config-path", str(cfg)]
    if gdir is not None:
        cmd += ["--global-plugins-dir", str(gdir)]
    return cmd


def test_deploy_workspace_plugin_lifecycle(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    state = tmp_path / "state"
    cfg = tmp_path / "gemini-go" / "config.json"

    assert deploy.main(_args(["install", "--compact"], ws, state, cfg)) == 0
    # Idempotent reinstall
    assert deploy.main(_args(["install", "--compact"], ws, state, cfg)) == 0
    assert deploy.main(_args(["check"], ws, state, cfg)) == 0

    pdir = ws / ".agents" / "plugins" / "gemini-go"
    pj = json.loads((pdir / "plugin.json").read_text(encoding="utf-8"))
    assert set(pj).issubset(deploy.ALLOWED_PLUGIN_KEYS)
    mc = json.loads((pdir / "mcp_config.json").read_text(encoding="utf-8"))
    assert mc["mcpServers"]["gemini-go"]["env"]["GEMINI_GO_COMPACT"] == "1"
    cfg_data = json.loads(cfg.read_text(encoding="utf-8"))
    assert "api_key" not in cfg_data

    # Uninstall removes everything cleanly
    assert deploy.main(_args(["uninstall"], ws, state, cfg)) == 0
    assert not pdir.exists()
    assert not cfg.exists()


def test_deploy_global_plugin_and_standalone(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    state = tmp_path / "state"
    cfg = tmp_path / "cfg" / "config.json"
    gdir = tmp_path / "global_plugins"

    # Global plugin scope
    assert deploy.main(_args(["install", "--scope", "global"], ws, state, cfg, gdir)) == 0
    assert (gdir / "gemini-go" / "plugin.json").is_file()
    assert deploy.main(_args(["check", "--scope", "global"], ws, state, cfg, gdir)) == 0
    assert deploy.main(_args(["uninstall", "--scope", "global"], ws, state, cfg, gdir)) == 0
    assert not (gdir / "gemini-go").exists()

    # Standalone mode preserves user text in GEMINI.md and rejects conflicts
    (ws / "GEMINI.md").write_text("# User Rules\nKeep me.\n", encoding="utf-8")
    assert deploy.main(_args(["install", "--mode", "standalone"], ws, state, cfg)) == 0
    assert deploy.main(_args(["check", "--mode", "standalone"], ws, state, cfg)) == 0
    assert "Keep me." in (ws / "GEMINI.md").read_text(encoding="utf-8")
    assert deploy.main(_args(["uninstall", "--mode", "standalone"], ws, state, cfg)) == 0
    assert (ws / "GEMINI.md").read_text(encoding="utf-8") == "# User Rules\nKeep me.\n"


def test_deploy_conflict_and_modified_preservation(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    state = tmp_path / "state"
    cfg = tmp_path / "cfg" / "config.json"

    # Pre-existing conflicting mcp_config.json
    mcp_file = ws / ".agents" / "mcp_config.json"
    mcp_file.parent.mkdir(parents=True)
    mcp_file.write_text('{"mcpServers":{"gemini-go":{"command":"other"}}}', encoding="utf-8")
    assert deploy.main(_args(["install", "--mode", "standalone"], ws, state, cfg)) == 1

    # Plugin install + user edit -> uninstall keeps edited file
    assert deploy.main(_args(["install"], ws, state, cfg)) == 0
    rules = ws / ".agents" / "plugins" / "gemini-go" / "rules" / "AGENTS.md"
    rules.write_text("user customized\n", encoding="utf-8")
    # Reinstall detects drift
    assert deploy.main(_args(["install"], ws, state, cfg)) == 1
    assert deploy.main(_args(["uninstall"], ws, state, cfg)) == 0
    assert rules.is_file() and rules.read_text(encoding="utf-8") == "user customized\n"
