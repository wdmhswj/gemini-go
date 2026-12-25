from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import pytest

from gemini_go_mcp.config import Config, resolve_api_key
from gemini_go_mcp.models import OPENCODE_GO_BASE_URL, resolve_model


def test_resolve_model_profiles_and_direct_ids():
    assert resolve_model("deepseek-flash").provider_model == "deepseek-v4.1-flash"
    assert resolve_model("flash").provider_model == "deepseek-v4.1-flash"
    assert resolve_model("pro").provider_model == "deepseek-v4-pro"
    assert resolve_model("glm").provider_model == "glm-5.3"
    assert resolve_model("glm-5.4").provider_model == "glm-5.4"
    assert resolve_model("kimi").provider_model == "kimi-k3.2-flash"
    assert resolve_model("minimax").provider_model == "minimax-m4"
    assert resolve_model("default").provider_model == "deepseek-v4.1-flash"
    assert resolve_model("deepseek/deepseek-v4.1-flash-1214").provider_model == "deepseek/deepseek-v4.1-flash-1214"
    assert resolve_model("qwen3-coder").provider_model == "qwen3-coder"


def test_resolve_model_rejects_disallowed_or_unknown():
    with pytest.raises(ValueError, match="allowed OpenCode Go prefixes"):
        resolve_model("gpt-99-unknown")

    with pytest.raises(ValueError, match="unknown model"):
        resolve_model("deepseek-custom-x", allow_direct_model_ids=False)

    with pytest.raises(ValueError, match="invalid characters"):
        resolve_model("deepseek model with spaces")


def test_config_load_and_validation(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "base_url": OPENCODE_GO_BASE_URL,
                "default_model": "glm",
                "context_window": 500_000,
                "max_output_tokens": 32_768,
                "max_turns": 20,
                "models": {"my-fast": "glm-5.3-flash"},
            }
        ),
        encoding="utf-8",
    )
    env = {
        "GEMINI_GO_CONFIG_PATH": str(cfg_file),
        "GEMINI_GO_WORKSPACE": str(ws),
        "OPENCODE_GO_API_KEY": "sk-test-opencode",
    }
    with mock.patch.dict(os.environ, env, clear=False):
        cfg = Config.load(require_api_key=True)
    assert cfg.default_model == "glm"
    assert cfg.context_window == 500_000
    assert cfg.max_output_tokens == 32_768
    assert cfg.max_turns == 20
    assert cfg.models["my-fast"] == "glm-5.3-flash"
    assert cfg.api_key == "sk-test-opencode"


def test_config_rejects_duplicate_unknown_and_bad_ranges(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg_file = tmp_path / "config.json"

    for bad_text in [
        '{"max_turns": 1, "max_turns": 2}',
        '{"unknown_key": true}',
        '{"context_window": 2000000}',
        '{"max_output_tokens": 999999}',
        '{"max_output_tokens": true}',
    ]:
        cfg_file.write_text(bad_text, encoding="utf-8")
        with mock.patch.dict(
            os.environ,
            {"GEMINI_GO_CONFIG_PATH": str(cfg_file), "GEMINI_GO_WORKSPACE": str(ws)},
            clear=False,
        ):
            with pytest.raises(RuntimeError):
                Config.load(require_api_key=False)


def test_windows_rejects_api_key_in_config(tmp_path: Path):
    if os.name != "nt":
        pytest.skip("Windows-specific guard")
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text('{"api_key": "sk-should-fail"}', encoding="utf-8")
    with mock.patch.dict(
        os.environ,
        {"GEMINI_GO_CONFIG_PATH": str(cfg_file), "GEMINI_GO_WORKSPACE": str(ws)},
        clear=False,
    ):
        with pytest.raises(RuntimeError, match="Windows config files cannot store API keys"):
            Config.load(require_api_key=False)


def test_credential_isolation():
    with mock.patch.dict(
        os.environ,
        {"OPENCODE_GO_API_KEY": "sk-go-secret", "OPENAI_API_KEY": "", "GEMINI_GO_TEST_API_KEY": ""},
        clear=False,
    ):
        # Never forward OPENCODE_GO_API_KEY to loopback or non-opencode hosts.
        assert resolve_api_key("http://127.0.0.1:9999/openai/v1") == "local-no-auth"
        assert resolve_api_key(OPENCODE_GO_BASE_URL) == "sk-go-secret"
        with pytest.raises(RuntimeError, match="API key not set"):
            resolve_api_key("https://example.com/v1")


def test_windows_user_env_fallback_scoped_to_opencode():
    with (
        mock.patch.dict(
            os.environ,
            {"OPENCODE_GO_API_KEY": "", "OPENCODE_API_KEY": "", "OPENAI_API_KEY": "", "GEMINI_GO_TEST_API_KEY": ""},
            clear=False,
        ),
        mock.patch("gemini_go_mcp.config._read_windows_user_env", return_value="sk-user-reg") as reg_mock,
    ):
        assert resolve_api_key(OPENCODE_GO_BASE_URL) == "sk-user-reg"
        assert reg_mock.called
        reg_mock.reset_mock()
        assert resolve_api_key("http://127.0.0.1:9999/openai/v1") == "local-no-auth"
        assert not reg_mock.called
        with pytest.raises(RuntimeError, match="API key not set"):
            resolve_api_key("https://example.com/v1")
        assert not reg_mock.called
