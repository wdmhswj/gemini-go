"""Strict configuration loader for gemini-go MCP server."""
from __future__ import annotations

import json
import os
import stat
import sys
import sysconfig
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from .models import (
    DEFAULT_ALLOWED_PREFIXES,
    DEFAULT_MODEL_PROFILE,
    DEFAULT_MODEL_PROFILES,
    OPENCODE_GO_BASE_URL,
    validate_model_id,
)
from .safety import is_unsafe_workspace_root

DEFAULT_CONFIG_PATH = Path.home() / ".gemini-go" / "config.json"
DEFAULT_STATE_DIR = Path.home() / ".gemini-go"
MAX_CONFIG_BYTES = 1024 * 1024

DEFAULT_CONTEXT_WINDOW = 1_000_000
MAX_CONTEXT_WINDOW = 1_000_000
DEFAULT_MAX_OUTPUT_TOKENS = 65_536
MAX_OUTPUT_TOKENS = 384_000
DEFAULT_MAX_TURNS = 50
MAX_TURNS = 100
DEFAULT_MAX_RUN_SECONDS = 1800
MAX_RUN_SECONDS = 48 * 60 * 60

DEFAULT_ALLOWED_TOOLS: tuple[str, ...] = (
    "Read",
    "Write",
    "Edit",
    "Glob",
    "Grep",
    "NotebookEdit",
)
MUTATION_TOOLS: frozenset[str] = frozenset({"Write", "Edit", "NotebookEdit"})
REASONING_EFFORT_OPTIONS: frozenset[str] = frozenset(
    {"provider-default", "none", "low", "high", "max"}
)

CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "base_url",
        "default_model",
        "models",
        "allow_direct_model_ids",
        "allowed_model_prefixes",
        "reasoning_effort",
        "context_window",
        "max_output_tokens",
        "max_turns",
        "max_run_seconds",
        "workspace",
        "allowed_tools",
        "api_key",
    }
)


class _DuplicateKeyError(ValueError):
    pass


def _strict_pairs_hook(pairs: list[tuple[str, object]]) -> dict:
    obj: dict = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateKeyError(f"duplicate key: {key}")
        obj[key] = value
    return obj


def config_path() -> Path:
    override = os.getenv("GEMINI_GO_CONFIG_PATH")
    if override:
        return Path(override).expanduser()
    return DEFAULT_CONFIG_PATH


def state_dir() -> Path:
    override = os.getenv("GEMINI_GO_STATE_DIR")
    if override:
        return Path(override).expanduser()
    return DEFAULT_STATE_DIR


def _read_config_data(path: Path) -> dict:
    if not path.exists():
        return {}
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"Config must be a regular file: {path}")
    if os.name == "posix":
        st = path.stat()
        if st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) & 0o077:
            raise RuntimeError(
                f"Config file must be owned by current user with mode 0600: {path}"
            )
    raw = path.read_bytes()
    if len(raw) > MAX_CONFIG_BYTES:
        raise RuntimeError(f"Config exceeds {MAX_CONFIG_BYTES} bytes: {path}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"Config must be valid UTF-8: {path}") from exc
    try:
        data = json.loads(text, object_pairs_hook=_strict_pairs_hook)
    except _DuplicateKeyError as exc:
        raise RuntimeError(f"Duplicate key in config {path}: {exc}") from None
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Invalid JSON in config {path} (line {exc.lineno}, col {exc.colno}): {exc.msg}"
        ) from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"Config root must be a JSON object: {path}")
    unknown = sorted(set(data) - CONFIG_KEYS)
    if unknown:
        raise RuntimeError(f"Unsupported key(s) in config {path}: {', '.join(unknown)}")
    return data


def _validate_int_range(value: object, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"{name} must be an integer")
    if not lo <= value <= hi:
        raise RuntimeError(f"{name} must be between {lo} and {hi}")
    return value


def validate_base_url(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError("base_url must be a non-empty string")
    if value != value.strip() or any(ord(c) < 32 for c in value):
        raise RuntimeError("base_url must not contain whitespace or control chars")
    parsed = urlsplit(value)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise RuntimeError("base_url must use http or https")
    if not parsed.hostname:
        raise RuntimeError("base_url must include a host")
    if parsed.username is not None or parsed.password is not None:
        raise RuntimeError("base_url must not include embedded credentials")
    if parsed.query or parsed.fragment:
        raise RuntimeError("base_url must not include query or fragment")
    return value.rstrip("/")


def is_loopback_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
    except ValueError:
        return False
    return parsed.scheme.lower() in {"http", "https"} and host in {
        "localhost",
        "127.0.0.1",
        "::1",
    }


def is_opencode_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
    except ValueError:
        return False
    return parsed.scheme.lower() == "https" and (
        host == "opencode.ai" or host.endswith(".opencode.ai")
    )


def _validate_credential_storage(data: dict, path: Path) -> str:
    raw = data.get("api_key", "")
    if not isinstance(raw, str):
        raise RuntimeError("api_key in config must be a string")
    cleaned = raw.strip()
    if os.name == "nt" and cleaned:
        raise RuntimeError(
            f"Windows config files cannot store API keys safely; remove 'api_key' from "
            f"{path} and pass OPENCODE_GO_API_KEY via the environment."
        )
    return cleaned


def _read_windows_user_env(name: str) -> str:
    """Read a Windows HKCU\\Environment value without modifying the environment."""
    if os.name != "nt":
        return ""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
            value, _reg_type = winreg.QueryValueEx(key, name)
    except OSError:
        return ""
    return value.strip() if isinstance(value, str) else ""


def resolve_api_key(
    base_url: str,
    configured_key: str = "",
    *,
    require: bool = True,
) -> str:
    """Resolve an endpoint-scoped API key without leaking credentials across hosts."""
    if is_loopback_url(base_url):
        # Never forward OPENCODE_GO_API_KEY to a loopback test server.
        local = (
            os.getenv("GEMINI_GO_TEST_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or ""
        ).strip()
        return local or "local-no-auth"

    if is_opencode_url(base_url):
        key = (
            os.getenv("OPENCODE_GO_API_KEY")
            or os.getenv("OPENCODE_API_KEY")
            or _read_windows_user_env("OPENCODE_GO_API_KEY")
            or _read_windows_user_env("OPENCODE_API_KEY")
            or configured_key
            or ""
        ).strip()
        if not key and require:
            raise RuntimeError(
                "OPENCODE_GO_API_KEY is not set. Export OPENCODE_GO_API_KEY before running."
            )
        return key

    key = (os.getenv("OPENAI_API_KEY") or configured_key or "").strip()
    if not key and require:
        raise RuntimeError(
            f"API key not set for endpoint {base_url}. Export OPENAI_API_KEY."
        )
    return key


def _load_models(data: dict) -> dict[str, str]:
    merged = dict(DEFAULT_MODEL_PROFILES)
    custom = data.get("models")
    if custom is None:
        return merged
    if not isinstance(custom, dict):
        raise RuntimeError("models must be a JSON object mapping profile -> model ID")
    for k, v in custom.items():
        if not isinstance(k, str) or not k.strip():
            raise RuntimeError("model profile name must be a non-empty string")
        try:
            merged[k.strip()] = validate_model_id(v, f"models.{k}")
        except ValueError as exc:
            raise RuntimeError(str(exc)) from None
    return merged


def _load_prefixes(data: dict) -> tuple[str, ...]:
    raw = data.get("allowed_model_prefixes")
    if raw is None:
        return DEFAULT_ALLOWED_PREFIXES
    if not isinstance(raw, list) or not all(
        isinstance(item, str) and item.strip() for item in raw
    ):
        raise RuntimeError("allowed_model_prefixes must be a list of non-empty strings")
    return tuple(item.strip() for item in raw)


def _load_allowed_tools(data: dict) -> tuple[str, ...]:
    raw = data.get("allowed_tools")
    if raw is None:
        return DEFAULT_ALLOWED_TOOLS
    if not isinstance(raw, list) or not all(isinstance(t, str) for t in raw):
        raise RuntimeError("allowed_tools must be a list of tool names")
    unknown = sorted(set(raw) - set(DEFAULT_ALLOWED_TOOLS))
    if unknown:
        raise RuntimeError(f"Unknown allowed_tools: {', '.join(unknown)}")
    if len(raw) != len(set(raw)):
        raise RuntimeError("allowed_tools must not contain duplicates")
    return tuple(raw)


def _load_workspace(data: dict, override: Path | None) -> Path:
    if override is not None:
        candidate = override.expanduser().resolve()
    elif os.getenv("GEMINI_GO_WORKSPACE"):
        raw = os.environ["GEMINI_GO_WORKSPACE"].strip()
        if not raw:
            raise RuntimeError("GEMINI_GO_WORKSPACE must not be empty")
        candidate = Path(raw).expanduser().resolve()
    elif "workspace" in data:
        raw = data["workspace"]
        if not isinstance(raw, str) or not raw.strip():
            raise RuntimeError("workspace must be a non-empty path string")
        candidate = Path(raw).expanduser().resolve()
    else:
        candidate = Path.cwd().resolve()

    if not candidate.exists() or not candidate.is_dir():
        raise RuntimeError(f"Workspace directory does not exist: {candidate}")
    if is_unsafe_workspace_root(candidate):
        raise RuntimeError(f"Unsafe workspace root rejected: {candidate}")
    return candidate


def runtime_paths() -> tuple[Path, ...]:
    """Return trusted runtime paths that delegated writes must not touch."""
    candidates: list[Path] = [
        Path(sys.executable),
        Path(sys.prefix),
        Path(__file__).resolve().parents[1],
    ]
    paths = sysconfig.get_paths()
    for key in ("purelib", "platlib"):
        if key in paths:
            candidates.append(Path(paths[key]))
    resolved: list[Path] = []
    for item in candidates:
        try:
            r = item.resolve()
        except OSError:
            continue
        if r not in resolved:
            resolved.append(r)
    return tuple(resolved)


def _is_within(child: Path, parent: Path) -> bool:
    c = os.path.normcase(str(child.resolve()))
    p = os.path.normcase(str(parent.resolve()))
    try:
        Path(c).relative_to(Path(p))
        return True
    except ValueError:
        return False


def runtime_inside_workspace(workspace: Path, roots: tuple[Path, ...] | None = None) -> bool:
    checked = roots if roots is not None else runtime_paths()
    return any(_is_within(path, workspace) for path in checked)


@dataclass(repr=False)
class Config:
    base_url: str = OPENCODE_GO_BASE_URL
    api_key: str = ""
    workspace: Path = field(default_factory=lambda: Path.cwd().resolve())
    default_model: str = DEFAULT_MODEL_PROFILE
    models: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MODEL_PROFILES))
    allow_direct_model_ids: bool = True
    allowed_model_prefixes: tuple[str, ...] = DEFAULT_ALLOWED_PREFIXES
    reasoning_effort: str = "provider-default"
    context_window: int = DEFAULT_CONTEXT_WINDOW
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    max_turns: int = DEFAULT_MAX_TURNS
    max_run_seconds: int = DEFAULT_MAX_RUN_SECONDS
    allowed_tools: tuple[str, ...] = DEFAULT_ALLOWED_TOOLS
    runtime_roots: tuple[Path, ...] = field(default_factory=runtime_paths)

    def __post_init__(self) -> None:
        self.base_url = validate_base_url(self.base_url)
        if not isinstance(self.default_model, str) or not self.default_model.strip():
            raise RuntimeError("default_model must be a non-empty string")
        if self.reasoning_effort not in REASONING_EFFORT_OPTIONS:
            opts = ", ".join(sorted(REASONING_EFFORT_OPTIONS))
            raise RuntimeError(f"reasoning_effort must be one of: {opts}")
        self.context_window = _validate_int_range(
            self.context_window, "context_window", 1, MAX_CONTEXT_WINDOW
        )
        self.max_output_tokens = _validate_int_range(
            self.max_output_tokens, "max_output_tokens", 1, MAX_OUTPUT_TOKENS
        )
        self.max_turns = _validate_int_range(self.max_turns, "max_turns", 1, MAX_TURNS)
        self.max_run_seconds = _validate_int_range(
            self.max_run_seconds, "max_run_seconds", 1, MAX_RUN_SECONDS
        )
        if not isinstance(self.allow_direct_model_ids, bool):
            raise RuntimeError("allow_direct_model_ids must be a boolean")
        if is_unsafe_workspace_root(self.workspace):
            raise RuntimeError(f"Unsafe workspace root rejected: {self.workspace}")

    def ensure_mutation_boundary(self) -> None:
        if os.getenv("GEMINI_GO_ALLOW_IN_WORKSPACE_RUNTIME") == "1":
            return
        if runtime_inside_workspace(self.workspace, self.runtime_roots):
            raise RuntimeError(
                "Mutation tools require the gemini-go runtime to live outside "
                "the delegated workspace."
            )

    @classmethod
    def load(
        cls,
        *,
        require_api_key: bool = True,
        workspace_override: Path | None = None,
    ) -> "Config":
        path = config_path()
        data = _read_config_data(path)
        configured_key = _validate_credential_storage(data, path)
        base_url = validate_base_url(data.get("base_url", OPENCODE_GO_BASE_URL))
        api_key = resolve_api_key(base_url, configured_key, require=require_api_key)
        workspace = _load_workspace(data, workspace_override)
        return cls(
            base_url=base_url,
            api_key=api_key,
            workspace=workspace,
            default_model=data.get("default_model", DEFAULT_MODEL_PROFILE),
            models=_load_models(data),
            allow_direct_model_ids=data.get("allow_direct_model_ids", True),
            allowed_model_prefixes=_load_prefixes(data),
            reasoning_effort=data.get("reasoning_effort", "provider-default"),
            context_window=data.get("context_window", DEFAULT_CONTEXT_WINDOW),
            max_output_tokens=data.get("max_output_tokens", DEFAULT_MAX_OUTPUT_TOKENS),
            max_turns=data.get("max_turns", DEFAULT_MAX_TURNS),
            max_run_seconds=data.get("max_run_seconds", DEFAULT_MAX_RUN_SECONDS),
            allowed_tools=_load_allowed_tools(data),
        )
