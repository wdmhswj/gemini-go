"""OpenCode Go model profiles and resolution rules."""
from __future__ import annotations

import re
from dataclasses import dataclass

OPENCODE_GO_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
OPENCODE_GO_MODELS_URL = "https://opencode.ai/inference/go/v1/models"

DEFAULT_MODEL_PROFILE = "deepseek-flash"

DEFAULT_MODEL_PROFILES: dict[str, str] = {
    "deepseek-flash": "deepseek-v4.1-flash",
    "flash": "deepseek-v4.1-flash",
    "deepseek-pro": "deepseek-v4-pro",
    "pro": "deepseek-v4-pro",
    "deepseek-fast": "deepseek-v4.1-flash-fast",
    "glm": "glm-5.3",
    "glm-flash": "glm-5.3-flash",
    "glm-5.4": "glm-5.4",
    "kimi": "kimi-k3.2-flash",
    "minimax": "minimax-m4",
    "minimax-flash": "minimax-m3.1-flash",
}

DEFAULT_ALLOWED_PREFIXES: tuple[str, ...] = (
    "deepseek",
    "glm",
    "kimi",
    "minimax",
    "qwen",
)

_MODEL_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")


@dataclass(frozen=True)
class ResolvedModel:
    requested: str
    profile: str
    provider_model: str


def validate_model_id(value: object, label: str = "model") -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if value != value.strip() or not _MODEL_ID_PATTERN.match(value):
        raise ValueError(f"{label} contains invalid characters: {value!r}")
    return value


def _matches_prefix(model_id: str, prefixes: tuple[str, ...]) -> bool:
    if not prefixes:
        return True
    lower = model_id.lower()
    tail = lower.rsplit("/", 1)[-1]
    for raw in prefixes:
        p = raw.lower()
        if lower.startswith(p) or tail.startswith(p):
            return True
    return False


def resolve_model(
    requested: str,
    *,
    default_model: str = DEFAULT_MODEL_PROFILE,
    profiles: dict[str, str] | None = None,
    allow_direct_model_ids: bool = True,
    allowed_prefixes: tuple[str, ...] = DEFAULT_ALLOWED_PREFIXES,
) -> ResolvedModel:
    """Resolve a profile alias or allowlisted OpenCode Go model ID."""
    mapping = profiles if profiles is not None else DEFAULT_MODEL_PROFILES
    raw = (requested or "").strip()
    if not raw or raw == "default":
        target = default_model.strip()
        if target in mapping:
            return ResolvedModel(
                requested=requested or "default",
                profile=target,
                provider_model=mapping[target],
            )
        return resolve_model(
            target,
            default_model=DEFAULT_MODEL_PROFILE,
            profiles=mapping,
            allow_direct_model_ids=allow_direct_model_ids,
            allowed_prefixes=allowed_prefixes,
        )

    if raw in mapping:
        return ResolvedModel(
            requested=raw,
            profile=raw,
            provider_model=mapping[raw],
        )

    for profile_name, provider_id in mapping.items():
        if raw == provider_id:
            return ResolvedModel(
                requested=raw,
                profile=profile_name,
                provider_model=provider_id,
            )

    if allow_direct_model_ids:
        candidate = validate_model_id(raw, "model")
        if _matches_prefix(candidate, allowed_prefixes):
            return ResolvedModel(
                requested=raw,
                profile=candidate,
                provider_model=candidate,
            )
        allowed_str = ", ".join(allowed_prefixes)
        raise ValueError(
            f"model {raw!r} does not match allowed OpenCode Go prefixes ({allowed_str})"
        )

    available = ", ".join(sorted(mapping))
    raise ValueError(f"unknown model {raw!r}; available profiles: {available}")
