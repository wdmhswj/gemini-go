"""Workspace confinement, glob matching, atomic writes, and secret redaction."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

BUILTIN_DENY_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "**/.env",
    "**/.env.*",
    "*.pem",
    "*.key",
    "**/*.pem",
    "**/*.key",
    ".git/config",
    ".git/hooks/**",
    "**/.git/config",
    "**/.git/hooks/**",
    "id_rsa*",
    "**/id_rsa*",
    "id_ed25519*",
    "**/id_ed25519*",
    ".ssh/**",
    "**/.ssh/**",
    ".gemini/**",
    "**/.gemini/**",
    ".gemini-go/**",
    "**/.gemini-go/**",
    ".deepseek-mcp/**",
    "**/.deepseek-mcp/**",
    ".codex/**",
    "**/.codex/**",
    "secrets*",
    "**/secrets*",
)

MAX_TEXT_FILE_BYTES = 2_000_000

_SECRET_PATTERN = re.compile(
    r"(?i)(?:api[_-]?key|authorization|x-api-key|access[_-]?token|bearer)"
    r"\s*[:=]?\s*(?:basic\s+|bearer\s+)?[\"']?[^\s\"',;]{8,}|sk-[A-Za-z0-9_-]{8,}"
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class SandboxViolation(RuntimeError):
    """Raised when an operation attempts to leave or violate workspace policy."""


@dataclass(frozen=True)
class FileIdentity:
    sha256: str
    size: int
    mtime_ns: int


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_unsafe_workspace_root(path: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return True
    if resolved == resolved.parent:
        return True
    home = Path.home().resolve()
    norm = os.path.normcase(str(resolved))
    blocked = {
        home,
        home / ".ssh",
        home / ".gemini",
        home / ".gemini-go",
        home / ".deepseek-mcp",
        home / ".codex",
    }
    for b in blocked:
        bn = os.path.normcase(str(b.resolve()))
        if norm == bn:
            return True
        if b != home and norm.startswith(bn + os.sep):
            return True
    return False


def _has_symlink_component(root: Path, rel_parts: tuple[str, ...]) -> bool:
    cur = root
    for part in rel_parts:
        cur = cur / part
        try:
            if cur.is_symlink():
                return True
        except OSError:
            return True
    return False


def normalize_relative_path(raw: str) -> str:
    if not isinstance(raw, str) or not raw:
        raise SandboxViolation("path must be a non-empty string")
    if "\x00" in raw:
        raise SandboxViolation("path must not contain null bytes")
    if raw.startswith(("/", "\\")) or _WINDOWS_DRIVE_RE.match(raw):
        raise SandboxViolation(f"absolute paths are not allowed: {raw!r}")
    posix = raw.replace("\\", "/")
    parts = [p for p in posix.split("/") if p not in ("", ".")]
    if not parts:
        raise SandboxViolation(f"invalid relative path: {raw!r}")
    if any(p == ".." for p in parts):
        raise SandboxViolation(f"parent traversal is not allowed: {raw!r}")
    return "/".join(parts)


def resolve_workspace_path(
    workspace: Path,
    rel_path: str,
    *,
    allow_missing_leaf: bool = False,
) -> tuple[Path, str]:
    """Validate and resolve a workspace-relative path without symlink escapes."""
    root = workspace.resolve()
    normalized = normalize_relative_path(rel_path)
    parts = tuple(normalized.split("/"))
    if _has_symlink_component(root, parts if not allow_missing_leaf else parts[:-1]):
        raise SandboxViolation(f"symlink path component rejected: {rel_path!r}")
    candidate = root.joinpath(*parts)
    if candidate.is_symlink():
        raise SandboxViolation(f"symlink target rejected: {rel_path!r}")
    resolved = candidate.resolve(strict=False)
    root_norm = os.path.normcase(str(root))
    target_norm = os.path.normcase(str(resolved))
    if target_norm != root_norm and not target_norm.startswith(root_norm + os.sep):
        raise SandboxViolation(f"path escapes workspace: {rel_path!r}")
    return resolved, normalized


def is_under_any(path: Path, roots: tuple[Path, ...]) -> bool:
    target = os.path.normcase(str(path.resolve(strict=False)))
    for root in roots:
        r = os.path.normcase(str(root.resolve(strict=False)))
        if target == r or target.startswith(r + os.sep):
            return True
    return False


def strip_dot_slash(value: str) -> str:
    while value.startswith("./"):
        value = value[2:]
    return value


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    norm = strip_dot_slash(pattern.replace("\\", "/"))
    if not norm:
        return re.compile(r"^$")
    out: list[str] = ["^"]
    i = 0
    n = len(norm)
    while i < n:
        ch = norm[i]
        if ch == "*":
            if i + 1 < n and norm[i + 1] == "*":
                if i + 2 < n and norm[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                    continue
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
            i += 1
            continue
        if ch == "?":
            out.append("[^/]")
            i += 1
            continue
        out.append(re.escape(ch))
        i += 1
    out.append("$")
    return re.compile("".join(out), re.IGNORECASE if os.name == "nt" else 0)


def match_glob_pattern(rel_posix: str, pattern: str) -> bool:
    """Match a normalized POSIX workspace-relative path against a glob pattern."""
    clean_path = strip_dot_slash(rel_posix.replace("\\", "/"))
    clean_pat = strip_dot_slash(pattern.replace("\\", "/"))
    if not clean_pat:
        return False
    # Exact match shortcut
    if "*" not in clean_pat and "?" not in clean_pat:
        if os.name == "nt":
            return clean_path.lower() == clean_pat.lower()
        return clean_path == clean_pat
    return _glob_to_regex(clean_pat).match(clean_path) is not None


def is_explicit_pattern(pattern: str) -> bool:
    return "*" not in pattern and "?" not in pattern and "[" not in pattern


def has_glob_meta(pattern: str) -> bool:
    return any(ch in pattern for ch in "*?[")


def read_bytes_with_identity(path: Path, max_bytes: int = MAX_TEXT_FILE_BYTES) -> tuple[bytes, FileIdentity]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(str(path))
    st = path.stat()
    if st.st_size > max_bytes:
        raise ValueError(f"file exceeds {max_bytes} bytes: {path.name}")
    data = path.read_bytes()
    if len(data) > max_bytes:
        raise ValueError(f"file exceeds {max_bytes} bytes: {path.name}")
    return data, FileIdentity(sha256=sha256_bytes(data), size=len(data), mtime_ns=st.st_mtime_ns)


def read_text_with_identity(path: Path, max_bytes: int = MAX_TEXT_FILE_BYTES) -> tuple[str, FileIdentity]:
    data, ident = read_bytes_with_identity(path, max_bytes=max_bytes)
    if b"\x00" in data[:8192]:
        raise ValueError(f"binary file rejected: {path.name}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"file is not valid UTF-8: {path.name}") from exc
    return text, ident


def atomic_write_text(
    path: Path,
    content: str,
    *,
    expected_sha256: str | None = None,
    must_not_exist: bool = False,
) -> FileIdentity:
    """Atomically write UTF-8 text with optimistic concurrency checks and readback."""
    data = content.encode("utf-8")
    want_sha = sha256_bytes(data)

    if must_not_exist and path.exists():
        raise FileExistsError(f"file already exists: {path.name}; use Edit for existing files")
    if expected_sha256 is not None:
        if not path.exists():
            raise FileNotFoundError(f"file disappeared before edit: {path.name}")
        current_sha = sha256_bytes(path.read_bytes())
        if current_sha != expected_sha256:
            raise RuntimeError(f"concurrent modification detected on {path.name}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=".gemini-go-tmp-",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        # File handle is closed before os.replace (required on Windows).
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    verify_bytes = path.read_bytes()
    actual_sha = sha256_bytes(verify_bytes)
    if actual_sha != want_sha:
        raise RuntimeError(f"post-write SHA-256 verification failed for {path.name}")
    st = path.stat()
    return FileIdentity(sha256=actual_sha, size=len(verify_bytes), mtime_ns=st.st_mtime_ns)


def redact_secrets(text: str, known_secret: str = "") -> str:
    result = text
    if known_secret:
        result = result.replace(known_secret, "[redacted]")
    return _SECRET_PATTERN.sub("[redacted]", result)


def safe_rel_posix(path: Path, workspace: Path) -> str:
    return PurePosixPath(path.resolve().relative_to(workspace.resolve()).as_posix()).as_posix()
