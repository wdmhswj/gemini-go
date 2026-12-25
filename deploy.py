#!/usr/bin/env python3
"""Antigravity deploy CLI for gemini-go.

Usage:
    python deploy.py install   --workspace PATH [--scope workspace|global] [--mode plugin|standalone]
    python deploy.py check     --workspace PATH [--scope workspace|global] [--mode plugin|standalone]
    python deploy.py uninstall --workspace PATH [--scope workspace|global] [--mode plugin|standalone]

Pure stdlib. Never stores API keys and never edits ~/.gemini/config/config.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import tempfile
from pathlib import Path

BASE_URL = "https://opencode.ai/inference/go/openai/v1"
PLUGIN_NAME = "gemini-go"
SERVER_NAME = "gemini-go"
DEFAULT_MODEL = "deepseek-flash"
ALLOWED_PLUGIN_KEYS = frozenset(
    {
        "name",
        "displayName",
        "version",
        "description",
        "logo",
        "suggestedPrompts",
        "author",
        "homepage",
        "repository",
        "disabled",
    }
)

VERSION_TAG = "gemini-go-deploy v1"
MD_BEGIN = f"<!-- >>> {VERSION_TAG} managed block (do not edit) >>> -->"
MD_END = f"<!-- <<< {VERSION_TAG} <<< -->"


class DeployError(RuntimeError):
    """Fatal user-facing deployment error."""


def say(tag: str, message: str) -> None:
    print(f"[{tag}] {message}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_bytes_atomic(path: Path, data: bytes, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=".gemini-go-deploy-",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
        if os.name != "nt":
            try:
                os.chmod(path, mode)
            except OSError:
                pass
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def remove_block(text: str, begin: str, end: str) -> str:
    b = text.find(begin)
    if b == -1:
        return text
    e = text.find(end, b)
    if e == -1:
        raise DeployError(f"found {begin!r} without matching {end!r}")
    head = text[:b].rstrip("\n")
    tail = text[e + len(end) :].lstrip("\n")
    parts = [p for p in (head, tail) if p]
    return "\n\n".join(parts) + ("\n" if parts else "")


def append_block(text: str, begin: str, end: str, body: str) -> str:
    base = remove_block(text, begin, end).rstrip("\n")
    block = f"{begin}\n{body.strip(chr(10))}\n{end}"
    return (base + "\n\n" if base else "") + block + "\n"


def repo_root() -> Path:
    return Path(__file__).resolve().parent


def template_dir() -> Path:
    return repo_root() / "plugin_template"


def exe_candidates() -> tuple[str, ...]:
    if os.name == "nt":
        return ("gemini-go-mcp.exe", "gemini-go-mcp.cmd", "gemini-go-mcp")
    return ("gemini-go-mcp",)


def find_executable() -> Path | None:
    base = Path(sys.executable).parent
    for name in exe_candidates():
        cand = base / name
        if cand.is_file():
            return cand
    return None


def target_plugin_dir(workspace: Path, scope: str, global_plugins_dir: Path | None) -> Path:
    if scope == "global":
        root = global_plugins_dir or (Path.home() / ".gemini" / "config" / "plugins")
        return root / PLUGIN_NAME
    return workspace / ".agents" / "plugins" / PLUGIN_NAME


def default_config_path(override: Path | None) -> Path:
    return override if override is not None else (Path.home() / ".gemini-go" / "config.json")


def state_dir_for(workspace: Path, state_root: Path | None) -> Path:
    root = state_root if state_root is not None else (Path.home() / ".gemini-go-deploy")
    return root / sha256_bytes(str(workspace.resolve()).encode("utf-8"))[:24]


def desired_provider_config(default_model: str) -> dict:
    return {
        "base_url": BASE_URL,
        "default_model": default_model,
        "allow_direct_model_ids": True,
        "context_window": 1_000_000,
        "max_output_tokens": 65_536,
    }


def desired_mcp_entry(
    exe: Path,
    workspace: Path,
    *,
    compact: bool,
    config_file: Path | None,
) -> dict:
    env = {"GEMINI_GO_WORKSPACE": str(workspace.resolve())}
    if compact:
        env["GEMINI_GO_COMPACT"] = "1"
    if config_file is not None:
        env["GEMINI_GO_CONFIG_PATH"] = str(config_file.resolve())
    return {
        "command": str(exe),
        "args": [],
        "env": env,
    }


def validate_plugin_manifest(data: dict, source: str) -> list[str]:
    problems: list[str] = []
    if not isinstance(data, dict):
        return [f"{source}: manifest root must be a JSON object"]
    extra = sorted(set(data) - ALLOWED_PLUGIN_KEYS)
    if extra:
        problems.append(f"{source}: disallowed top-level fields: {', '.join(extra)}")
    if data.get("name") != PLUGIN_NAME:
        problems.append(f"{source}: name is {data.get('name')!r}, expected {PLUGIN_NAME!r}")
    return problems


class Manifest:
    """Stores pre-change SHA-256 backups for safe rollback/uninstall."""

    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.orig_dir = directory / "originals"
        self.path = directory / "manifest.json"
        self.data: dict = {"version": 1, "entries": {}}
        if self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("entries"), dict):
                    self.data = loaded
            except (OSError, ValueError):
                pass
        self.data.setdefault("entries", {})

    def save(self) -> None:
        self.orig_dir.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(self.data, indent=2, sort_keys=True) + "\n").encode("utf-8")
        write_bytes_atomic(self.path, payload, 0o600)

    def record(self, target: Path, new_bytes: bytes) -> None:
        key = str(target.resolve())
        existed = target.exists()
        backup_name = None
        backup_bytes = b""
        mode = None
        if existed:
            backup_bytes = target.read_bytes()
            mode = stat.S_IMODE(target.stat().st_mode)
            backup_name = sha256_bytes(key.encode("utf-8"))[:16] + ".bin"
            self.orig_dir.mkdir(parents=True, exist_ok=True)
            write_bytes_atomic(self.orig_dir / backup_name, backup_bytes, 0o600)
        self.data["entries"][key] = {
            "existed": existed,
            "backup": backup_name,
            "original_sha256": sha256_bytes(backup_bytes) if existed else None,
            "mode": mode,
            "installed_sha256": sha256_bytes(new_bytes),
        }
        self.save()

    def backup_bytes(self, entry: dict) -> bytes:
        name = entry.get("backup")
        if not name:
            raise DeployError("manifest entry missing backup filename")
        return (self.orig_dir / name).read_bytes()


def apply_file(
    target: Path,
    new_bytes: bytes,
    manifest: Manifest,
    *,
    mode: int = 0o644,
) -> str:
    key = str(target.resolve())
    old_bytes = target.read_bytes() if target.exists() else None
    if old_bytes == new_bytes:
        return "unchanged"
    if key in manifest.data["entries"]:
        raise DeployError(f"managed file drift detected: {target}; uninstall before reinstalling")
    manifest.record(target, new_bytes)
    write_bytes_atomic(target, new_bytes, mode)
    return "updated" if old_bytes is not None else "created"


def revert_file(target: Path, manifest: Manifest, strip_markers: tuple[str, str] | None = None) -> str:
    key = str(target.resolve())
    entry = manifest.data["entries"].get(key)
    if entry is None:
        if strip_markers is not None and target.exists():
            text = target.read_text(encoding="utf-8")
            begin, end = strip_markers
            if begin in text:
                write_bytes_atomic(target, remove_block(text, begin, end).encode("utf-8"))
                return f"block removed: {target}"
        return f"skipped (not managed): {target}"
    if not target.exists():
        del manifest.data["entries"][key]
        return f"absent (nothing to restore): {target}"
    if sha256_bytes(target.read_bytes()) != entry.get("installed_sha256"):
        return f"kept (modified since install): {target}"
    if entry.get("existed"):
        data = manifest.backup_bytes(entry)
        mode = entry.get("mode") or 0o644
        write_bytes_atomic(target, data, mode)
        del manifest.data["entries"][key]
        return f"restored: {target}"
    target.unlink()
    del manifest.data["entries"][key]
    return f"removed: {target}"


def _cleanup_empty_dirs(start: Path, stop_at: Path) -> None:
    cur = start
    stop_res = stop_at.resolve()
    while cur.resolve() != stop_res:
        try:
            cur.rmdir()
        except OSError:
            break
        cur = cur.parent


def _merge_standalone_mcp(
    mcp_file: Path,
    entry: dict,
    manifest: Manifest,
) -> dict:
    if not mcp_file.exists():
        return {"mcpServers": {SERVER_NAME: entry}}
    try:
        existing = json.loads(mcp_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DeployError(f"{mcp_file}: invalid JSON ({exc})") from exc
    if not isinstance(existing, dict):
        raise DeployError(f"{mcp_file}: JSON root must be an object")
    servers = existing.get("mcpServers")
    if servers is None:
        existing["mcpServers"] = {SERVER_NAME: entry}
        return existing
    if not isinstance(servers, dict):
        raise DeployError(f"{mcp_file}: mcpServers must be an object")
    key = str(mcp_file.resolve())
    if SERVER_NAME in servers and servers[SERVER_NAME] != entry and key not in manifest.data["entries"]:
        raise DeployError(
            f"{mcp_file}: conflicting mcpServers.{SERVER_NAME} entry already exists; refusing to overwrite"
        )
    merged = dict(existing)
    merged_servers = dict(servers)
    merged_servers[SERVER_NAME] = entry
    merged["mcpServers"] = merged_servers
    return merged


def _plan_provider_config(cfg_file: Path, default_model: str) -> bytes | None:
    desired = desired_provider_config(default_model)
    if not cfg_file.exists():
        return (json.dumps(desired, indent=2) + "\n").encode("utf-8")
    try:
        existing = json.loads(cfg_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DeployError(f"{cfg_file}: invalid JSON ({exc})") from exc
    if not isinstance(existing, dict):
        raise DeployError(f"{cfg_file}: root must be a JSON object")
    if existing.get("api_key"):
        raise DeployError(f"{cfg_file}: refusing to manage config containing api_key")
    if existing.get("base_url") not in (None, BASE_URL):
        raise DeployError(
            f"{cfg_file}: conflicting base_url {existing.get('base_url')!r}; expected {BASE_URL!r}"
        )
    return None


def _render_plugin_files(
    workspace: Path,
    exe: Path,
    *,
    compact: bool,
    config_file: Path | None,
) -> dict[str, bytes]:
    tpl = template_dir()
    plugin_json_bytes = (tpl / "plugin.json").read_bytes()
    manifest_data = json.loads(plugin_json_bytes.decode("utf-8"))
    problems = validate_plugin_manifest(manifest_data, "plugin_template/plugin.json")
    if problems:
        raise DeployError("; ".join(problems))
    mcp_payload = {"mcpServers": {SERVER_NAME: desired_mcp_entry(exe, workspace, compact=compact, config_file=config_file)}}
    return {
        "plugin.json": plugin_json_bytes,
        "mcp_config.json": (json.dumps(mcp_payload, indent=2) + "\n").encode("utf-8"),
        "rules/AGENTS.md": (tpl / "rules" / "AGENTS.md").read_bytes(),
        "skills/opencode-go-delegation/SKILL.md": (
            tpl / "skills" / "opencode-go-delegation" / "SKILL.md"
        ).read_bytes(),
    }


def cmd_install(args: argparse.Namespace) -> int:
    workspace = args.workspace.resolve()
    if not workspace.is_dir():
        raise DeployError(f"workspace directory does not exist: {workspace}")
    exe = find_executable()
    if exe is None:
        raise DeployError(
            f"gemini-go-mcp executable not found beside {sys.executable}; install package first"
        )
    cfg_file = default_config_path(args.config_path)
    manifest = Manifest(state_dir_for(workspace, args.state_root))

    planned_cfg = _plan_provider_config(cfg_file, args.default_model)
    cfg_override = cfg_file if args.config_path is not None else None

    if args.mode == "plugin":
        pdir = target_plugin_dir(workspace, args.scope, args.global_plugins_dir)
        files = _render_plugin_files(workspace, exe, compact=args.compact, config_file=cfg_override)
        # Pre-check conflicts before modifying anything.
        mcp_target = pdir / "mcp_config.json"
        if mcp_target.exists() and str(mcp_target.resolve()) not in manifest.data["entries"]:
            if mcp_target.read_bytes() != files["mcp_config.json"]:
                raise DeployError(f"conflicting existing file: {mcp_target}")
        for rel, content in files.items():
            target = pdir / rel
            say(apply_file(target, content, manifest), str(target))
    else:
        mcp_file = workspace / ".agents" / "mcp_config.json"
        entry = desired_mcp_entry(exe, workspace, compact=args.compact, config_file=cfg_override)
        merged = _merge_standalone_mcp(mcp_file, entry, manifest)
        say(
            apply_file(mcp_file, (json.dumps(merged, indent=2) + "\n").encode("utf-8"), manifest),
            str(mcp_file),
        )
        rules_body = (template_dir() / "rules" / "AGENTS.md").read_text(encoding="utf-8")
        gemini_md = workspace / "GEMINI.md"
        existing_md = gemini_md.read_text(encoding="utf-8") if gemini_md.is_file() else ""
        new_md = append_block(existing_md, MD_BEGIN, MD_END, rules_body)
        say(apply_file(gemini_md, new_md.encode("utf-8"), manifest), str(gemini_md))

    if planned_cfg is not None:
        say(apply_file(cfg_file, planned_cfg, manifest, mode=0o600), str(cfg_file))
    else:
        say("unchanged", str(cfg_file))

    say("ok", f"installed gemini-go ({args.mode}, scope={args.scope}) for {workspace}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    workspace = args.workspace.resolve()
    fails = 0

    def report(ok: bool, msg: str) -> None:
        nonlocal fails
        if not ok:
            fails += 1
        say("ok" if ok else "FAIL", msg)

    exe = find_executable()
    report(exe is not None, f"executable beside python: {exe or 'MISSING'}")

    cfg_file = default_config_path(args.config_path)
    if not cfg_file.is_file():
        report(False, f"missing config: {cfg_file}")
    else:
        try:
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            report(False, f"invalid JSON in {cfg_file}: {exc}")
        else:
            report(data.get("base_url") == BASE_URL, f"config base_url matches {BASE_URL}")
            report(not data.get("api_key"), "config does not store api_key")

    if args.mode == "plugin":
        pdir = target_plugin_dir(workspace, args.scope, args.global_plugins_dir)
        for rel in ("plugin.json", "mcp_config.json", "rules/AGENTS.md", "skills/opencode-go-delegation/SKILL.md"):
            report((pdir / rel).is_file(), f"plugin file present: {pdir / rel}")
        pj = pdir / "plugin.json"
        if pj.is_file():
            try:
                problems = validate_plugin_manifest(json.loads(pj.read_text(encoding="utf-8")), str(pj))
                report(not problems, "plugin.json schema valid" if not problems else "; ".join(problems))
            except ValueError as exc:
                report(False, f"plugin.json invalid JSON: {exc}")
        mc = pdir / "mcp_config.json"
        if mc.is_file() and exe is not None:
            try:
                data = json.loads(mc.read_text(encoding="utf-8"))
                entry = (data.get("mcpServers") or {}).get(SERVER_NAME) or {}
                report(entry.get("command") == str(exe), f"mcp_config command matches {exe}")
                report(
                    Path(entry.get("env", {}).get("GEMINI_GO_WORKSPACE", "")).resolve() == workspace,
                    "mcp_config GEMINI_GO_WORKSPACE matches workspace",
                )
            except Exception as exc:
                report(False, f"mcp_config invalid: {exc}")
    else:
        mc = workspace / ".agents" / "mcp_config.json"
        report(mc.is_file(), f"standalone mcp_config present: {mc}")
        if mc.is_file() and exe is not None:
            data = json.loads(mc.read_text(encoding="utf-8"))
            entry = (data.get("mcpServers") or {}).get(SERVER_NAME) or {}
            report(entry.get("command") == str(exe), f"mcp_config command matches {exe}")
        gmd = workspace / "GEMINI.md"
        has_block = gmd.is_file() and MD_BEGIN in gmd.read_text(encoding="utf-8") and MD_END in gmd.read_text(encoding="utf-8")
        report(has_block, f"GEMINI.md managed block present: {gmd}")

    if fails:
        say("fail", f"check failed with {fails} problem(s)")
        return 1
    say("ok", "check passed")
    return 0


def cmd_uninstall(args: argparse.Namespace) -> int:
    workspace = args.workspace.resolve()
    manifest = Manifest(state_dir_for(workspace, args.state_root))
    cfg_file = default_config_path(args.config_path)

    if args.mode == "plugin":
        pdir = target_plugin_dir(workspace, args.scope, args.global_plugins_dir)
        targets = [
            pdir / "skills" / "opencode-go-delegation" / "SKILL.md",
            pdir / "rules" / "AGENTS.md",
            pdir / "mcp_config.json",
            pdir / "plugin.json",
        ]
        for t in targets:
            say("uninstall", revert_file(t, manifest))
        if pdir.exists():
            stop_at = args.global_plugins_dir if (args.scope == "global" and args.global_plugins_dir) else (
                Path.home() / ".gemini" / "config" if args.scope == "global" else workspace
            )
            for sub in (pdir / "skills" / "opencode-go-delegation", pdir / "skills", pdir / "rules", pdir):
                _cleanup_empty_dirs(sub, stop_at)
    else:
        say("uninstall", revert_file(workspace / "GEMINI.md", manifest, (MD_BEGIN, MD_END)))
        say("uninstall", revert_file(workspace / ".agents" / "mcp_config.json", manifest))

    say("uninstall", revert_file(cfg_file, manifest))
    manifest.save()
    if manifest.data["entries"]:
        say("warn", f"{len(manifest.data['entries'])} entry/entries kept because files changed since install")
    say("ok", f"uninstall complete for {workspace}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    for name in ("install", "check", "uninstall"):
        p = sub.add_parser(name)
        p.add_argument("--workspace", required=True, type=Path, help="target workspace directory")
        p.add_argument("--scope", choices=("workspace", "global"), default="workspace")
        p.add_argument("--mode", choices=("plugin", "standalone"), default="plugin")
        p.add_argument("--config-path", type=Path, default=None, help="override ~/.gemini-go/config.json")
        p.add_argument("--state-root", type=Path, default=None, help="override ~/.gemini-go-deploy")
        p.add_argument("--global-plugins-dir", type=Path, default=None, help="override ~/.gemini/config/plugins")
        if name == "install":
            p.add_argument("--default-model", default=DEFAULT_MODEL)
            p.add_argument("--compact", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "install":
            return cmd_install(args)
        if args.command == "check":
            return cmd_check(args)
        return cmd_uninstall(args)
    except DeployError as exc:
        say("ERROR", str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
