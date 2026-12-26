"""Persistent mutation journal with live SHA-256 readback verification."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .safety import atomic_write_text, resolve_workspace_path, sha256_bytes


@dataclass(frozen=True)
class MutationRecord:
    transaction_id: str
    path: str
    tool: str
    status: str  # "committed" | "failed" | "uncertain"
    before_sha256: str | None
    after_sha256: str | None
    bytes_written: int
    timestamp: float
    warning: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _workspace_key(workspace: Path) -> str:
    return hashlib.sha256(str(workspace.resolve()).encode("utf-8")).hexdigest()[:16]


_JOURNAL_LOCKS_GUARD = threading.Lock()
_JOURNAL_LOCKS: dict[str, threading.Lock] = {}


def _lock_for_journal_file(path: Path) -> threading.Lock:
    key = str(path.resolve(strict=False)).lower()
    with _JOURNAL_LOCKS_GUARD:
        lock = _JOURNAL_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _JOURNAL_LOCKS[key] = lock
        return lock


class MutationJournal:
    """Thread-safe JSON journal storing pending mutation records per workspace."""

    def __init__(self, state_dir: Path) -> None:
        self.transactions_dir = state_dir / "transactions"

    def _journal_file(self, workspace: Path) -> Path:
        return self.transactions_dir / f"{_workspace_key(workspace)}.json"

    def _lock_for(self, workspace: Path) -> threading.Lock:
        return _lock_for_journal_file(self._journal_file(workspace))

    def _load_unlocked(self, workspace: Path) -> list[dict]:
        path = self._journal_file(workspace)
        if not path.is_file():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        if not isinstance(raw, list):
            return []
        return [item for item in raw if isinstance(item, dict)]

    def _save_unlocked(self, workspace: Path, entries: list[dict]) -> None:
        path = self._journal_file(workspace)
        text = json.dumps(entries, ensure_ascii=False, indent=2) + "\n"
        atomic_write_text(path, text)

    def record(self, workspace: Path, entry: MutationRecord) -> None:
        with self._lock_for(workspace):
            entries = self._load_unlocked(workspace)
            entries.append(entry.to_dict())
            self._save_unlocked(workspace, entries)

    def query(self, workspace: Path) -> list[dict]:
        with self._lock_for(workspace):
            entries = self._load_unlocked(workspace)
        enriched: list[dict] = []
        for item in entries:
            rec = dict(item)
            rec["readback_state"] = _check_readback_state(workspace, rec)
            enriched.append(rec)
        return enriched

    def acknowledge(self, workspace: Path, transaction_ids: list[str]) -> tuple[list[str], list[dict]]:
        wanted = {tid for tid in transaction_ids if isinstance(tid, str) and tid}
        with self._lock_for(workspace):
            entries = self._load_unlocked(workspace)
            removed: list[str] = []
            remaining: list[dict] = []
            for item in entries:
                tid = str(item.get("transaction_id", ""))
                if tid in wanted:
                    removed.append(tid)
                else:
                    remaining.append(item)
            if removed:
                self._save_unlocked(workspace, remaining)
        enriched = []
        for item in remaining:
            rec = dict(item)
            rec["readback_state"] = _check_readback_state(workspace, rec)
            enriched.append(rec)
        return removed, enriched


def _check_readback_state(workspace: Path, rec: dict) -> str:
    status = rec.get("status")
    if status != "committed":
        return str(status or "uncertain")
    rel = rec.get("path", "")
    expected_sha = rec.get("after_sha256")
    try:
        abs_path, _ = resolve_workspace_path(workspace, rel)
    except Exception:
        return "invalid_path"
    if not abs_path.is_file():
        return "missing"
    try:
        actual_sha = sha256_bytes(abs_path.read_bytes())
    except OSError:
        return "unreadable"
    if expected_sha and actual_sha == expected_sha:
        return "committed_verified"
    return "modified_externally"


def make_record(
    *,
    transaction_id: str,
    path: str,
    tool: str,
    status: str,
    before_sha256: str | None,
    after_sha256: str | None,
    bytes_written: int,
    warning: str = "",
) -> MutationRecord:
    return MutationRecord(
        transaction_id=transaction_id,
        path=path,
        tool=tool,
        status=status,
        before_sha256=before_sha256,
        after_sha256=after_sha256,
        bytes_written=bytes_written,
        timestamp=round(time.time(), 3),
        warning=warning,
    )
