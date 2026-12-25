"""Per-workspace locking and background job lifecycle management."""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .agent_loop import AgentCancelled, AgentLoopError, run_agent
from .config import Config
from .contract import EffectivePolicy
from .journal import MutationJournal
from .models import ResolvedModel

MAX_STORED_JOBS = 64


class JobError(RuntimeError):
    """Raised on invalid job operations or execution failures."""


class JobBusy(JobError):
    """Raised when another delegation is already running in the same workspace."""


@dataclass
class _JobRecord:
    job_id: str
    workspace: Path
    model: ResolvedModel
    session_id: str
    status: str = "running"  # running | completed | failed | cancelled
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event)
    steering_queue: list[str] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def drain_steering(self) -> list[str]:
        with self.lock:
            items = list(self.steering_queue)
            self.steering_queue.clear()
            return items


class DelegationJobManager:
    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._workspace_locks: dict[str, threading.Lock] = {}
        self._jobs: dict[str, _JobRecord] = {}

    def _ws_lock(self, workspace: Path) -> threading.Lock:
        key = str(workspace.resolve()).lower()
        with self._guard:
            lock = self._workspace_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._workspace_locks[key] = lock
            return lock

    def _prune_unlocked(self) -> None:
        finished = [
            (j.finished_at or j.created_at, jid)
            for jid, j in self._jobs.items()
            if j.status != "running"
        ]
        if len(self._jobs) <= MAX_STORED_JOBS:
            return
        finished.sort()
        excess = len(self._jobs) - MAX_STORED_JOBS
        for _, jid in finished[:excess]:
            self._jobs.pop(jid, None)

    def run_sync(
        self,
        task: str,
        config: Config,
        policy: EffectivePolicy,
        resolved_model: ResolvedModel,
        *,
        session_id: str,
        journal: MutationJournal | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        lock = self._ws_lock(config.workspace)
        if not lock.acquire(blocking=False):
            raise JobBusy(f"another delegation is already active in {config.workspace}")
        try:
            return run_agent(
                task,
                config,
                policy,
                resolved_model,
                session_id=session_id,
                journal=journal,
                cancel_event=cancel_event,
            )
        finally:
            lock.release()

    def start(
        self,
        task: str,
        config: Config,
        policy: EffectivePolicy,
        resolved_model: ResolvedModel,
        *,
        session_id: str,
        journal: MutationJournal | None = None,
    ) -> dict[str, Any]:
        lock = self._ws_lock(config.workspace)
        if not lock.acquire(blocking=False):
            raise JobBusy(f"another delegation is already active in {config.workspace}")
        job_id = "job_" + uuid.uuid4().hex[:12]
        job = _JobRecord(
            job_id=job_id,
            workspace=config.workspace,
            model=resolved_model,
            session_id=session_id,
        )
        with self._guard:
            self._jobs[job_id] = job
            self._prune_unlocked()

        def _worker() -> None:
            try:
                res = run_agent(
                    task,
                    config,
                    policy,
                    resolved_model,
                    session_id=session_id,
                    journal=journal,
                    cancel_event=job.cancel_event,
                    control_poll=job.drain_steering,
                )
            except AgentCancelled as exc:
                with job.lock:
                    job.status = "cancelled"
                    job.error = str(exc)
                    job.finished_at = time.time()
            except (AgentLoopError, Exception) as exc:
                with job.lock:
                    job.status = "failed"
                    job.error = str(exc)
                    job.finished_at = time.time()
            else:
                with job.lock:
                    job.status = "completed"
                    job.result = res
                    job.finished_at = time.time()
            finally:
                lock.release()

        thread = threading.Thread(target=_worker, daemon=True, name=f"gemini-go-{job_id}")
        thread.start()
        return {
            "job_id": job_id,
            "status": "running",
            "model": {
                "profile": resolved_model.profile,
                "provider_model": resolved_model.provider_model,
            },
            "session_id": session_id,
        }

    def _get(self, job_id: str) -> _JobRecord:
        with self._guard:
            job = self._jobs.get(job_id)
        if job is None:
            raise JobError(f"unknown job_id: {job_id}")
        return job

    def status(self, job_id: str) -> dict[str, Any]:
        job = self._get(job_id)
        with job.lock:
            return {
                "job_id": job.job_id,
                "status": job.status,
                "ready": job.status != "running",
                "model": {
                    "profile": job.model.profile,
                    "provider_model": job.model.provider_model,
                },
                "session_id": job.session_id,
                "created_at": job.created_at,
                "finished_at": job.finished_at,
                **({"error": job.error} if job.error else {}),
            }

    def send_message(self, job_id: str, message: str) -> dict[str, Any]:
        if not isinstance(message, str) or not message.strip():
            raise JobError("message must be a non-empty string")
        job = self._get(job_id)
        with job.lock:
            if job.status != "running":
                raise JobError(f"job {job_id} is not running (status={job.status})")
            job.steering_queue.append(message.strip())
            queued = len(job.steering_queue)
        return {"job_id": job_id, "queued": queued}

    def cancel(self, job_id: str) -> dict[str, Any]:
        job = self._get(job_id)
        with job.lock:
            was_running = job.status == "running"
            if was_running:
                job.cancel_event.set()
            status = job.status
        return {"job_id": job_id, "cancel_requested": was_running, "status": status}

    def result(self, job_id: str) -> dict[str, Any]:
        job = self._get(job_id)
        with job.lock:
            payload: dict[str, Any] = {
                "job_id": job.job_id,
                "status": job.status,
                "ready": job.status != "running",
                "session_id": job.session_id,
            }
            if job.result is not None:
                payload["result"] = job.result
            if job.error:
                payload["error"] = job.error
            return payload
