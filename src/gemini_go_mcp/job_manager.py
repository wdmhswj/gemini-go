"""File-disjoint workspace locking and background single/DAG job lifecycle management."""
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
from .dag import CompiledDag, DagProgressTracker, run_dag
from .journal import MutationJournal
from .models import ResolvedModel
from .safety import pattern_sets_overlap

MAX_STORED_JOBS = 64


class JobError(RuntimeError):
    """Raised on invalid job operations or execution failures."""


class JobBusy(JobError):
    """Raised when another active delegation has overlapping write_paths in the same workspace."""


class WorkspaceWriteLockTable:
    """Allows concurrent disjoint writes (and unrestricted readonly runs) per workspace."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        # workspace_key -> {lease_id: tuple_of_write_patterns}
        self._leases: dict[str, dict[str, tuple[str, ...]]] = {}

    def _ws_key(self, workspace: Path) -> str:
        return str(workspace.resolve()).lower()

    def acquire(self, workspace: Path, write_paths: tuple[str, ...]) -> str:
        ws_key = self._ws_key(workspace)
        clean_paths = tuple(dict.fromkeys(p for p in write_paths if p))
        lease_id = "lease_" + uuid.uuid4().hex[:12]
        with self._guard:
            active = self._leases.setdefault(ws_key, {})
            if clean_paths:
                for other_id, other_paths in active.items():
                    if other_paths and pattern_sets_overlap(clean_paths, other_paths):
                        raise JobBusy(
                            f"overlapping active write_paths in {workspace} "
                            f"(active lease {other_id}: {list(other_paths)} vs requested: {list(clean_paths)})"
                        )
            active[lease_id] = clean_paths
        return lease_id

    def release(self, workspace: Path, lease_id: str) -> None:
        ws_key = self._ws_key(workspace)
        with self._guard:
            active = self._leases.get(ws_key)
            if active is not None:
                active.pop(lease_id, None)
                if not active:
                    self._leases.pop(ws_key, None)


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


@dataclass
class _DagJobRecord:
    dag_id: str
    workspace: Path
    session_id: str
    node_count: int
    max_concurrency: int
    tracker: DagProgressTracker
    status: str = "running"  # running | completed | partial_failure | needs_review | failed | cancelled
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event)
    done_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)


class DelegationJobManager:
    def __init__(self) -> None:
        self._guard = threading.Lock()
        self.write_locks = WorkspaceWriteLockTable()
        self._jobs: dict[str, _JobRecord] = {}
        self._dag_jobs: dict[str, _DagJobRecord] = {}

    def _prune_unlocked(self) -> None:
        if len(self._jobs) > MAX_STORED_JOBS:
            finished = [
                (j.finished_at or j.created_at, jid)
                for jid, j in self._jobs.items()
                if j.status != "running"
            ]
            finished.sort()
            excess = len(self._jobs) - MAX_STORED_JOBS
            for _, jid in finished[:excess]:
                self._jobs.pop(jid, None)

        if len(self._dag_jobs) > MAX_STORED_JOBS:
            finished_dags = [
                (d.finished_at or d.created_at, did)
                for did, d in self._dag_jobs.items()
                if d.status != "running"
            ]
            finished_dags.sort()
            excess_d = len(self._dag_jobs) - MAX_STORED_JOBS
            for _, did in finished_dags[:excess_d]:
                self._dag_jobs.pop(did, None)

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
        lease_id = self.write_locks.acquire(config.workspace, policy.write_paths)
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
            self.write_locks.release(config.workspace, lease_id)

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
        lease_id = self.write_locks.acquire(config.workspace, policy.write_paths)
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
                self.write_locks.release(config.workspace, lease_id)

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

    def run_dag_sync(
        self,
        compiled: CompiledDag,
        config: Config,
        *,
        session_id: str,
        journal: MutationJournal | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        lease_id = self.write_locks.acquire(config.workspace, compiled.all_write_paths)
        try:
            return run_dag(
                compiled,
                config,
                base_session_id=session_id,
                journal=journal,
                cancel_event=cancel_event,
            )
        finally:
            self.write_locks.release(config.workspace, lease_id)

    def start_dag(
        self,
        compiled: CompiledDag,
        config: Config,
        *,
        session_id: str,
        journal: MutationJournal | None = None,
    ) -> dict[str, Any]:
        lease_id = self.write_locks.acquire(config.workspace, compiled.all_write_paths)
        dag_id = "dag_" + uuid.uuid4().hex[:12]
        tracker = DagProgressTracker(compiled)
        rec = _DagJobRecord(
            dag_id=dag_id,
            workspace=config.workspace,
            session_id=session_id,
            node_count=len(compiled.topo_order),
            max_concurrency=compiled.spec.max_concurrency,
            tracker=tracker,
        )
        with self._guard:
            self._dag_jobs[dag_id] = rec
            self._prune_unlocked()

        def _worker() -> None:
            try:
                res = run_dag(
                    compiled,
                    config,
                    base_session_id=session_id,
                    journal=journal,
                    cancel_event=rec.cancel_event,
                    tracker=tracker,
                )
            except AgentCancelled as exc:
                with rec.lock:
                    rec.status = "cancelled"
                    rec.error = str(exc)
                    rec.finished_at = time.time()
            except Exception as exc:
                with rec.lock:
                    rec.status = "failed"
                    rec.error = str(exc)
                    rec.finished_at = time.time()
            else:
                with rec.lock:
                    rec.status = str(res.get("status") or "completed")
                    rec.result = res
                    rec.finished_at = time.time()
            finally:
                rec.done_event.set()
                self.write_locks.release(config.workspace, lease_id)

        thread = threading.Thread(target=_worker, daemon=True, name=f"gemini-go-{dag_id}")
        thread.start()
        return {
            "dag_id": dag_id,
            "status": "running",
            "node_count": rec.node_count,
            "max_concurrency": rec.max_concurrency,
            "supervisor_enabled": compiled.supervisor is not None,
            "topo_order": list(compiled.topo_order),
            "session_id": session_id,
        }

    def _get(self, job_id: str) -> _JobRecord:
        with self._guard:
            job = self._jobs.get(job_id)
        if job is None:
            raise JobError(f"unknown job_id: {job_id}")
        return job

    def _get_dag(self, dag_id: str) -> _DagJobRecord:
        with self._guard:
            rec = self._dag_jobs.get(dag_id)
        if rec is None:
            raise JobError(f"unknown dag_id: {dag_id}")
        return rec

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

    def dag_status(self, dag_id: str, *, verbose: bool = False) -> dict[str, Any]:
        rec = self._get_dag(dag_id)
        snap = rec.tracker.snapshot(verbose=verbose)
        with rec.lock:
            payload: dict[str, Any] = {
                "dag_id": rec.dag_id,
                "status": rec.status,
                "ready": rec.status != "running",
                "node_count": rec.node_count,
                "max_concurrency": rec.max_concurrency,
                **snap,
                **({"error": rec.error} if rec.error else {}),
            }
            if verbose:
                payload["session_id"] = rec.session_id
                payload["created_at"] = rec.created_at
                payload["finished_at"] = rec.finished_at
            return payload

    def wait_dag(
        self,
        dag_id: str,
        *,
        wait_seconds: float = 150.0,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Block until the background DAG finishes or wait_seconds elapses (long-poll)."""
        rec = self._get_dag(dag_id)
        clamped = max(1.0, min(155.0, float(wait_seconds)))
        deadline = time.time() + clamped
        while not rec.done_event.is_set():
            if cancel_event is not None and cancel_event.is_set():
                break
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            rec.done_event.wait(min(0.25, remaining))
        if rec.done_event.is_set():
            return self.dag_result(dag_id)
        return self.dag_status(dag_id, verbose=False)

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
        with self._guard:
            dag_rec = self._dag_jobs.get(job_id)
            job_rec = self._jobs.get(job_id)
        if dag_rec is not None:
            with dag_rec.lock:
                was_running = dag_rec.status == "running"
                if was_running:
                    dag_rec.cancel_event.set()
                status = dag_rec.status
            return {"job_id": job_id, "dag_id": job_id, "cancel_requested": was_running, "status": status}
        if job_rec is None:
            raise JobError(f"unknown job_id: {job_id}")
        with job_rec.lock:
            was_running = job_rec.status == "running"
            if was_running:
                job_rec.cancel_event.set()
            status = job_rec.status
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

    def dag_result(self, dag_id: str) -> dict[str, Any]:
        rec = self._get_dag(dag_id)
        with rec.lock:
            payload: dict[str, Any] = {
                "dag_id": rec.dag_id,
                "status": rec.status,
                "ready": rec.status != "running",
                "session_id": rec.session_id,
            }
            if rec.result is not None:
                payload["result"] = rec.result
            if rec.error:
                payload["error"] = rec.error
            return payload
