"""Workflow state store for the Orchestrator — a local JSON state file + JSONL audit log.

Per agentic_mlops_workflow_docs/agents/00_orchestrator_agent.md's "MVP
implementation" note: no networked State Store / Audit Log service exists by
default — just two files per workflow run:

    runs/<workflow_id>/state.json        current state snapshot (overwritten each step)
    runs/<workflow_id>/audit_log.jsonl   append-only event history, one JSON object per line

The I/O is delegated to a ``StateBackend`` (protocol).  Two implementations
ship out of the box:

* ``LocalStateBackend``      — filesystem (the default, no extra deps)
* ``AzureBlobStateBackend``  — Azure Blob Storage (requires ``[azure]`` extra)

``WorkflowStateStore`` is a thin facade that adds schema-version checking,
timestamp injection, structured logging, and a cross-platform lock — it
delegates every raw I/O call to its ``_backend``.

Concurrency safety
------------------
``WorkflowStateStore.acquire_lock()`` returns a context manager that must be
held for the duration of a workflow run.  This prevents two concurrent
``run-workflow`` invocations on the same ``workflow_id`` from interleaving
their state writes.

* ``LocalStateBackend`` — lockfile in the workflow directory (``workflow.lock``).
  Uses ``O_CREAT | O_EXCL`` for atomic creation and checks whether the PID in
  a stale lockfile is still alive.
* ``AzureBlobStateBackend`` — acquires finite server leases on both data blobs.
  A heartbeat renews them and each write carries the corresponding lease ID,
  preventing a former owner from writing after its lease expires.

``save_state`` in ``LocalStateBackend`` writes atomically via a ``.tmp``
file + ``os.replace()``.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import threading
import time
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentic_mlops.observability.logging import get_logger

logger = get_logger(__name__)

# Increment this when the structure of state.json changes in a
# backwards-incompatible way.  load_state() will refuse to resume runs whose
# stored version is *newer* than this constant.
STATE_SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SchemaVersionError(RuntimeError):
    """Raised when a state.json was written by an incompatible code version."""


class StateBackendError(RuntimeError):
    """The shared state or audit store could not safely complete an operation."""


class WorkflowLockError(StateBackendError):
    """A workflow lease could not be acquired or was lost."""


class CorruptedStateError(RuntimeError):
    """Raised when state.json exists but contains invalid JSON (truncated/corrupted write)."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _decode_state(data: str | bytes) -> dict[str, Any]:
    state = json.loads(data)
    if not isinstance(state, dict):
        raise ValueError("Workflow state must be a JSON object.")
    return state


def _pid_alive(pid: int) -> bool:
    """Return True if a process with the given PID appears to be running."""
    try:
        if sys.platform == "win32":
            import ctypes  # noqa: PLC0415

            PROCESS_QUERY_INFORMATION = 0x0400
            handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_INFORMATION, False, pid)
            if handle:
                ctypes.windll.kernel32.CloseHandle(handle)
                return True
            return False
        # POSIX: signal 0 checks existence without delivering a signal.
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------------------
# StateBackend protocol
# ---------------------------------------------------------------------------


class StateBackend:
    """Structural protocol for workflow state backends.

    Any object that implements all five methods below is a valid backend —
    no explicit inheritance required.
    """

    def read(self, workflow_id: str) -> dict[str, Any] | None:
        """Return the stored state dict, or None if it doesn't exist."""
        raise NotImplementedError

    def write(self, workflow_id: str, state: dict[str, Any]) -> None:
        """Persist *state* for *workflow_id* (create or overwrite)."""
        raise NotImplementedError

    def append_audit(self, workflow_id: str, event: dict[str, Any]) -> None:
        """Append *event* as a single JSON line to the audit log."""
        raise NotImplementedError

    def list_workflows(self) -> list[str]:
        """Return a list of all workflow IDs known to this backend."""
        raise NotImplementedError

    @contextlib.contextmanager
    def acquire_lock(self, workflow_id: str, timeout: float) -> Iterator[None]:
        """Acquire an exclusive lock for *workflow_id*, hold it for the block."""
        raise NotImplementedError
        yield  # make it a generator — subclasses must override


# ---------------------------------------------------------------------------
# LocalStateBackend
# ---------------------------------------------------------------------------


class LocalStateBackend(StateBackend):
    """Filesystem backend — state.json + audit_log.jsonl per workflow run directory."""

    def __init__(self, runs_dir: Path) -> None:
        self._runs_dir = Path(runs_dir)

    # -- internal path helpers ------------------------------------------

    def workflow_dir(self, workflow_id: str) -> Path:
        return self._runs_dir / workflow_id

    def state_path(self, workflow_id: str) -> Path:
        return self.workflow_dir(workflow_id) / "state.json"

    def audit_log_path(self, workflow_id: str) -> Path:
        return self.workflow_dir(workflow_id) / "audit_log.jsonl"

    def _lock_path(self, workflow_id: str) -> Path:
        return self.workflow_dir(workflow_id) / "workflow.lock"

    # -- StateBackend implementation ------------------------------------

    def read(self, workflow_id: str) -> dict[str, Any] | None:
        path = self.state_path(workflow_id)
        try:
            data = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        return _decode_state(data)

    def write(self, workflow_id: str, state: dict[str, Any]) -> None:
        wdir = self.workflow_dir(workflow_id)
        wdir.mkdir(parents=True, exist_ok=True)
        path = self.state_path(workflow_id)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(state, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        os.replace(tmp, path)  # atomic on POSIX; best-effort on Windows

    def append_audit(self, workflow_id: str, event: dict[str, Any]) -> None:
        wdir = self.workflow_dir(workflow_id)
        wdir.mkdir(parents=True, exist_ok=True)
        with self.audit_log_path(workflow_id).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    def list_workflows(self) -> list[str]:
        if not self._runs_dir.exists():
            return []
        return sorted(
            d.name for d in self._runs_dir.iterdir() if d.is_dir() and (d / "state.json").exists()
        )

    @contextlib.contextmanager
    def acquire_lock(self, workflow_id: str, timeout: float) -> Iterator[None]:
        lock_path = self._lock_path(workflow_id)
        self.workflow_dir(workflow_id).mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + timeout

        while True:
            try:
                # O_CREAT | O_EXCL is atomic on all major OS/FS combinations.
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, str(os.getpid()).encode())
                finally:
                    os.close(fd)
                break  # lock acquired
            except FileExistsError:
                # Check whether the existing lock is stale (owner process dead).
                try:
                    pid_str = lock_path.read_text(encoding="utf-8", errors="ignore").strip()
                    if pid_str and not _pid_alive(int(pid_str)):
                        lock_path.unlink(missing_ok=True)
                        continue  # retry immediately
                except (ValueError, OSError):
                    pass

                if time.monotonic() >= deadline:
                    raise WorkflowLockError(
                        f"Could not acquire lock for workflow '{workflow_id}' within "
                        f"{timeout}s. Another process may be running it "
                        f"(lock file: {lock_path})."
                    )
                time.sleep(0.1)

        try:
            yield
        finally:
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# AzureBlobStateBackend
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BlobLeases:
    state: Any
    audit: Any
    lost: threading.Event


_BLOB_LEASE_SECONDS = 60
_BLOB_RENEW_SECONDS = 15
_EMPTY_STATE = b'{"_agentic_mlops_uninitialized":true}'
_EMPTY_META = "agentic_mlops_uninitialized"
_CREATE_CONFLICTS = {"BlobAlreadyExists", "ConditionNotMet", "LeaseIdMissing"}
_LEASE_BUSY = {"LeaseAlreadyPresent", "LeaseIsBreakingAndCannotBeAcquired"}
_LEASE_INVALID = {
    "LeaseIdMissing",
    "LeaseLost",
    "LeaseNotPresentWithBlobOperation",
    "LeaseIdMismatchWithBlobOperation",
}


def _azure_code(exc: Exception) -> str:
    code = getattr(exc, "error_code", "")
    return getattr(code, "value", code) or ""


class AzureBlobStateBackend(StateBackend):
    """Azure Blob state and fenced append-only audit for a single workflow owner.

    Requires `agentic-mlops[azure]`. Existing audit block blobs are rejected,
    not silently converted or replaced; such historical logs must be preserved
    and explicitly migrated by the storage administrator before resuming.
    """

    def __init__(
        self,
        connection_string: str | None = None,
        container_name: str = "",
        *,
        account_url: str | None = None,
        credential: Any = None,
    ) -> None:
        try:
            from azure.core import MatchConditions  # noqa: PLC0415
            from azure.core.exceptions import AzureError  # noqa: PLC0415
            from azure.storage.blob import BlobServiceClient  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "AzureBlobStateBackend requires 'azure-storage-blob'. "
                "Install it with: pip install 'agentic-mlops[azure]'"
            ) from exc

        if (
            not container_name
            or (not connection_string and (not account_url or credential is None))
            or (connection_string and (account_url or credential is not None))
        ):
            raise ValueError(
                "Provide a state container and exactly one Azure Blob credential configuration."
            )
        self._error = AzureError
        self._if_missing = MatchConditions.IfMissing
        self._container_name = container_name
        self._active: ContextVar[dict[str, _BlobLeases]] = ContextVar(
            "azure_state_leases", default={}
        )
        # Do not automatically retry an append or lock acquisition after an
        # ambiguous response. Recovery is explicit rather than replaying writes.
        options = {"connection_timeout": 5, "read_timeout": 10, "retry_total": 0}
        try:
            if connection_string:
                self._svc: Any = BlobServiceClient.from_connection_string(
                    connection_string, **options
                )
            else:
                self._svc = BlobServiceClient(account_url, credential=credential, **options)
            self._container = self._svc.get_container_client(container_name)
            try:
                self._container.get_container_properties()
            except AzureError as exc:
                if _azure_code(exc) != "ContainerNotFound":
                    raise
                try:
                    self._svc.create_container(container_name)
                except AzureError as create_exc:
                    if _azure_code(create_exc) != "ContainerAlreadyExists":
                        raise
        except (AzureError, ValueError) as exc:
            raise StateBackendError(
                "Cannot initialize the Azure workflow state container."
            ) from exc

    def _blob_client(self, workflow_id: str, filename: str) -> Any:
        return self._svc.get_blob_client(
            container=self._container_name, blob=f"{workflow_id}/{filename}"
        )

    def _initialize_blob(self, blob: Any, *, audit: bool) -> None:
        try:
            props = blob.get_blob_properties()
        except self._error as exc:
            if _azure_code(exc) != "BlobNotFound":
                raise
            try:
                if audit:
                    blob.create_append_blob(match_condition=self._if_missing)
                else:
                    blob.upload_blob(_EMPTY_STATE, overwrite=False, metadata={_EMPTY_META: "1"})
            except self._error as create_exc:
                if _azure_code(create_exc) not in _CREATE_CONFLICTS:
                    raise
            props = blob.get_blob_properties()
        expected = "AppendBlob" if audit else "BlockBlob"
        if props.blob_type != expected:
            raise StateBackendError(
                f"Existing Azure {'audit' if audit else 'state'} blob is not a {expected}. "
                "Preserve it and ask the storage administrator to migrate it."
            )

    def _require_lease(self, workflow_id: str) -> _BlobLeases:
        leases = self._active.get().get(workflow_id)
        if leases is None or leases.lost.is_set():
            raise WorkflowLockError(f"No active Azure state lease for workflow '{workflow_id}'.")
        return leases

    def _write_error(
        self, exc: Exception, leases: _BlobLeases, workflow_id: str, action: str
    ) -> StateBackendError:
        if _azure_code(exc) in _LEASE_INVALID:
            leases.lost.set()
            return WorkflowLockError(f"Azure state lease lost for workflow '{workflow_id}'.")
        return StateBackendError(f"Could not {action} Azure workflow state for '{workflow_id}'.")

    def read(self, workflow_id: str) -> dict[str, Any] | None:
        try:
            download = self._blob_client(workflow_id, "state.json").download_blob()
            data = download.readall()
        except self._error as exc:
            if _azure_code(exc) == "BlobNotFound":
                return None
            raise StateBackendError(
                f"Could not read Azure workflow state for '{workflow_id}'."
            ) from exc
        metadata = download.properties.metadata or {}
        if data == _EMPTY_STATE and metadata.get(_EMPTY_META) == "1":
            return None
        return _decode_state(data)

    def write(self, workflow_id: str, state: dict[str, Any]) -> None:
        leases = self._require_lease(workflow_id)
        data = json.dumps(state, indent=2, ensure_ascii=False, default=str).encode("utf-8")
        try:
            self._blob_client(workflow_id, "state.json").upload_blob(
                data, overwrite=True, lease=leases.state.id, metadata={}
            )
        except self._error as exc:
            raise self._write_error(exc, leases, workflow_id, "write") from exc

    def append_audit(self, workflow_id: str, event: dict[str, Any]) -> None:
        leases = self._require_lease(workflow_id)
        line = (json.dumps(event, ensure_ascii=False, default=str) + "\n").encode("utf-8")
        blob = self._blob_client(workflow_id, "audit_log.jsonl")
        try:
            size = blob.get_blob_properties(lease=leases.audit.id).size
            blob.append_block(line, lease=leases.audit.id, appendpos_condition=size)
        except self._error as exc:
            raise self._write_error(exc, leases, workflow_id, "append audit to") from exc

    def list_workflows(self) -> list[str]:
        try:
            ids: set[str] = set()
            for blob in self._container.list_blobs(include=["metadata"]):
                parts = blob.name.split("/", 1)
                if (
                    len(parts) == 2
                    and parts[1] == "state.json"
                    and (blob.metadata or {}).get(_EMPTY_META) != "1"
                ):
                    ids.add(parts[0])
            return sorted(ids)
        except self._error as exc:
            raise StateBackendError("Could not list Azure workflow states.") from exc

    def _release(self, lease: Any | None, workflow_id: str) -> None:
        if lease is not None:
            try:
                lease.release()
            except self._error:
                # Release uses the exact owned lease ID; never break or delete a
                # blob that may now belong to another worker. The lease expires.
                logger.warning(
                    "Could not release own Azure workflow lease", extra={"workflow_id": workflow_id}
                )

    def _renew(self, leases: _BlobLeases, stop: threading.Event, workflow_id: str) -> None:
        while not stop.wait(_BLOB_RENEW_SECONDS):
            try:
                leases.state.renew()
                leases.audit.renew()
            except self._error:
                leases.lost.set()
                logger.warning("Lost Azure workflow lease", extra={"workflow_id": workflow_id})
                return

    @contextlib.contextmanager
    def acquire_lock(self, workflow_id: str, timeout: float) -> Iterator[None]:
        if not math.isfinite(timeout) or timeout < 0:
            raise WorkflowLockError("Azure workflow lock timeout must be finite and non-negative.")
        deadline = time.monotonic() + timeout
        state_blob = self._blob_client(workflow_id, "state.json")
        audit_blob = self._blob_client(workflow_id, "audit_log.jsonl")
        try:
            self._initialize_blob(state_blob, audit=False)
            self._initialize_blob(audit_blob, audit=True)
        except self._error as exc:
            raise StateBackendError(
                f"Could not prepare Azure workflow state for '{workflow_id}'."
            ) from exc
        while True:
            state_lease = None
            try:
                state_lease = state_blob.acquire_lease(lease_duration=_BLOB_LEASE_SECONDS)
                audit_lease = audit_blob.acquire_lease(lease_duration=_BLOB_LEASE_SECONDS)
                break
            except self._error as exc:
                self._release(state_lease, workflow_id)
                if _azure_code(exc) not in _LEASE_BUSY:
                    raise StateBackendError(
                        f"Could not acquire an Azure workflow lease for '{workflow_id}'."
                    ) from exc
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise WorkflowLockError(
                        f"Could not acquire Azure Blob lock for workflow '{workflow_id}' "
                        f"within {timeout}s."
                    ) from exc
                time.sleep(min(0.25, remaining))

        leases = _BlobLeases(state_lease, audit_lease, threading.Event())
        stop = threading.Event()
        heartbeat = threading.Thread(
            target=self._renew, args=(leases, stop, workflow_id), daemon=True
        )
        scope = self._active.set({**self._active.get(), workflow_id: leases})
        try:
            heartbeat.start()
            yield
            if leases.lost.is_set():
                raise WorkflowLockError(f"Azure state lease lost for workflow '{workflow_id}'.")
        finally:
            self._active.reset(scope)
            stop.set()
            if heartbeat.ident is not None:
                heartbeat.join()
            self._release(audit_lease, workflow_id)
            self._release(state_lease, workflow_id)


# ---------------------------------------------------------------------------
# WorkflowStateStore — thin facade
# ---------------------------------------------------------------------------


def _make_local_backend(runs_dir: Path) -> LocalStateBackend:
    return LocalStateBackend(runs_dir)


class WorkflowStateStore:
    """Reads/writes state.json and appends to audit_log.jsonl for one workflow_id.

    Delegates all raw I/O to a ``StateBackend`` (default: ``LocalStateBackend``).
    Exposes ``workflow_dir``, ``state_path``, ``audit_log_path`` as *local*
    filesystem paths — these are used by the orchestrator for artifact
    directories and error messages even when a remote backend is in use (step
    artifacts are always written locally first).
    """

    def __init__(
        self,
        runs_dir: Path,
        workflow_id: str,
        lock_timeout_seconds: float = 30.0,
        backend: StateBackend | None = None,
    ) -> None:
        self.workflow_dir = Path(runs_dir) / workflow_id
        self.state_path = self.workflow_dir / "state.json"
        self.audit_log_path = self.workflow_dir / "audit_log.jsonl"
        self._workflow_id = workflow_id
        self._lock_timeout = lock_timeout_seconds
        self._backend: StateBackend = (
            backend if backend is not None else LocalStateBackend(Path(runs_dir))
        )

    # -- public API ---------------------------------------------------------

    def load_state(self) -> dict[str, Any] | None:
        try:
            state = self._backend.read(self._workflow_id)
        except (json.JSONDecodeError, ValueError) as exc:
            raise CorruptedStateError(
                f"{self.state_path} contains invalid JSON and cannot be loaded. "
                f"The file may have been truncated or corrupted during a previous write. "
                f"Error: {exc}"
            ) from exc
        if state is None:
            return None
        if not isinstance(state, dict):
            raise CorruptedStateError(f"{self.state_path} must contain a JSON object.")
        stored_version = state.get("schema_version", 0)
        if type(stored_version) is not int or stored_version < 0:
            raise CorruptedStateError(f"{self.state_path} has an invalid schema_version.")
        if stored_version > STATE_SCHEMA_VERSION:
            raise SchemaVersionError(
                f"{self.state_path} was written by a newer version of agentic-mlops "
                f"(schema_version={stored_version}); current code supports up to "
                f"schema_version={STATE_SCHEMA_VERSION}. Upgrade agentic-mlops to resume "
                f"this run."
            )
        if stored_version < STATE_SCHEMA_VERSION:
            logger.warning(
                "state.json schema_version=%d is older than current=%d; "
                "loading with best-effort compatibility",
                stored_version,
                STATE_SCHEMA_VERSION,
                extra={"workflow_id": self._workflow_id},
            )
        return state

    def save_state(self, state: dict[str, Any]) -> None:
        state["schema_version"] = STATE_SCHEMA_VERSION
        state["updated_at"] = datetime.now(tz=UTC).isoformat()
        self._backend.write(self._workflow_id, state)

    def append_audit(self, event: dict[str, Any]) -> None:
        event = {**event, "timestamp": datetime.now(tz=UTC).isoformat()}
        self._backend.append_audit(self._workflow_id, event)
        # "message"/"asctime" are reserved LogRecord attribute names — logging
        # a dict that contains one as `extra` raises a KeyError.
        log_extra = {("detail" if k == "message" else k): v for k, v in event.items()}
        logger.info("Workflow audit event", extra=log_extra)

    @contextlib.contextmanager
    def acquire_lock(self, timeout: float | None = None) -> Iterator[None]:
        """Acquire an exclusive lock for this workflow's run directory.

        Raises ``WorkflowLockError`` if the lock cannot be acquired within
        *timeout* seconds (defaults to ``lock_timeout_seconds`` passed to
        ``__init__``).
        """
        t = timeout if timeout is not None else self._lock_timeout
        with self._backend.acquire_lock(self._workflow_id, t):
            yield

    def list_all(self) -> list[str]:
        """Return all workflow IDs known to the backend."""
        return self._backend.list_workflows()
