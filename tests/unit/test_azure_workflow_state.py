"""Azure Blob state contract against deterministic SDK doubles, no network."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from agentic_mlops.cli.main import app
from agentic_mlops.contracts.orchestrator import OrchestratorOutput, OrchestratorStatus
from agentic_mlops.integrations.workflow_state_store import (
    AzureBlobStateBackend,
    CorruptedStateError,
    StateBackendError,
    WorkflowLockError,
    WorkflowStateStore,
)


class AzureFailure(Exception):
    def __init__(self, error_code):
        self.error_code = error_code


class Lease:
    def __init__(self, blob, identifier):
        self.blob = blob
        self.id = identifier

    def renew(self):
        self.blob.guard(self.id)
        self.blob.renews += 1
        self.blob.until = self.blob.service.now + 60

    def release(self):
        self.blob.guard(self.id)
        self.blob.owner = None
        self.blob.releases.append(self.id)


class Blob:
    def __init__(self, service, name):
        self.service = service
        self.name = name
        self.data = None
        self.kind = None
        self.metadata = {}
        self.owner = None
        self.until = 0
        self.renews = 0
        self.releases = []
        self.read_error = None
        self.append_error = None
        self.acquire_error = None

    @property
    def active(self):
        return self.owner if self.service.now < self.until else None

    def guard(self, lease):
        if lease != self.active:
            raise AzureFailure("LeaseIdMismatchWithBlobOperation")

    def upload_blob(self, data, *, overwrite, metadata, lease=None):
        if self.data is not None and not overwrite:
            raise AzureFailure("BlobAlreadyExists")
        self.guard(lease)
        self.data, self.kind, self.metadata = data, "BlockBlob", dict(metadata)

    def create_append_blob(self, *, match_condition):
        assert match_condition == "IfMissing"
        if self.data is not None:
            raise AzureFailure("ConditionNotMet")
        self.data, self.kind = b"", "AppendBlob"

    def get_blob_properties(self, *, lease=None):
        if self.data is None:
            raise AzureFailure("BlobNotFound")
        if lease is not None:
            self.guard(lease)
        return SimpleNamespace(
            name=self.name,
            metadata=self.metadata,
            blob_type=self.kind,
            size=len(self.data),
        )

    def download_blob(self):
        if self.read_error is not None:
            raise AzureFailure(self.read_error)
        return SimpleNamespace(properties=self.get_blob_properties(), readall=lambda: self.data)

    def append_block(self, line, *, lease, appendpos_condition):
        self.guard(lease)
        assert self.kind == "AppendBlob" and appendpos_condition == len(self.data)
        if self.append_error is not None:
            raise AzureFailure(self.append_error)
        self.data += line

    def acquire_lease(self, *, lease_duration):
        assert lease_duration == 60
        if self.acquire_error is not None:
            raise AzureFailure(self.acquire_error)
        if self.active is not None:
            raise AzureFailure("LeaseAlreadyPresent")
        if self.data is None:
            raise AzureFailure("BlobNotFound")
        self.service.leases += 1
        self.owner = f"lease-{self.service.leases}"
        self.until = self.service.now + lease_duration
        return Lease(self, self.owner)


class Service:
    def __init__(self):
        self.now = 0
        self.leases = 0
        self.blobs = {}
        self.container_present = True
        self.container_creates = 0
        self.container_error = None
        self.list_error = None

    def get_container_client(self, name):
        assert name == "workflow-state"
        return self

    def get_container_properties(self):
        if self.container_error:
            raise AzureFailure(self.container_error)
        if not self.container_present:
            raise AzureFailure("ContainerNotFound")

    def create_container(self, name):
        assert name == "workflow-state"
        self.container_creates += 1
        self.container_present = True

    def get_blob_client(self, *, container, blob):
        assert container == "workflow-state"
        return self.blobs.setdefault(blob, Blob(self, blob))

    def list_blobs(self, *, include):
        assert include == ["metadata"]
        if self.list_error:
            raise AzureFailure(self.list_error)
        return [row.get_blob_properties() for row in self.blobs.values() if row.data is not None]


@pytest.fixture
def azure_sdk(monkeypatch):
    svc = Service()

    class BlobServiceClient:
        def __new__(cls, account_url, *, credential, **kwargs):
            assert account_url == "https://fake.blob.core.windows.net"
            assert credential == "fake-credential"
            assert kwargs["retry_total"] == 0
            return svc

        @classmethod
        def from_connection_string(cls, connection_string, **kwargs):
            assert connection_string == "fake-string"
            assert kwargs["retry_total"] == 0
            return svc

    monkeypatch.setitem(
        sys.modules,
        "azure.storage.blob",
        SimpleNamespace(
            BlobServiceClient=BlobServiceClient,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "azure.core",
        SimpleNamespace(
            MatchConditions=SimpleNamespace(IfMissing="IfMissing"),
        ),
    )
    monkeypatch.setitem(
        sys.modules, "azure.core.exceptions", SimpleNamespace(AzureError=AzureFailure)
    )
    return svc


def _create():
    return AzureBlobStateBackend("fake-string", "workflow-state")


def test_leases_fence_actual_blobs_and_sentinel_is_not_a_run(azure_sdk):
    backend = _create()
    assert backend.read("job") is None
    with pytest.raises(WorkflowLockError):
        backend.write("job", {"status": "running"})
    with pytest.raises(WorkflowLockError):
        backend.append_audit("job", {"event": "ignored"})
    with backend.acquire_lock("job", 0):
        assert backend.read("job") is None and backend.list_workflows() == []
        backend.write("job", {"status": "running"})
        backend.append_audit("job", {"event": "start"})
        backend.append_audit("job", {"event": "complete"})
        assert backend.read("job") == {"status": "running"}
        assert backend.list_workflows() == ["job"]
        assert azure_sdk.blobs["job/audit_log.jsonl"].data.splitlines() == [
            b'{"event": "start"}',
            b'{"event": "complete"}',
        ]
    assert len(azure_sdk.blobs) == 2
    assert all(blob.active is None and len(blob.releases) == 1 for blob in azure_sdk.blobs.values())


def test_contention_never_releases_other_owner_and_stale_owner_cant_write(azure_sdk):
    original, contender = _create(), _create()
    initial = original.acquire_lock("job", 0)
    initial.__enter__()
    try:
        before = {key: blob.active for key, blob in azure_sdk.blobs.items()}
        with pytest.raises(WorkflowLockError), contender.acquire_lock("job", 0):
            pytest.fail("A second worker entered")
        assert {key: blob.active for key, blob in azure_sdk.blobs.items()} == before
        assert not any(blob.releases for blob in azure_sdk.blobs.values())

        azure_sdk.now = 61
        with contender.acquire_lock("job", 0):
            new_owner = {key: blob.active for key, blob in azure_sdk.blobs.items()}
            for op in (
                lambda: original.write("job", {"status": "stale"}),
                lambda: original.append_audit("job", {"event": "stale"}),
            ):
                with pytest.raises(WorkflowLockError):
                    op()
            with pytest.raises(WorkflowLockError, match="lost"):
                initial.__exit__(None, None, None)
            assert {key: blob.active for key, blob in azure_sdk.blobs.items()} == new_owner
            assert not any(blob.releases for blob in azure_sdk.blobs.values())
            contender.write("job", {"status": "current"})
            contender.append_audit("job", {"event": "current"})
        assert original.read("job") == {"status": "current"}
    finally:
        initial.__exit__(None, None, None)


def test_partial_contention_only_releases_acquired_state_lease(azure_sdk):
    backend = _create()
    audit = azure_sdk.get_blob_client(container="workflow-state", blob="job/audit_log.jsonl")
    audit.create_append_blob(match_condition="IfMissing")
    external = audit.acquire_lease(lease_duration=60)
    with pytest.raises(WorkflowLockError), backend.acquire_lock("job", 0):
        pytest.fail("partial acquisition is not valid ownership")
    assert audit.active == external.id and audit.releases == []
    assert azure_sdk.blobs["job/state.json"].active is None


def test_heartbeat_renews_both_blobs(azure_sdk, monkeypatch):
    monkeypatch.setattr(
        "agentic_mlops.integrations.workflow_state_store._BLOB_RENEW_SECONDS",
        0.01,
    )
    backend = _create()
    renewed = threading.Event()
    old_renew = Lease.renew

    def observe_renew(self):
        old_renew(self)
        if self.blob.kind == "AppendBlob":
            renewed.set()

    monkeypatch.setattr(Lease, "renew", observe_renew)
    with backend.acquire_lock("job", 0):
        assert renewed.wait(1)
        assert all(blob.renews > 0 for blob in azure_sdk.blobs.values())


def test_fail_closed_for_permissions_corruption_and_legacy_log(azure_sdk, tmp_path: Path):
    backend = _create()
    store = WorkflowStateStore(tmp_path, "job", backend=backend)
    state = azure_sdk.get_blob_client(container="workflow-state", blob="job/state.json")
    state.read_error = "AuthorizationPermissionMismatch"
    with pytest.raises(StateBackendError, match="read"):
        store.load_state()
    state.read_error = None
    for invalid in (b"broken", b"null", b"[]", b'{"schema_version": false}'):
        state.data = invalid
        with pytest.raises(CorruptedStateError):
            store.load_state()
    azure_sdk.list_error = "AuthorizationFailure"
    with pytest.raises(StateBackendError, match="list"):
        backend.list_workflows()
    state.kind = "BlockBlob"
    legacy = azure_sdk.get_blob_client(container="workflow-state", blob="job/audit_log.jsonl")
    legacy.data, legacy.kind = b"historical audit", "BlockBlob"
    with pytest.raises(StateBackendError, match="Preserve"), backend.acquire_lock("job", 0):
        pytest.fail("legacy block blob must be preserved")
    assert legacy.data == b"historical audit"


def test_audit_permission_denial_propagates_without_overwrite(azure_sdk):
    backend = _create()
    with backend.acquire_lock("job", 0):
        backend.append_audit("job", {"event": "old"})
        audit = azure_sdk.blobs["job/audit_log.jsonl"]
        audit.append_error = "AuthorizationPermissionMismatch"
        with pytest.raises(StateBackendError, match="append audit"):
            backend.append_audit("job", {"event": "new"})
        assert audit.data == b'{"event": "old"}\n'


def test_preauthorized_container_not_created_and_identity_auth_supported(azure_sdk):
    AzureBlobStateBackend(
        container_name="workflow-state",
        account_url="https://fake.blob.core.windows.net",
        credential="fake-credential",
    )
    assert azure_sdk.container_creates == 0
    azure_sdk.container_present = False
    _create()
    assert azure_sdk.container_creates == 1
    azure_sdk.container_error = "AuthorizationFailure"
    with pytest.raises(StateBackendError, match="initialize"):
        _create()
    assert azure_sdk.container_creates == 1


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], ("azure_blob", "my-yaml-container")),
        (["--state-backend", "local"], ("local", "my-yaml-container")),
        (["--state-blob-container", "cli-container"], ("azure_blob", "cli-container")),
    ],
)
def test_run_workflow_cli_preserves_yaml_state_backend(monkeypatch, tmp_path, options, expected):
    from agentic_mlops.workflows.orchestrator import OrchestratorWorkflow

    config = tmp_path / "run.yaml"
    config.write_text("state_backend: azure_blob\nstate_blob_container: my-yaml-container\n")
    observed = []

    def fake_run(self, inp):
        observed.append((inp.state_backend, inp.state_blob_container))
        return OrchestratorOutput(
            success=True, status=OrchestratorStatus.COMPLETED, message="done", steps=[]
        )

    monkeypatch.setattr(OrchestratorWorkflow, "run", fake_run)
    result = CliRunner().invoke(
        app,
        [
            "run-workflow",
            "--workflow-id",
            "azure-state-test",
            "--config",
            str(config),
            "--format",
            "json",
            *options,
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "completed"
    assert observed == [expected]


def test_storage_sdk_serializes_fencing_headers_without_sending_requests():
    sdk = pytest.importorskip("azure.storage.blob")
    from azure.core import MatchConditions

    blob = sdk.BlobClient(
        "https://fake.blob.core.windows.net",
        container_name="workflow-state",
        blob_name="job/audit_log.jsonl",
    )
    lease_id = "37ed3959-2ec2-4358-a763-645899cf9c85"
    requests = []

    class Captured(Exception):
        pass

    def record(req):
        requests.append(req.http_request.headers)
        raise Captured

    with pytest.raises(Captured):
        blob.create_append_blob(match_condition=MatchConditions.IfMissing, raw_request_hook=record)
    assert requests.pop()["If-None-Match"] == "*"
    with pytest.raises(Captured):
        blob.append_block(
            b"line",
            lease=lease_id,
            appendpos_condition=100,
            raw_request_hook=record,
        )
    headers = requests.pop()
    assert headers["x-ms-lease-id"] == lease_id
    assert headers["x-ms-blob-condition-appendpos"] == "100"
    with pytest.raises(Captured):
        blob.upload_blob(b"state", overwrite=True, lease=lease_id, raw_request_hook=record)
    assert requests.pop()["x-ms-lease-id"] == lease_id
