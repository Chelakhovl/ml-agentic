"""Storage and visibility contracts for the private Model Hub."""

from __future__ import annotations

import io
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import pytest

from agentic_mlops.web.hub_store import HubStore, HubValidationError

_OWNER = 1
_VIEWER = 2
_OTHER = 3


def add(store, owner=_OWNER, **kwargs):
    args = {
        "owner_id": owner,
        "owner_name": f"Member {owner}",
        "name": "Laptop detector",
        "version": "v1",
        "description": "Candidate validation",
        "results": "Validated on 50 samples",
        "license": "Internal test use",
        "original_name": "laptop.onnx",
        "artifact": io.BytesIO(b"test blob"),
    }
    return store.add_model(**{**args, **kwargs})


@pytest.fixture
def store(tmp_path):
    return HubStore(tmp_path / "store", 64, max_account_bytes=128)


def test_created_private_and_artifact_is_stored_under_opaque_id(store):
    # Arbitrary content stays opaque. Neither ONNX nor PyTorch parsing is involved.
    content = b"arbitrary binary payload\x00\xff"
    model = add(store, artifact=io.BytesIO(content), original_name=r"C:\exports\my detector.PT")
    model_id = model["id"]
    assert model["owner_id"] == _OWNER
    assert model["published"] is False and model["can_edit"] is True
    assert model["filename"] == "my-detector.pt"
    assert model["bytes"] == len(content)
    assert model["sha256"] == sha256(content).hexdigest()
    blob = store.artifact_path(model)
    assert blob.name == model_id + ".blob"
    assert blob.read_bytes() == content
    assert store.get_model(model_id, _VIEWER) is None
    assert store.visible_models(_VIEWER, query="Laptop") == []
    assert store.visible_models(_OWNER, mine=True) == [model]
    with pytest.raises(HubValidationError, match="Invalid model ID"):
        store.artifact_path({"id": "not-a-uuid"})


def test_publication_is_authorized_validated_and_first_share_freezes_metadata(store):
    model = add(store, results=" ")
    model_id = model["id"]
    assert not store.set_published(_VIEWER, model_id, True)
    with pytest.raises(HubValidationError, match="test results"):
        store.set_published(_OWNER, model_id, True)
    data = {
        "name": "Laptop detector",
        "version": "v1",
        "description": "Revised",
        "results": "Now tested",
        "license": "Internal use",
    }
    assert not store.update_metadata(_VIEWER, model_id, **data)
    assert store.update_metadata(_OWNER, model_id, **data)
    assert store.set_published(_OWNER, model_id, True)
    assert store.get_model(model_id, _VIEWER)["results"] == "Now tested"
    assert store.get_model(model_id, _VIEWER)["can_edit"] is False
    assert store.get_model(model_id, "") is None
    assert not store.delete_model(_OWNER, model_id)
    assert store.set_published(_OWNER, model_id, False)
    assert not store.visible_models(_VIEWER)
    assert store.get_model(model_id, _OWNER)["can_edit"] is False
    with pytest.raises(HubValidationError, match="previously published"):
        store.update_metadata(_OWNER, model_id, **data)
    assert store.set_published(_OWNER, model_id, True)


def test_interactions_require_publish_and_restrict_author_and_one_vote(store):
    model_id = add(store)["id"]
    assert not store.rate(model_id, _VIEWER, 3)
    assert not store.add_comment(model_id, _VIEWER, "Reviewer", "Note")
    assert store.my_rating(model_id, _VIEWER) is None
    assert store.set_published(_OWNER, model_id, True)
    assert not store.rate(model_id, _OWNER, 4)
    assert store.rate(model_id, _VIEWER, 3)
    assert store.rate(model_id, _VIEWER, 5)
    assert store.rate(model_id, _OTHER, 2)
    assert store.my_rating(model_id, _VIEWER) == 5
    row = store.visible_models(_VIEWER)[0]
    assert row["rating_count"] == 2
    assert row["rating_average"] == 3.5
    for invalid in (True, 0, 6, 2.5, "2"):
        with pytest.raises(HubValidationError, match="Rating"):
            store.rate(model_id, _VIEWER, invalid)
    assert store.add_comment(model_id, _VIEWER, "Reviewer", "Looks good.\nCheck held-out defects.")
    comment = store.comments(model_id, _OTHER)[0]
    assert comment["author_id"] == _VIEWER and comment["author_name"] == "Reviewer"
    assert not store.delete_comment(model_id, comment["id"], _OWNER)
    assert not store.delete_comment(model_id, comment["id"], _OTHER)
    assert store.set_published(_OWNER, model_id, False)
    assert store.comments(model_id, _OTHER) == []
    assert store.my_rating(model_id, _VIEWER) is None
    assert not store.rate(model_id, _VIEWER, 2)
    assert not store.add_comment(model_id, _VIEWER, "Reviewer", "Another note")
    assert store.set_published(_OWNER, model_id, True)
    assert store.delete_comment(model_id, comment["id"], _VIEWER)
    assert store.comments(model_id, _OTHER) == []
    assert store.my_rating(model_id, _VIEWER) == 5


def test_upload_limit_duplicate_empty_and_io_errors_leave_no_partial_files(store):
    streamer = io.BytesIO(b"x" * 100)
    with pytest.raises(HubValidationError, match="upload limit"):
        add(store, artifact=streamer)
    assert streamer.tell() == store.max_model_bytes + 1
    with pytest.raises(HubValidationError, match="empty"):
        add(store, artifact=io.BytesIO())
    with pytest.raises(HubValidationError, match="Use a .onnx"):
        add(store, original_name="archive.zip")

    class FailedRead(io.BytesIO):
        def read(self, size=-1):
            if self.tell():
                raise OSError("read interrupted")
            return super().read(8)

    with pytest.raises(OSError, match="read interrupted"):
        add(store, artifact=FailedRead(b"a" * 16))
    assert not list(store.artifacts.iterdir())
    assert not store.visible_models(_OWNER)
    first = add(store)
    with pytest.raises(HubValidationError, match="name and version"):
        add(store, name="LAPTOP DETECTOR", version="V1")
    assert list(store.artifacts.iterdir()) == [store.artifact_path(first)]


def test_owner_quota_is_atomic_and_private_delete_frees_space(tmp_path):
    store = HubStore(tmp_path / "store", 10, max_account_bytes=10)

    def upload(version):
        try:
            return add(store, version=version, artifact=io.BytesIO(b"123456"))
        except HubValidationError as error:
            assert "storage quota" in str(error)
            return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        winners = [m for m in executor.map(upload, ["a", "b"]) if m]
    assert len(winners) == 1
    assert len(list(store.artifacts.iterdir())) == 1
    other = add(store, owner=_OTHER, artifact=io.BytesIO(b"123456"))
    first = winners[0]
    assert not store.delete_model(_OTHER, first["id"])
    assert store.delete_model(_OWNER, first["id"])
    assert not store.artifact_path(first).exists()
    assert upload("c") is not None
    assert store.get_model(other["id"], _OTHER) is not None


def test_delete_cascades_interactions_only_after_unpublishing(store):
    model = add(store)
    model_id = model["id"]
    assert store.set_published(_OWNER, model_id, True)
    assert store.rate(model_id, _VIEWER, 5)
    assert store.add_comment(model_id, _VIEWER, "Reviewer", "Helpful")
    assert not store.delete_model(_OWNER, model_id)
    assert store.set_published(_OWNER, model_id, False)
    assert store.delete_model(_OWNER, model_id)
    assert store.get_model(model_id, _OWNER) is None
    assert not store.artifact_path(model).exists()
    with sqlite3.connect(store.db_path) as db:
        assert db.execute("SELECT count(*) FROM ratings").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM comments").fetchone()[0] == 0


def test_search_is_literal_and_paginated_with_visibility_attached(store):
    private = add(store, name="50% candidate")
    visible = add(store, owner=_OTHER, name="50% reference")
    add(store, name="500 detector")
    assert store.set_published(_OTHER, visible["id"], True)
    assert [m["id"] for m in store.visible_models(_VIEWER, query="50%")] == [visible["id"]]
    assert [m["id"] for m in store.visible_models(_OWNER, query="50%", mine=True)] == [
        private["id"]
    ]
    assert not store.visible_models(_VIEWER, query="50%", offset=1)
    assert not store.visible_models("")
