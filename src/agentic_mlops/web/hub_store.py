"""Private, on-disk model catalog. Model files are opaque download attachments."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from uuid import uuid4

DEFAULT_MAX_MODEL_BYTES = 100 * 1024 * 1024
DEFAULT_MAX_ACCOUNT_BYTES = 1024 * 1024 * 1024
Identity = int | str
_ALLOWED_SUFFIXES = frozenset({".onnx", ".safetensors", ".pt"})
_OPAQUE_ID = re.compile(r"[0-9a-f]{32}")
_DOWNLOAD_STEM = re.compile(r"[^a-zA-Z0-9_-]+")
_BLOCK_BYTES = 1024 * 1024

_SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    owner_id INTEGER NOT NULL,
    owner_name TEXT NOT NULL,
    name TEXT NOT NULL COLLATE NOCASE,
    version TEXT NOT NULL COLLATE NOCASE,
    description TEXT NOT NULL,
    results TEXT NOT NULL,
    license TEXT NOT NULL,
    filename TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes > 0),
    sha256 TEXT NOT NULL,
    published INTEGER NOT NULL DEFAULT 0 CHECK (published IN (0, 1)),
    ever_published INTEGER NOT NULL DEFAULT 0 CHECK (ever_published IN (0, 1)),
    created_at TEXT NOT NULL,
    UNIQUE (owner_id, name, version)
);
CREATE INDEX IF NOT EXISTS models_owner_created ON models(owner_id, created_at DESC);
CREATE INDEX IF NOT EXISTS models_public_created ON models(published, created_at DESC);
CREATE TABLE IF NOT EXISTS ratings (
    model_id TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    viewer_id INTEGER NOT NULL,
    score INTEGER NOT NULL CHECK (score BETWEEN 1 AND 5),
    PRIMARY KEY (model_id, viewer_id)
);
CREATE TABLE IF NOT EXISTS comments (
    id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    author_id INTEGER NOT NULL,
    author_name TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS comments_model_created ON comments(model_id, created_at);
CREATE TABLE IF NOT EXISTS hub_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS bridge_imports (
    handoff_id TEXT PRIMARY KEY,
    model_id TEXT UNIQUE NOT NULL,
    provenance TEXT NOT NULL
);
"""
_MODELS = """
SELECT m.id, m.owner_id, m.owner_name, m.name, m.version, m.description, m.results,
       m.license, m.filename, m.size_bytes AS bytes, m.sha256, m.published,
       m.ever_published, m.created_at,
       (SELECT AVG(r.score) FROM ratings r WHERE r.model_id = m.id) AS rating_average,
       (SELECT COUNT(*) FROM ratings r WHERE r.model_id = m.id) AS rating_count
FROM models m
"""


class HubValidationError(ValueError):
    """A user-supplied catalog item or action did not meet validation requirements."""


ValidationError = HubValidationError


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _clean(value: str, field: str, limit: int, *, required: bool, multiline: bool = False) -> str:
    if not isinstance(value, str):
        raise HubValidationError(f"{field} must be text.")
    value = value.replace("\r\n", "\n").replace("\r", "\n").strip()
    allowed = "\n\t" if multiline else ""
    if any(
        (ord(char) < 32 or 127 <= ord(char) <= 159 or 0xD800 <= ord(char) <= 0xDFFF)
        and char not in allowed
        for char in value
    ):
        raise HubValidationError(f"{field} contains unsupported characters.")
    if not value and required:
        raise HubValidationError(f"{field} is required.")
    if len(value) > limit:
        raise HubValidationError(f"{field} must have at most {limit} characters.")
    return value


def _metadata(
    name: str, version: str, description: str, results: str, license: str
) -> tuple[str, str, str, str, str]:
    return (
        _clean(name, "Model name", 120, required=True),
        _clean(version, "Version", 60, required=True),
        _clean(description, "Description", 4000, required=False, multiline=True),
        _clean(results, "Test results", 6000, required=False, multiline=True),
        _clean(license, "License or usage terms", 1000, required=False, multiline=True),
    )


def _download_filename(original_name: str) -> str:
    # Multipart names can come from Windows or POSIX. Keep only a bounded, ASCII filename.
    if not isinstance(original_name, str):
        raise HubValidationError("Artifact filename is required.")
    name = PurePosixPath(original_name.replace("\\", "/")).name
    suffix = Path(name).suffix.lower()
    if suffix not in _ALLOWED_SUFFIXES:
        raise HubValidationError("Use a .onnx, .safetensors, or .pt artifact.")
    stem = _DOWNLOAD_STEM.sub("-", name[: -len(suffix)]).strip("-_")[:96].rstrip("-_")
    return f"{stem or 'model'}{suffix}"


def _model_dict(row: sqlite3.Row, viewer_id: Identity) -> dict:
    result = dict(row)
    result["published"] = bool(result["published"])
    first_publication_pending = not result.pop("ever_published")
    result["can_edit"] = str(result["owner_id"]) == str(viewer_id) and first_publication_pending
    return result


def _like_escape(query: str) -> str:
    return query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class HubStore:
    """SQLite metadata and attachment-only storage for a trusted single-node operator."""

    def __init__(
        self,
        root: Path,
        max_model_bytes: int = DEFAULT_MAX_MODEL_BYTES,
        *,
        max_account_bytes: int = DEFAULT_MAX_ACCOUNT_BYTES,
    ):
        if type(max_model_bytes) is not int or max_model_bytes < 1:
            raise ValueError("max_model_bytes must be a positive integer.")
        if type(max_account_bytes) is not int or max_account_bytes < 1:
            raise ValueError("max_account_bytes must be a positive integer.")
        self.root = Path(root).resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir(mode=0o700, exist_ok=True)
        self.db_path = self.root / ".model-hub.sqlite3"
        self.max_model_bytes = max_model_bytes
        self.max_account_bytes = max_account_bytes
        # sqlite3 creates a database using the umask. This directory is private by
        # default; still request owner-only permissions for a newly created database.
        if not self.db_path.exists():
            try:
                self.db_path.touch(mode=0o600, exist_ok=False)
            except FileExistsError:
                pass
        with closing(self._connect()) as db, db:
            db.executescript(_SCHEMA)
            db.execute("INSERT OR IGNORE INTO hub_meta VALUES ('installation', ?)", (uuid4().hex,))
            self.installation_id = db.execute(
                "SELECT value FROM hub_meta WHERE key = 'installation'"
            ).fetchone()[0]

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def add_model(
        self,
        owner_id: Identity,
        owner_name: str,
        name: str,
        version: str,
        description: str,
        results: str,
        license: str,
        artifact: BinaryIO,
        original_name: str,
        *,
        bridge_id: str | None = None,
        provenance: dict | None = None,
        expected_sha256: str | None = None,
    ) -> dict:
        """Add one private model; copy its bytes once and never open it as a model."""
        if type(owner_id) is int and owner_id > 0:
            pass
        elif isinstance(owner_id, str):
            owner_id = _clean(owner_id, "Owner ID", 254, required=True)
        else:
            raise HubValidationError("Owner ID must be a nonempty identity.")
        owner_name = _clean(owner_name, "Owner name", 160, required=True)
        fields = _metadata(name, version, description, results, license)
        filename = _download_filename(original_name)
        if bridge_id:
            with closing(self._connect()) as db:
                receipt = db.execute(
                    "SELECT model_id FROM bridge_imports WHERE handoff_id = ?", (bridge_id,)
                ).fetchone()
            if receipt:
                original = self.get_model(receipt["model_id"], owner_id)
                if original and str(original["owner_id"]) == str(owner_id):
                    return original
                raise HubValidationError("This handoff already imported a draft.")
        model_id = uuid4().hex
        target = self.artifact_path({"id": model_id})
        temporary: Path | None = None
        moved = False
        size = 0
        digest = hashlib.sha256()
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.artifacts, prefix=".pending-", delete=False
            ) as f:
                temporary = Path(f.name)
                while True:
                    # Read no more than one byte beyond the allowance, independent of total size.
                    block = artifact.read(min(_BLOCK_BYTES, self.max_model_bytes - size + 1))
                    if not isinstance(block, bytes):
                        raise HubValidationError("Artifact must be a binary file.")
                    if not block:
                        break
                    size += len(block)
                    if size > self.max_model_bytes:
                        raise HubValidationError(
                            f"Artifact exceeds the {self.max_model_bytes:,}-byte upload limit."
                        )
                    f.write(block)
                    digest.update(block)
                if not size:
                    raise HubValidationError("Artifact is empty.")
                f.flush()
                os.fsync(f.fileno())

            if expected_sha256 and digest.hexdigest() != expected_sha256:
                raise HubValidationError(
                    "The staged artifact does not match its verified fingerprint."
                )
            with closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                used = db.execute(
                    "SELECT COALESCE(SUM(size_bytes), 0) FROM models WHERE owner_id = ?",
                    (owner_id,),
                ).fetchone()[0]
                if used + size > self.max_account_bytes:
                    raise HubValidationError(
                        f"Your model storage quota is {self.max_account_bytes:,} bytes."
                    )
                db.execute(
                    "INSERT INTO models(id, owner_id, owner_name, name, version, description,"
                    "results, license, filename, size_bytes, sha256, created_at)"
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        model_id,
                        owner_id,
                        owner_name,
                        *fields,
                        filename,
                        size,
                        digest.hexdigest(),
                        _utc_now(),
                    ),
                )
                if bridge_id:
                    db.execute(
                        "INSERT INTO bridge_imports(handoff_id, model_id, provenance) "
                        "VALUES(?, ?, ?)",
                        (bridge_id, model_id, json.dumps(provenance, allow_nan=False)),
                    )
                os.replace(temporary, target)
                moved = True
        except sqlite3.IntegrityError as exc:
            if moved:
                target.unlink(missing_ok=True)
            raise HubValidationError(
                "You already have a model with this name and version."
            ) from exc
        except BaseException:
            if moved:
                target.unlink(missing_ok=True)
            raise
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        result = self.get_model(model_id, owner_id)
        assert result is not None
        return result

    def import_provenance(self, model_id: str, owner_id: Identity) -> dict | None:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT i.provenance FROM bridge_imports i JOIN models m ON m.id = i.model_id "
                "WHERE m.id = ? AND m.owner_id = ?",
                (model_id, owner_id),
            ).fetchone()
            return json.loads(row["provenance"]) if row else None

    def artifact_path(self, row: dict) -> Path:
        """Resolve an authorized database row to its opaque blob; no filename is trusted."""
        model_id = row.get("id")
        if not isinstance(model_id, str) or not _OPAQUE_ID.fullmatch(model_id):
            raise HubValidationError("Invalid model ID.")
        return self.artifacts / f"{model_id}.blob"

    def get_model(self, model_id: str, viewer_id: Identity) -> dict | None:
        if not viewer_id:
            return None
        with closing(self._connect()) as db:
            row = db.execute(
                _MODELS + " WHERE m.id = ? AND (m.published = 1 OR m.owner_id = ?)",
                (model_id, viewer_id),
            ).fetchone()
        return _model_dict(row, viewer_id) if row else None

    def visible_models(
        self,
        viewer_id: Identity,
        *,
        mine: bool = False,
        query: str = "",
        offset: int = 0,
        limit: int = 24,
    ) -> list[dict]:
        if not viewer_id:
            return []
        query = _clean(query, "Search query", 200, required=False)
        if type(offset) is not int or not 0 <= offset <= 1_000_000:
            raise HubValidationError("Invalid page offset.")
        if type(limit) is not int or not 1 <= limit <= 200:
            raise HubValidationError("Invalid page size.")
        where = " WHERE m.owner_id = ?" if mine else " WHERE m.published = 1"
        args: list[str | int] = [viewer_id] if mine else []
        if query:
            fields = ("name", "version", "description", "owner_name")
            where += (
                " AND (" + " OR ".join(f"m.{field} LIKE ? ESCAPE '\\'" for field in fields) + ")"
            )
            args.extend([f"%{_like_escape(query)}%"] * len(fields))
        args.extend([limit, offset])
        with closing(self._connect()) as db:
            rows = db.execute(
                _MODELS + where + " ORDER BY m.created_at DESC, m.id DESC LIMIT ? OFFSET ?", args
            ).fetchall()
        return [_model_dict(row, viewer_id) for row in rows]

    @staticmethod
    def _require_publication_fields(description: str, results: str, license: str) -> None:
        if not (description and results and license):
            raise HubValidationError("Add a description, test results and usage terms to publish.")

    def set_published(self, owner_id: Identity, model_id: str, published: bool) -> bool:
        if type(published) is not bool:
            raise HubValidationError("Publication status must be true or false.")
        if not owner_id:
            return False
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT description, results, license FROM models WHERE id = ? AND owner_id = ?",
                (model_id, owner_id),
            ).fetchone()
            if not row:
                return False
            if published:
                self._require_publication_fields(*row)
            db.execute(
                "UPDATE models SET published = ?, ever_published = MAX(ever_published, ?)"
                " WHERE id = ?",
                (int(published), int(published), model_id),
            )
        return True

    def update_metadata(
        self,
        owner_id: Identity,
        model_id: str,
        *,
        name: str,
        version: str,
        description: str,
        results: str,
        license: str,
    ) -> bool:
        """Edit an owned record without replacing the file, checksum or visibility."""
        if not owner_id:
            return False
        try:
            with closing(self._connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute(
                    "SELECT ever_published FROM models WHERE id = ? AND owner_id = ?",
                    (model_id, owner_id),
                ).fetchone()
                if not row:
                    return False
                fields = _metadata(name, version, description, results, license)
                if row["ever_published"]:
                    raise HubValidationError(
                        "A previously published model version cannot be edited."
                    )
                db.execute(
                    "UPDATE models SET name = ?, version = ?, description = ?, results = ?, "
                    "license = ? WHERE id = ?",
                    (*fields, model_id),
                )
        except sqlite3.IntegrityError as exc:
            raise HubValidationError(
                "You already have a model with this name and version."
            ) from exc
        return True

    def delete_model(self, owner_id: Identity, model_id: str) -> bool:
        """Delete an owned private item and its ratings, comments and blob."""
        if not owner_id:
            return False
        with closing(self._connect()) as db, db:
            removed = db.execute(
                "DELETE FROM models WHERE owner_id = ? AND id = ? AND published = 0",
                (owner_id, model_id),
            ).rowcount
        if removed:
            self.artifact_path({"id": model_id}).unlink(missing_ok=True)
        return bool(removed)

    def rate(self, model_id: str, viewer_id: Identity, score: int) -> bool:
        if type(score) is not int or not 1 <= score <= 5:
            raise HubValidationError("Rating must be a whole number from 1 to 5.")
        if not viewer_id:
            return False
        with closing(self._connect()) as db, db:
            changed = db.execute(
                "INSERT INTO ratings(model_id, viewer_id, score)"
                " SELECT id, ?, ? FROM models WHERE id = ? AND published = 1 AND owner_id != ?"
                " ON CONFLICT(model_id, viewer_id) DO UPDATE SET score = excluded.score",
                (viewer_id, score, model_id, viewer_id),
            ).rowcount
        return bool(changed)

    def my_rating(self, model_id: str, viewer_id: Identity) -> int | None:
        if not viewer_id:
            return None
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT r.score FROM ratings r JOIN models m ON m.id = r.model_id"
                " WHERE r.model_id = ? AND r.viewer_id = ? AND m.published = 1",
                (model_id, viewer_id),
            ).fetchone()
        return int(row["score"]) if row else None

    def add_comment(self, model_id: str, viewer_id: Identity, viewer_name: str, body: str) -> bool:
        if not viewer_id:
            return False
        viewer_name = _clean(viewer_name, "Author name", 160, required=True)
        body = _clean(body, "Comment", 2000, required=True, multiline=True)
        with closing(self._connect()) as db, db:
            inserted = db.execute(
                "INSERT INTO comments(id, model_id, author_id, author_name, body, created_at)"
                " SELECT ?, id, ?, ?, ?, ? FROM models WHERE id = ? AND published = 1",
                (uuid4().hex, viewer_id, viewer_name, body, _utc_now(), model_id),
            ).rowcount
        return bool(inserted)

    def comments(self, model_id: str, viewer_id: Identity) -> list[dict]:
        if not viewer_id:
            return []
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT c.*, c.author_id AS viewer_id, c.author_name AS viewer_name"
                " FROM comments c JOIN models m ON c.model_id = m.id"
                " WHERE c.model_id = ? AND (m.published = 1 OR m.owner_id = ?)"
                " ORDER BY c.created_at ASC, c.id ASC",
                (model_id, viewer_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_comment(self, model_id: str, comment_id: str, viewer_id: Identity) -> bool:
        if not viewer_id:
            return False
        with closing(self._connect()) as db, db:
            removed = db.execute(
                "DELETE FROM comments WHERE model_id = ? AND id = ? AND author_id = ?",
                (model_id, comment_id, viewer_id),
            ).rowcount
        return bool(removed)
