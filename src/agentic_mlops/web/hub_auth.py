"""SQLite-backed invite registration and revocable model hub sessions."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import TypedDict

SESSION_COOKIE = "ml_agentic_hub_session"
SESSION_SECONDS = 12 * 60 * 60
_LOGIN_WINDOW_SECONDS = 10 * 60
_LOGIN_IP_LIMIT = 30
_LOGIN_ACCOUNT_LIMIT = 8
_REGISTER_LIMIT = 12
_KDF_ITERATIONS = 600_000
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{2,31}")
_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")


class HubUser(TypedDict):
    id: int
    name: str


class AuthError(ValueError):
    """Expected authentication/form error with a non-sensitive browser message."""

    def __init__(self, status: int, message: str, *, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


def _derive(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _KDF_ITERATIONS)


def _digest(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


class HubAuth:
    """A shared invite opens registration; each account has independent credentials."""

    def __init__(self, db_path: Path, invite_code: str) -> None:
        if not invite_code.strip() or len(invite_code) > 256:
            raise ValueError("Configure a nonempty hub invite code of at most 256 characters.")
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._invite_digest = _digest(invite_code)
        with closing(self._connect()) as db, db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS hub_users (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    name_key TEXT NOT NULL UNIQUE,
                    password_salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL,
                    created_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS hub_sessions (
                    token_hash BLOB PRIMARY KEY NOT NULL,
                    user_id INTEGER NOT NULL REFERENCES hub_users(id) ON DELETE CASCADE,
                    expires_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS hub_session_expiry ON hub_sessions(expires_at);
                CREATE TABLE IF NOT EXISTS hub_auth_limits (
                    scope TEXT PRIMARY KEY,
                    expires_at INTEGER NOT NULL,
                    attempts INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS hub_auth_limit_expiry ON hub_auth_limits(expires_at);
                """
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self._db_path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def _reserve_attempt(self, limits: list[tuple[str, int]]) -> None:
        now = int(time.time())
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM hub_auth_limits WHERE expires_at <= ?", (now,))
            for scope, limit in limits:
                row = db.execute(
                    "SELECT expires_at, attempts FROM hub_auth_limits WHERE scope = ?", (scope,)
                ).fetchone()
                if row is not None and row["attempts"] >= limit:
                    raise AuthError(
                        429,
                        "Too many attempts. Wait a few minutes and try again.",
                        retry_after=max(1, row["expires_at"] - now),
                    )
            for scope, _ in limits:
                db.execute(
                    """
                    INSERT INTO hub_auth_limits(scope, expires_at, attempts) VALUES (?, ?, 1)
                    ON CONFLICT(scope) DO UPDATE SET attempts = attempts + 1
                    """,
                    (scope, now + _LOGIN_WINDOW_SECONDS),
                )

    def register(self, name: str, password: str, invite_code: str, source: str) -> HubUser:
        self._reserve_attempt([(f"register:{source}", _REGISTER_LIMIT)])
        if len(invite_code) > 256 or not hmac.compare_digest(
            _digest(invite_code), self._invite_digest
        ):
            raise AuthError(403, "That invite code is not valid.")
        if not _NAME.fullmatch(name):
            raise AuthError(422, "Use a 3–32 character username: letters, numbers, ., _ or -.")
        if not 12 <= len(password) <= 128:
            raise AuthError(422, "Choose a password with 12–128 characters.")

        salt = secrets.token_bytes(16)
        digest = _derive(password, salt)
        with closing(self._connect()) as db, db:
            cur = db.execute(
                """
                INSERT INTO hub_users(name, name_key, password_salt, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?) ON CONFLICT(name_key) DO NOTHING
                """,
                (name, name.casefold(), salt, digest, int(time.time())),
            )
            if cur.rowcount == 0:
                raise AuthError(409, "That username is already registered. Try signing in.")
            assert cur.lastrowid is not None
            return {"id": cur.lastrowid, "name": name}

    def sign_in(self, name: str, password: str, source: str) -> str:
        valid_shape = _NAME.fullmatch(name) is not None
        key = name.casefold() if valid_shape else ""
        pair = f"login-account:{source}:{key}"
        self._reserve_attempt(
            [(f"login-ip:{source}", _LOGIN_IP_LIMIT), (pair, _LOGIN_ACCOUNT_LIMIT)]
        )
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT id, password_salt, password_hash FROM hub_users WHERE name_key = ?", (key,)
            ).fetchone()
        if not 12 <= len(password) <= 128:
            raise AuthError(401, "The username or password is incorrect.")
        candidate = _derive(password, row["password_salt"] if row else bytes(16))
        matched = hmac.compare_digest(candidate, row["password_hash"] if row else bytes(32))
        if row is None or not matched:
            raise AuthError(401, "The username or password is incorrect.")
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM hub_auth_limits WHERE scope = ?", (pair,))
        return self.create_session(row["id"])

    def create_session(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        now = int(time.time())
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM hub_sessions WHERE expires_at <= ?", (now,))
            db.execute(
                "INSERT INTO hub_sessions(token_hash, user_id, expires_at) VALUES (?, ?, ?)",
                (_digest(token), user_id, now + SESSION_SECONDS),
            )
        return token

    def get_user(self, token: str | None) -> HubUser | None:
        if not token or not _TOKEN.fullmatch(token):
            return None
        with closing(self._connect()) as db:
            row = db.execute(
                """
                SELECT u.id, u.name FROM hub_sessions AS s
                JOIN hub_users AS u ON u.id = s.user_id
                WHERE s.token_hash = ? AND s.expires_at > ?
                """,
                (_digest(token), int(time.time())),
            ).fetchone()
        return {"id": row["id"], "name": row["name"]} if row else None

    def sign_out(self, token: str | None) -> None:
        if token and _TOKEN.fullmatch(token):
            with closing(self._connect()) as db, db:
                db.execute("DELETE FROM hub_sessions WHERE token_hash = ?", (_digest(token),))
