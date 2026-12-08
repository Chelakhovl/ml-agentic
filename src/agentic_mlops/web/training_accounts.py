"""Named local dashboard accounts and explicit browser-training permissions."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

_ROLES = {"viewer", "operator", "approver"}
_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_ITERATIONS = 600_000


@dataclass(frozen=True)
class TrainingAccount:
    role: str
    salt: bytes
    digest: bytes


def make_password_hash(password: str) -> str:
    if not 12 <= len(password) <= 128:
        raise ValueError("Choose a password with 12–128 characters.")
    salt = os.urandom(16)
    digest = _derive(password, salt)
    return f"pbkdf2-sha256${salt.hex()}${digest.hex()}"


def _derive(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _ITERATIONS)


def load_accounts(path: Path) -> dict[str, TrainingAccount]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError("Training accounts must be a non-empty mapping.")
    out = {}
    for name, entry in data.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError("Invalid training account name.")
        if not isinstance(entry, dict) or set(entry) != {"role", "password_hash"}:
            raise ValueError(f"Training account {name!r} requires role and password_hash.")
        role = entry["role"]
        encoded = entry["password_hash"]
        if not isinstance(role, str) or role not in _ROLES or not isinstance(encoded, str):
            raise ValueError(f"Training account {name!r} has an invalid role or hash.")
        match = re.fullmatch(r"pbkdf2-sha256\$([0-9a-f]{32})\$([0-9a-f]{64})", encoded)
        if not match:
            raise ValueError(f"Training account {name!r} has an invalid password hash.")
        out[name] = TrainingAccount(role, bytes.fromhex(match[1]), bytes.fromhex(match[2]))
    if not {"operator", "approver"} <= {entry.role for entry in out.values()}:
        raise ValueError("Configure at least one named operator and one named approver.")
    return out


def authenticate(accounts: dict[str, TrainingAccount], auth_header: str) -> tuple[str, str] | None:
    if not auth_header.startswith("Basic ") or len(auth_header) > 1024:
        return None
    try:
        decoded = base64.b64decode(auth_header[6:], validate=True).decode("utf-8")
        username, password = decoded.split(":", 1)
    except (ValueError, UnicodeError):
        return None
    account = accounts.get(username)
    if not password or len(password) > 128:
        return None
    digest = _derive(password, account.salt if account else bytes(16))
    valid = hmac.compare_digest(digest, account.digest if account else bytes(32))
    return (username, account.role) if account and valid else None


def permits(role: str, method: str, path: str) -> bool:
    # Trailing slash redirects may be followed by a client; classify them identically.
    path = path.rstrip("/")
    if method in {"GET", "HEAD", "OPTIONS"}:
        return True
    if method != "POST":
        return False
    # No alternate legacy write endpoints in named-account mode.
    if path == "/training":
        return role == "operator"
    parts = path.split("/")
    if len(parts) == 4 and parts[1] == "training":
        if parts[-1] in {"decision", "hub"}:
            return role == "approver"
        if parts[-1] in {"cancel", "retry", "replay"}:
            return role == "operator"
    return False
