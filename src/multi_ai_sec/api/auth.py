"""Admin password authentication (PBKDF2-HMAC-SHA256) for destructive operations."""

from __future__ import annotations

import hashlib
import os
import secrets
import threading
import time

from multi_ai_sec.storage.database import SQLiteStore

_PBKDF2_ITERATIONS = 200_000
_TOKEN_TTL_S = 8 * 3600


def _hash_password(password: str, salt: bytes, iterations: int = _PBKDF2_ITERATIONS) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return dk.hex()


class AdminAuthManager:
    """Manages optional admin password protection and session tokens."""

    def __init__(self, store: SQLiteStore) -> None:
        self._store = store
        self._lock = threading.Lock()
        self._tokens: dict[str, float] = {}

        # Optional bootstrap via AI_SEC_ADMIN_PASSWORD if not yet set in DB
        env_pw = os.environ.get("AI_SEC_ADMIN_PASSWORD", "").strip()
        if env_pw and not self.is_configured():
            self.set_password(env_pw, actor="env_bootstrap")

    def is_configured(self) -> bool:
        """Return True if an admin password has been configured."""
        return self._store.get_admin_credentials() is not None

    def verify_password(self, password: str) -> bool:
        creds = self._store.get_admin_credentials()
        if creds is None:
            return False
        salt_hex, expected_hex, iterations = creds
        computed = _hash_password(password, bytes.fromhex(salt_hex), iterations)
        return secrets.compare_digest(computed, expected_hex)

    def set_password(
        self,
        new_password: str,
        *,
        current_password: str | None = None,
        actor: str = "admin",
    ) -> str:
        """Configure or change the admin password and return a fresh session token."""
        if len(new_password) < 4:
            raise ValueError("Admin password must be at least 4 characters")
        if self.is_configured():
            if not current_password or not self.verify_password(current_password):
                raise PermissionError("Current admin password is incorrect")
        salt = os.urandom(16)
        hash_hex = _hash_password(new_password, salt, _PBKDF2_ITERATIONS)
        self._store.set_admin_credentials(salt.hex(), hash_hex, _PBKDF2_ITERATIONS, actor=actor)
        return self._issue_token()

    def _issue_token(self) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._tokens[token] = time.monotonic() + _TOKEN_TTL_S
        return token

    def login(self, password: str) -> str | None:
        """Verify password, audit login, and issue a session token."""
        if not self.verify_password(password):
            self._store.append_audit(
                actor="unknown",
                action="admin_login_failed",
                resource_type="admin_auth",
                resource_id="admin",
            )
            return None
        self._store.append_audit(
            actor="admin",
            action="admin_login_success",
            resource_type="admin_auth",
            resource_id="admin",
        )
        return self._issue_token()

    def logout(self, token: str | None) -> None:
        if not token:
            return
        with self._lock:
            self._tokens.pop(token, None)

    def is_token_valid(self, token: str | None) -> bool:
        if not token:
            return False
        now = time.monotonic()
        with self._lock:
            exp = self._tokens.get(token)
            if exp is None:
                return False
            if now > exp:
                self._tokens.pop(token, None)
                return False
            return True

    def is_authorized(self, token: str | None) -> bool:
        """If no admin password is set, allow locally; once set, require a valid admin token."""
        if not self.is_configured():
            return True
        return self.is_token_valid(token)
