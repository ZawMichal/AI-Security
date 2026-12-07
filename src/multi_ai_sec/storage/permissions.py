"""Cross-platform owner-only file permission helpers."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PermissionResult:
    """Outcome of applying restrictive file permissions."""

    applied: bool
    method: str
    detail: str


def restrict_file_permissions(path: Path) -> PermissionResult:
    """Restrict a sensitive file to owner read/write across POSIX and Windows."""
    target = Path(path)
    if not target.exists():
        return PermissionResult(
            applied=False,
            method="none",
            detail=f"Target file does not exist: {target}",
        )

    if os.name != "nt":
        try:
            os.chmod(target, 0o600)
            return PermissionResult(applied=True, method="chmod_0600", detail="chmod 0o600 applied")
        except OSError as exc:
            return PermissionResult(applied=False, method="chmod_0600", detail=str(exc))

    user = os.environ.get("USERNAME", "").strip()
    domain = os.environ.get("USERDOMAIN", "").strip()
    if not user:
        return PermissionResult(
            applied=False,
            method="icacls",
            detail="USERNAME environment variable not set; could not resolve owner",
        )
    principal = f"{domain}\\{user}" if domain else user

    try:
        proc = subprocess.run(
            ["icacls", str(target), "/inheritance:r", "/grant:r", f"{principal}:(R,W)"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return PermissionResult(applied=False, method="icacls", detail=str(exc))

    if proc.returncode == 0:
        return PermissionResult(
            applied=True,
            method="icacls",
            detail=f"Granted (R,W) exclusively to {principal}",
        )
    detail = proc.stderr.strip() or proc.stdout.strip() or f"icacls exited {proc.returncode}"
    return PermissionResult(applied=False, method="icacls", detail=detail)
