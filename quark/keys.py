"""Secrets come from the process environment or this repo's ``.env`` (not committed). Nowhere else."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_cache: dict[str, str] | None = None


def _load() -> dict[str, str]:
    global _cache
    if _cache is None:
        found: dict[str, str] = {}  # (filled before it is shared: another thread must not find it half read)
        f = ROOT / ".env"
        if f.exists():
            for line in f.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                found.setdefault(k.strip(), v.strip().strip('"').strip("'"))
        _cache = found
    return _cache


def get(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name) or _load().get(name) or default
