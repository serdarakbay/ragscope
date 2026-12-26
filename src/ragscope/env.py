"""Lightweight .env reader (process environment takes precedence, no extra dependency)."""

import os
from pathlib import Path


def read_env_key(name: str, env_file: Path = Path(".env")) -> str | None:
    """Return `os.environ[name]` if non-empty, else parse `NAME=value` from `env_file`."""
    value = os.environ.get(name, "").strip()  # a secret piped from a shell ends in a newline
    if value:
        return value
    if not env_file.is_file():
        return None
    try:
        text = env_file.read_text(encoding="utf-8-sig")  # Windows editors may write a BOM
    except UnicodeDecodeError as exc:
        raise ValueError(f"{env_file} is not UTF-8; save it again as UTF-8") from exc
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        if key.strip() != name:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        return val or None
    return None
