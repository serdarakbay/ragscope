"""Where a result came from: package versions, GPU and git commit, saved with every run."""

import platform
import subprocess
from importlib import metadata


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def environment() -> dict:
    env = {"python": platform.python_version()}
    for pkg in ["torch", "sentence-transformers", "bm25s", "qdrant-client", "ir-measures"]:
        env[pkg] = metadata.version(pkg)
    try:
        import torch

        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        env["gpu"] = None
    try:
        env["git_commit"] = _git("rev-parse", "--short", "HEAD")
        env["git_dirty"] = bool(_git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        env["git_commit"] = env["git_dirty"] = None
    return env
