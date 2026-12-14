"""Pipeline configuration: YAML files validated by pydantic.

A config may name a ``base:`` YAML file (path relative to the config file itself).
The base is loaded first, then the config's own keys are deep-merged over it.
Unknown keys are an error, so a typo never silently falls back to a default.
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    dataset: str
    seed: int = 42
    qdrant_url: str = "http://localhost:6333"
    results_dir: Path = Path("results")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = data.pop("base", None)
    if base is None:
        return data
    return _deep_merge(_read_yaml((path.parent / base).resolve()), data)


def load_config(path: str | Path) -> PipelineConfig:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    return PipelineConfig(**_read_yaml(path))
