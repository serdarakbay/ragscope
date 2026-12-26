"""Pipeline configuration: YAML files validated by pydantic.

A config may name a ``base:`` YAML file (path relative to the config file itself).
The base is loaded first, then the config's own keys are deep-merged over it.
Unknown keys are an error, so a typo never silently falls back to a default.
"""

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

RewriteMode = Literal["none", "rewrite", "multi_query", "hyde"]


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["bm25", "dense", "hybrid"] = "bm25"
    dense_model: str | None = None
    fusion: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = 60
    dense_weight: float = Field(0.5, ge=0.0, le=1.0)  # weighted fusion; BM25 gets 1 - this
    candidates: int = 100  # docs taken from each retriever before fusion/rerank
    bm25_cache: bool = False  # keep the BM25 index on disk between runs

    @model_validator(mode="after")
    def _dense_needs_model(self):
        if self.method != "bm25" and self.dense_model is None:
            raise ValueError(f"method={self.method!r} needs dense_model")
        return self


class RerankConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None  # None = no reranking
    top_n: int = 50


# 127.0.0.1, not localhost: Windows tries IPv6 first and loses 2 s on every new connection when the
# server listens on IPv4 only (measured 2026-12-24).
_DEFAULT_LLM_URLS = {
    "ollama": "http://127.0.0.1:11434/v1",
    "vllm": "http://127.0.0.1:8001/v1",  # 8000 is ragscope serve
}


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["ollama", "vllm", "gemini"]
    model: str
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int = 512
    seed: int = 42
    timeout: float = 120.0
    api_key_env: str = "GEMINI_API_KEY"
    budget_tokens: int | None = None

    @model_validator(mode="after")
    def _default_base_url(self):
        if self.base_url is None and self.backend in _DEFAULT_LLM_URLS:
            self.base_url = _DEFAULT_LLM_URLS[self.backend]
        return self


class RewriteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: RewriteMode = "none"
    n_variants: int = 3  # multi_query: variants besides the original query


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    dataset: str  # BEIR name (scifact, nfcorpus, fiqa) or a folder in BEIR format
    split: Literal["test", "dev"] = "test"
    seed: int = 42
    k: int = 100  # depth of the final ranking that gets evaluated
    qdrant_url: str = "http://127.0.0.1:6333"
    vector_store: Literal["qdrant", "memory"] = "qdrant"  # memory: exact search, no Qdrant
    results_dir: Path = Path("results")
    cache_dir: Path = Path("cache")
    retrieval: RetrievalConfig = RetrievalConfig()
    rerank: RerankConfig = RerankConfig()
    rewrite: RewriteConfig = RewriteConfig()
    llm: LLMConfig | None = None

    @model_validator(mode="after")
    def _rewrite_needs_llm(self):
        if self.rewrite.mode != "none" and self.llm is None:
            raise ValueError(f"rewrite.mode={self.rewrite.mode!r} needs an llm block")
        return self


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
    cfg = PipelineConfig(**_read_yaml(path))
    # A hosted server gets the address of its Qdrant from the platform, not from a file.
    return cfg.model_copy(update={"qdrant_url": os.environ.get("QDRANT_URL") or cfg.qdrant_url})


def load_llm_config(path: str | Path) -> LLMConfig:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"LLM config file not found: {path}")
    return LLMConfig(**_read_yaml(path))


class AnswerEvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pipeline_config: Path = Path("configs/arxiv/serve.yaml")
    question_llm: Path
    judge_llm: Path
    generators: dict[str, Path]
    cross_check_llm: Path
    n_answerable: int = 240
    n_unindexed: int = 40
    n_traps: int = 20
    n_dev: int = 50
    # Name of a separate question set ("calib", "confirm"): written to <name>_set.jsonl with split
    # <name>, from papers used by none of the `disjoint_from` sets. None builds the M3 set.
    separate_set: str | None = None
    disjoint_from: list[str] = ["answer"]
    max_jaccard: float | None = None  # applied by the runner after it is fixed on the dev slice
    k_context: int = 5
    screen_top: int = 3
    llm_workers: int = 4  # concurrent question / screening calls in build-answer-set
    cross_check_n: int = 100
    nli_model: str | None = None  # None: judge-answers skips the NLI check
    seed: int = 42


def load_answer_eval_config(path: str | Path) -> AnswerEvalConfig:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Answer eval config file not found: {path}")
    return AnswerEvalConfig(**_read_yaml(path))
