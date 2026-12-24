"""Serving benchmark: two backends (e.g. Ollama vs vLLM, same model) on 50 fixed prompts.

One backend per run, so only that server holds GPU memory (both do not fit in 8 GB, and the
other server's memory would count in this one's peak VRAM):

    uv run python scripts/llm_bench.py --model-config configs/llm/ollama.yaml
    # stop Ollama's model, start vLLM
    uv run python scripts/llm_bench.py --model-config configs/llm/vllm.yaml

No cache: every call reaches the server. Each backend runs at concurrency 1 and 8.
Each run writes results/llm/serving_bench/<backend>.json; once two backends are there,
results/llm/serving_bench.json combines them (throughput in output tokens/s over wall time,
latency p50/p95 per request, peak VRAM, exact-output agreement at concurrency 1).
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ragscope.config import load_llm_config
from ragscope.llm import LLMClient, LLMResult, make_client
from ragscope.llm.vram import PeakVRAM

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "llm" / "serving_bench.json"
PER_BACKEND = OUT.with_suffix("")  # results/llm/serving_bench/<backend>.json
CONCURRENCY = [1, 8]
_TOPICS = [
    "dense retrieval",
    "BM25",
    "cross-encoder reranking",
    "reciprocal rank fusion",
    "query rewriting",
    "hypothetical document embeddings",
    "nDCG@10",
    "recall@100",
    "vector quantization",
    "approximate nearest neighbour search",
]
_TEMPLATES = [
    "Explain {t} in two sentences.",
    "Give one strength and one weakness of {t}.",
    "When would a search engineer avoid {t}? Answer briefly.",
    "Describe how {t} is evaluated, in three sentences.",
    "Write a one-paragraph summary of {t} for a new engineer.",
]
PROMPTS = [tpl.format(t=t) for tpl in _TEMPLATES for t in _TOPICS]  # 50 fixed prompts


def run_prompts(
    client: LLMClient, prompts: list[str], concurrency: int
) -> tuple[list[LLMResult], float]:
    """Results in prompt order, and the wall time of the whole batch."""
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(client.generate, prompts))
    return results, time.perf_counter() - started


def bench_metrics(results: list[LLMResult], wall_seconds: float) -> dict:
    latency_ms = np.array([r.seconds for r in results]) * 1000
    output_tokens = sum(r.output_tokens for r in results)
    return {
        "n": len(results),
        "wall_seconds": round(wall_seconds, 3),
        "output_tokens": output_tokens,
        "throughput_tok_s": round(output_tokens / wall_seconds, 2) if wall_seconds > 0 else None,
        "latency_ms": {
            "p50": float(np.percentile(latency_ms, 50)),
            "p95": float(np.percentile(latency_ms, 95)),
        },
    }


def exact_agreement(a: list[str], b: list[str]) -> float:
    """Share of prompts where both backends returned the same text (whitespace-trimmed)."""
    same = sum(x.strip() == y.strip() for x, y in zip(a, b, strict=True))
    return same / len(a)


def bench_backend(client: LLMClient, prompts: list[str]) -> tuple[dict, list[LLMResult]]:
    """Metrics per concurrency level, and the concurrency-1 outputs for the agreement check."""
    out: dict = {"backend": client.backend, "model": client.model, "by_concurrency": {}}
    sequential: list[LLMResult] = []
    for c in CONCURRENCY:
        with PeakVRAM() as vram:
            results, wall = run_prompts(client, prompts, c)
        out["by_concurrency"][str(c)] = {
            **bench_metrics(results, wall),
            "peak_vram_mib": vram.peak_mib,
        }
        if c == 1:
            sequential = results
    return out, sequential


def write_backend(folder: Path, record: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{record['backend']}.json"
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return path


def combine(folder: Path) -> dict | None:
    """The Ollama and vLLM runs with their exact-output agreement; None until both exist. Other
    files in the folder (another model size) are left out."""
    paths = [folder / "ollama.json", folder / "vllm.json"]
    if not all(p.is_file() for p in paths):
        return None
    records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    texts = [r.pop("outputs_c1") for r in records]
    return {
        "n_prompts": len(PROMPTS),
        "concurrency": CONCURRENCY,
        "backends": records,
        "exact_agreement": exact_agreement(*texts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-config", required=True, type=Path)
    args = parser.parse_args()

    client = make_client(load_llm_config(args.model_config))  # no cache_dir: no CachedClient
    summary, sequential = bench_backend(client, PROMPTS)
    record = {"config": args.model_config.as_posix(), **summary}
    write_backend(PER_BACKEND, record | {"outputs_c1": [r.text for r in sequential]})
    print(f"{'backend':<10}{'conc':>5}{'tok/s':>10}{'p50 ms':>10}{'p95 ms':>10}{'VRAM MiB':>10}")
    for c, m in record["by_concurrency"].items():
        print(
            f"{record['backend']:<10}{c:>5}{m['throughput_tok_s']!s:>10}"
            f"{m['latency_ms']['p50']:>10.0f}{m['latency_ms']['p95']:>10.0f}"
            f"{m['peak_vram_mib']!s:>10}"
        )
    result = combine(PER_BACKEND)
    if result is None:
        print(f"-> {PER_BACKEND}; run the other backend to compare")
        return
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"exact agreement: {result['exact_agreement']:.2f}  -> {OUT}")


if __name__ == "__main__":
    main()
