"""The judge of the final prompt test on a rented GPU (docs/EVAL_PROTOCOL.md, section 8, test 2).

    python scripts/colab/judge_final.py check --items used_claims.json    # must be accepted first
    python scripts/colab/judge_final.py final                             # confirm_prompt.py judge

Runs next to scripts/colab/gemma_serve.py (port 8002, the BF16 weights). `check` judges the stored
claims of the 200 used questions again and 100 planted errors, and compares with the API.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import confirm_prompt

from ragscope.config import load_llm_config
from ragscope.eval.faithfulness import judge_claims
from ragscope.llm import CachedClient
from ragscope.llm.openai_compat import OpenAICompatClient

CONFIG = Path("configs/llm/gemma-judge-colab.yaml")
API_DIFFERENCE, MAX_SHIFT, MIN_SAME, MIN_CAUGHT = 0.1953, 0.02, 0.95, 90
WORKERS = 32


class SamePrompt(OpenAICompatClient):
    """The API client puts the system text in front of the question for Gemma; so does this one."""

    def generate(self, prompt: str, *, system: str | None = None):
        return super().generate(f"{system}\n\n{prompt}" if system else prompt)


def client(*_) -> CachedClient:
    return CachedClient(SamePrompt(load_llm_config(CONFIG)), Path("cache"))


def difference(items: list[dict], labels: list[bool | None]) -> float:
    """cite-check minus m3-v1: mean over answers of the share of supported claims."""
    by: dict[str, dict[str, list[bool]]] = {}
    for i, label in zip(items, labels, strict=True):
        if label is not None:
            by.setdefault(i["prompt"], {}).setdefault(i["qid"], []).append(label)
    a, b = ({q: np.mean(v) for q, v in by[p].items()} for p in ("m3-v1", "cite-check"))
    return float(np.mean([b[q] - a[q] for q in a.keys() & b.keys()]))


def check(items: list[dict], planted: list[dict]) -> dict:
    labels = judge_claims(client(), items, 42, WORKERS)
    caught = sum(v is False for v in judge_claims(client(), planted, 42, WORKERS))
    cited = [
        (i["supported"], new) for i, new in zip(items, labels, strict=True) if i["source_text"]
    ]
    same = float(np.mean([old == new for old, new in cited]))
    shift = difference(items, labels)
    return {
        "judge_model": load_llm_config(CONFIG).model,
        "claims": len(items),
        "cited_claims": len(cited),
        "unreadable": sum(new is None for _, new in cited),
        "same_verdict": same,
        "accepts": {
            "api": float(np.mean([bool(old) for old, _ in cited])),
            "here": float(np.mean([bool(new) for _, new in cited])),
        },
        "difference": {
            "api": difference(items, [i["supported"] for i in items]),
            "here": shift,
        },
        "planted_errors": {"n": len(planted), "rejected": caught},
        "accepted": same >= MIN_SAME
        and abs(shift - API_DIFFERENCE) <= MAX_SHIFT
        and caught >= MIN_CAUGHT,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("check", "final"))
    parser.add_argument("--items", type=Path)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    out = args.results_dir / "arxiv" / "judge_gpu_check.json"
    if args.step == "check":
        data = json.loads(args.items.read_text(encoding="utf-8"))
        result = check(data["used"], data["planted"])
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps(result, indent=1))
        return
    if not json.loads(out.read_text(encoding="utf-8"))["accepted"]:
        raise SystemExit("this judge was not accepted; the API goes on")
    confirm_prompt.make_client = client
    sys.argv = ["confirm_prompt.py", "judge", "--workers", str(WORKERS)]
    confirm_prompt.main()


if __name__ == "__main__":
    main()
