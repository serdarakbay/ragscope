"""The two final decisions after the Holm correction (docs/EVAL_PROTOCOL.md, section 8).

    python scripts/final_decisions.py                 # when both tests are done
    python scripts/final_decisions.py --only prompt   # when the other test does not take place

Reads retriever_final.json and prompt_final.json. A choice is made only if its own rule holds
(95% CI above 0 and its conditions) and its Holm-adjusted p is below 0.05.
"""

import argparse
import json
from pathlib import Path

from ragscope.eval.stats import holm

ALPHA = 0.05
TESTS = {
    "retriever": ("retriever_final.json", "new_default_before_holm"),
    "prompt": ("prompt_final.json", "keep_new_prompt_before_holm"),
}


def decide(tests: dict[str, tuple[bool, float]]) -> dict[str, dict]:
    """`tests`: per test, whether its own rule holds and its raw p. One test: its raw p counts."""
    adjusted = holm([p for _, p in tests.values()])
    return {
        name: {"p_raw": p, "p_holm": q, "before_holm": ok, "decision": ok and q < ALPHA}
        for (name, (ok, p)), q in zip(tests.items(), adjusted, strict=True)
    }


def read(folder: Path, only: str | None) -> dict[str, tuple[bool, float]]:
    """Stops unless every test that takes place is finished: one p more changes the correction."""
    out = {}
    for name, (filename, key) in TESTS.items():
        path = folder / filename
        if only is not None and name != only:
            if path.is_file():
                raise SystemExit(f"--only {only}, but {path} exists: both tests count")
            continue
        if not path.is_file():
            raise SystemExit(f"no result of the {name} test: {path}")
        result = json.loads(path.read_text(encoding="utf-8"))
        part = result.get("summary", {}) if name == "prompt" else result
        if key not in part:
            raise SystemExit(f"the {name} test is not finished: {path}")
        primary = part["faithfulness" if name == "prompt" else "hybrid_hit@5"]
        ok = part[key]
        if name == "retriever":  # its extra conditions, from questions by other writers
            litsearch = folder / "retriever_litsearch.json"
            if not litsearch.is_file():
                raise SystemExit(f"no LitSearch result: {litsearch}")
            other = json.loads(litsearch.read_text(encoding="utf-8"))
            gain = other["groups"][other["primary"]]["hybrid"]["difference"]
            ok = ok and other["passes"] and gain["ci_low"] > 0
        out[name] = (ok, primary["p"] if primary else 1.0)  # nothing compared: no evidence
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--only", choices=TESTS, help="the other test does not take place")
    args = parser.parse_args()
    print(json.dumps(decide(read(args.results_dir / "arxiv", args.only)), indent=1))


if __name__ == "__main__":
    main()
