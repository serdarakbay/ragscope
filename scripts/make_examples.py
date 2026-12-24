"""Store real /ask replies as the web page's examples, so it has something to show without a call.

    uv run python scripts/make_examples.py --url http://127.0.0.1:8000

Run it against the server the page will be used with, and again when the corpus, the model or the
prompt changes. The page marks these as stored answers.
"""

import argparse
import json
from pathlib import Path

from ragscope.llm.http import post_json

OUT = Path(__file__).resolve().parents[1] / "src" / "ragscope" / "api" / "static" / "examples.json"
QUESTIONS = [
    "How does retrieval augmented generation reduce hallucination?",
    "Why do language models judge their own answers too favourably?",
    "What makes speculative decoding faster without changing the output?",
    "Which football team won the 1998 World Cup?",  # not in the corpus: shows a refusal
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    examples = []
    for q in QUESTIONS:
        reply = post_json(f"{args.url}/ask", {"query": q, "trace_depth": 5}, {}, 180)
        examples.append({"question": q, "reply": reply})
        print(reply["abstained"], reply["answer"][:100])
    OUT.write_text(json.dumps(examples, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
