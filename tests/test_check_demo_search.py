"""scripts/check_demo_search.py on a made-up corpus, with a stand-in for the models."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import check_demo_search as demo  # noqa: E402


class Letters:
    """Counts letters: enough for a text to be nearest to itself."""

    def __init__(self, name):
        pass

    def encode(self, texts, **_):
        rows = np.array([[t.lower().count(chr(c)) for c in range(97, 123)] for t in texts], float)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def test_litsearch_part(tmp_path, monkeypatch):
    monkeypatch.setattr("sentence_transformers.SentenceTransformer", Letters)
    monkeypatch.setattr(demo, "BLOCK", 4)
    topics = ["graph", "speech", "vision", "poetry", "robots", "music", "law", "maps"]
    papers = [{"corpusid": n, "title": t, "abstract": f"About {t}."} for n, t in enumerate(topics)]
    queries = [
        {"query": t, "query_set": "inline_acl", "specificity": int(n < 6), "corpusids": [n]}
        for n, t in enumerate(topics)
    ]
    queries.append({"query": "x", "query_set": "manual_acl", "specificity": 1, "corpusids": [0]})
    for name, rows in (("corpus", papers), ("queries", queries)):
        (tmp_path / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    (tmp_path / "arxiv").mkdir()
    args = ["x", "litsearch", "--data", str(tmp_path), "--results-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*args, "--cache", str(tmp_path / "cache")])
    demo.main()
    result = json.loads((tmp_path / "arxiv" / "demo_search_litsearch.json").read_text("utf-8"))
    assert (result["llm_specific"]["n"], result["llm_broad"]["n"]) == (6, 2)
    assert result["llm_specific"]["demo"] == result["llm_specific"]["today"] == 1.0
    assert result["passes"] and len(list((tmp_path / "cache" / "litsearch").glob("*.npy"))) == 4


def test_the_rule():
    assert demo.good_enough({"difference": {"mean": -0.03}})
    assert not demo.good_enough({"difference": {"mean": -0.031}})


def test_only_questions_that_did_not_choose_the_setting():
    good = {"type": "answerable", "fallback": False, "jaccard": 0.1, "split": "test"}
    answer = [good | {"id": 1}, good | {"split": "dev"}, good | {"type": "trap"}]
    confirm = [
        good | {"id": 2, "split": "confirm"},
        good | {"jaccard": 0.2},
        good | {"fallback": True},
    ]
    found = demo.unseen({"confirm": confirm, "answer": answer})
    assert [i["id"] for i in found] == [2, 1]
