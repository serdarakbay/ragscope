"""Answer eval runner: metrics on hand-computed answers, jaccard filter, CLI file."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragscope.cli import app
from ragscope.config import load_answer_eval_config
from ragscope.data import arxiv
from ragscope.eval import answers
from ragscope.generate.answer import ABSTAIN_PHRASE, PROMPT_VERSION
from ragscope.llm import FakeLLM, LLMUnavailable

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "tiny"
cli = CliRunner()

# BM25 on the tiny fixture, top 2 per question:
#   Q_BM25 -> d02, d01    Q_DENSE -> d04, d13    Q_DENSE2 -> d04 first (d10 not in top 2)
Q_BM25 = "BM25 term frequency saturation parameter"
Q_DENSE = "dense vectors inner product"
Q_DENSE2 = "dense vectors inner product similarity"
Q_HYBRID = "hybrid sparse dense merge"
Q_RERANK = "cross-encoder reranking"


def _item(qid, question, type_, gold=None, jaccard=0.1, split="test", fallback=False):
    return {
        "qid": qid,
        "question": question,
        "type": type_,
        "gold": gold,
        "source_id": gold or "u",
        "source_text": "x",
        "jaccard": jaccard,
        "flagged": False,
        "fallback": fallback,
        "split": split,
    }


def _env(tmp_path, monkeypatch, items, replies, extra_cfg=""):
    """Write configs and the answer set; make every LLM client a FakeLLM over `replies`."""
    llm_yaml = tmp_path / "llm.yaml"
    llm_yaml.write_text("backend: ollama\nmodel: fake-gen\n", encoding="utf-8")
    pipe = tmp_path / "pipe.yaml"
    pipe.write_text(
        f"base: {(ROOT / 'configs' / 'fixture.yaml').as_posix()}\n"
        f"dataset: {FIXTURE.as_posix()}\n"
        f"results_dir: {(tmp_path / 'results').as_posix()}\n"
        f"cache_dir: {(tmp_path / 'cache').as_posix()}\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "answer_eval.yaml"
    cfg_path.write_text(
        f"pipeline_config: {pipe.as_posix()}\n"
        f"question_llm: {llm_yaml.as_posix()}\njudge_llm: {llm_yaml.as_posix()}\n"
        f"generators: {{local: {llm_yaml.as_posix()}}}\n"
        f"cross_check_llm: {llm_yaml.as_posix()}\nk_context: 2\n" + extra_cfg,
        encoding="utf-8",
    )
    set_dir = tmp_path / "processed"
    monkeypatch.setattr(arxiv, "ARXIV_DIR", set_dir)
    set_dir.mkdir()
    arxiv._write_jsonl(set_dir / "answer_set.jsonl", items)

    def reply(prompt, system):
        question = prompt.split("Question: ")[1].split("\n")[0]
        return replies[question]

    fake = FakeLLM(reply, model="fake-gen")
    fake.made_with = []  # (repeat, workers) of every make_client call

    def make(cfg, cache_dir=None, repeat=None, workers=1):
        fake.made_with.append((repeat, workers))
        return fake

    monkeypatch.setattr(answers, "make_client", make)
    return cfg_path, tmp_path / "results" / "tiny" / "answers"


def _run(tmp_path, monkeypatch, items, replies, extra_cfg="", split="test"):
    cfg_path, out_dir = _env(tmp_path, monkeypatch, items, replies, extra_cfg)
    path = answers.run_answers(load_answer_eval_config(cfg_path), "local", split)
    assert path == out_dir / f"local__{split}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_metrics_on_known_answers(tmp_path, monkeypatch):
    items = [
        _item("a1", Q_BM25, "answerable", "d02"),
        _item("a2", Q_DENSE, "answerable", "d04"),
        _item("a3", Q_DENSE2, "answerable", "d10"),
        _item("u1", Q_HYBRID, "unindexed"),
        _item("t1", Q_RERANK, "trap"),
    ]
    replies = {
        Q_BM25: "k1 controls saturation [1].",  # cites d02: gold
        Q_DENSE: "Inner product [1][2].",  # cites d04 (gold) and d13
        Q_DENSE2: ABSTAIN_PHRASE,  # gold d10 is not in the context
        Q_HYBRID: ABSTAIN_PHRASE,
        Q_RERANK: "It reranks the candidates.",  # no citation, no abstention
    }
    saved = _run(tmp_path, monkeypatch, items, replies)
    m = saved["metrics"]

    assert m["hit_rate"] == pytest.approx(2 / 3)
    assert m["citation_recall"] == pytest.approx(2 / 3)
    assert m["citation_precision"] == pytest.approx((1.0 + 0.5) / 2)
    assert m["abstention_rate"] == {
        "answerable": pytest.approx(1 / 3),
        "unindexed": 1.0,
        "trap": 0.0,
    }
    assert m["uncited_rate"] == pytest.approx(1 / 5)
    assert set(m["latency_ms"]) >= {"bm25", "generation", "total"}
    assert m["latency_ms"]["generation"]["p50"] > 0

    rows = {r["qid"]: r for r in saved["per_question"]}
    assert rows["a2"]["context"] == ["d04", "d13"]
    assert rows["a2"]["cited_doc_ids"] == ["d04", "d13"]
    assert rows["a3"]["abstained"] is True
    assert saved["generator"] == {"name": "local", "backend": "ollama", "model": "fake-gen"}
    assert saved["prompt_version"] == PROMPT_VERSION
    assert saved["split"] == "test"
    assert saved["n_excluded_fallback"] == 0


def test_jaccard_filter_applied(tmp_path, monkeypatch):
    items = [
        _item("a1", Q_BM25, "answerable", "d02", jaccard=0.2),
        _item("a2", Q_DENSE, "answerable", "d04", jaccard=0.6),
        _item("a3", Q_DENSE2, "answerable", "d04", jaccard=0.3, split="dev"),
    ]
    replies = {Q_BM25: "[1]", Q_DENSE: "[1]", Q_DENSE2: "[1]"}
    saved = _run(tmp_path, monkeypatch, items, replies, extra_cfg="max_jaccard: 0.5\n")
    assert [r["qid"] for r in saved["per_question"]] == ["a1"]  # a2 too close, a3 on dev
    assert saved["max_jaccard"] == 0.5


def test_abstained_answerable_counts_zero_recall(tmp_path, monkeypatch):
    items = [_item("a1", Q_BM25, "answerable", "d02")]
    replies = {Q_BM25: f"{ABSTAIN_PHRASE} [1]"}  # abstains but still cites the gold doc
    m = _run(tmp_path, monkeypatch, items, replies)["metrics"]
    assert m["citation_recall"] == 0.0
    assert m["citation_precision"] == 1.0  # precision only looks at what was cited
    assert m["abstention_rate"] == {"answerable": 1.0}


def test_fallback_items_excluded_and_counted(tmp_path, monkeypatch):
    items = [
        _item("a1", Q_BM25, "answerable", "d02"),
        _item("a2", "", "answerable", "d04", fallback=True),
    ]
    saved = _run(tmp_path, monkeypatch, items, {Q_BM25: "[1]"})
    assert [r["qid"] for r in saved["per_question"]] == ["a1"]
    assert saved["n_excluded_fallback"] == 1


def test_empty_denominators_are_none(tmp_path, monkeypatch):
    items = [_item("t1", Q_RERANK, "trap")]
    m = _run(tmp_path, monkeypatch, items, {Q_RERANK: ABSTAIN_PHRASE})["metrics"]
    assert m["hit_rate"] is None
    assert m["citation_recall"] is None
    assert m["citation_precision"] is None
    assert m["abstention_rate"] == {"trap": 1.0}


def test_flagged_unindexed_reported_apart(tmp_path, monkeypatch):
    items = [_item("u1", Q_HYBRID, "unindexed"), _item("u2", Q_RERANK, "unindexed")]
    items[1]["flagged"] = True  # screening found an indexed paper that may answer it
    replies = {Q_HYBRID: ABSTAIN_PHRASE, Q_RERANK: "It reranks [1]."}
    saved = _run(tmp_path, monkeypatch, items, replies)
    assert saved["metrics"]["abstention_rate"] == {"unindexed": 1.0, "unindexed_flagged": 0.0}
    assert {r["qid"]: r["flagged"] for r in saved["per_question"]} == {"u1": False, "u2": True}


def test_cli_eval_answers_writes_file(tmp_path, monkeypatch):
    items = [_item("a1", Q_BM25, "answerable", "d02")]
    cfg_path, out_dir = _env(tmp_path, monkeypatch, items, {Q_BM25: "[1]"})
    result = cli.invoke(app, ["eval-answers", "-c", str(cfg_path), "--generator", "local"])
    assert result.exit_code == 0, result.output
    assert (out_dir / "local__test.json").is_file()


def test_cli_unknown_generator_lists_names(tmp_path, monkeypatch):
    cfg_path, _ = _env(tmp_path, monkeypatch, [], {})
    result = cli.invoke(app, ["eval-answers", "-c", str(cfg_path), "--generator", "nope"])
    assert result.exit_code == 1
    assert "local" in result.output
    assert "Traceback" not in result.output


def test_cli_llm_error_exits_1_without_traceback(tmp_path, monkeypatch):
    items = [_item("a1", Q_BM25, "answerable", "d02")]
    cfg_path, _ = _env(tmp_path, monkeypatch, items, {})

    def down(cfg, cache_dir=None):
        raise LLMUnavailable("ollama at http://localhost:11434 is not reachable")

    monkeypatch.setattr(answers, "make_client", down)
    result = cli.invoke(app, ["eval-answers", "-c", str(cfg_path), "--generator", "local"])
    assert result.exit_code == 1
    assert "http://localhost:11434" in result.output


def test_run_answers_repeat_file_name_and_parallel_same_rows(tmp_path, monkeypatch):
    items = [
        _item("a1", Q_BM25, "answerable", "d02"),
        _item("a2", Q_DENSE, "answerable", "d04"),
        _item("u1", Q_HYBRID, "unindexed"),
    ]
    replies = {Q_BM25: "It is [1].", Q_DENSE: "Vectors [2].", Q_HYBRID: ABSTAIN_PHRASE}
    cfg_path, out_dir = _env(tmp_path, monkeypatch, items, replies)
    cfg = load_answer_eval_config(cfg_path)

    def rows(workers):
        path = answers.run_answers(cfg, "local", "test", repeat=2, workers=workers)
        assert path == out_dir / f"local__test__r2__c{workers}.json"
        per_q = json.loads(path.read_text(encoding="utf-8"))["per_question"]
        return [{k: v for k, v in r.items() if k != "timings_ms"} for r in per_q]

    one, four = rows(1), rows(4)
    assert [r["qid"] for r in four] == ["a1", "a2", "u1"]
    assert one == four
    assert not (out_dir / "local__test.json").exists()


def test_run_answers_repeat_key_and_latency_note_carry_workers(tmp_path, monkeypatch):
    items = [_item("a1", Q_BM25, "answerable", "d02")]
    cfg_path, _ = _env(tmp_path, monkeypatch, items, {Q_BM25: "It is [1]."})
    cfg = load_answer_eval_config(cfg_path)
    fake = answers.make_client(None)
    fake.made_with.clear()

    def saved(**kw):
        return json.loads(answers.run_answers(cfg, "local", "test", **kw).read_text("utf-8"))

    c8, c1, plain = saved(repeat=1, workers=8), saved(repeat=1, workers=1), saved()
    assert fake.made_with == [(1, 8), (1, 1), (None, 1)]
    assert c8["workers"] == 8 and "concurrency 8" in c8["latency_note"]
    assert "latency_note" not in c1 and "latency_note" not in plain
