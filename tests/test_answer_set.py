import json
import zipfile
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from ragscope.cli import app
from ragscope.config import AnswerEvalConfig
from ragscope.data import arxiv
from ragscope.data.arxiv import sample_unindexed
from ragscope.data.dataset import Dataset, Doc
from ragscope.eval.answer_set import (
    SCREEN_PROMPT,
    TRAP_PROMPT,
    build_answer_set,
    token_jaccard,
)
from ragscope.eval.answers import load_calib_items
from ragscope.llm import FakeLLM


def _rec(id, cats="cs.CL"):
    return {
        "id": id,
        "title": f"T {id}",
        "abstract": f"abstract of paper {id} about retrieval",
        "authors": "A. Author",
        "categories": cats,
        "versions": [{"version": "v1", "created": "Sun, 1 Mar 2026 10:00:00 GMT"}],
    }


def _zip(tmp_path, records):
    path = tmp_path / "src.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "arxiv-metadata-oai-snapshot.json", "".join(json.dumps(r) + "\n" for r in records)
        )
    return path


def _cfg(**kw):
    base = dict(
        question_llm="q.yaml",
        judge_llm="j.yaml",
        generators={"local": "g.yaml"},
        cross_check_llm="c.yaml",
        n_answerable=6,
        n_traps=2,
        n_unindexed=3,
        n_dev=4,
    )
    return AnswerEvalConfig(**{**base, **kw})


def _dataset(n=12):
    docs = {f"d{i:02d}": Doc(f"d{i:02d}", f"T{i}", f"abstract number {i} alpha") for i in range(n)}
    return Dataset(name="arxiv", docs=docs, queries={}, qrels={}, meta={})


def _unindexed(n=3):
    return [
        {"id": f"u{i}", "title": f"U{i}", "abstract": f"unindexed abstract {i} beta"}
        for i in range(n)
    ]


def _question_llm(reply="What does it study?"):
    def fn(prompt, system):
        if prompt.startswith(TRAP_PROMPT.split("{")[0]):
            return "Which dataset was altered?"
        return reply

    return FakeLLM(fn)


def _no(question):
    return False


def test_sample_unindexed_excludes_indexed_and_is_seeded(tmp_path):
    records = [_rec(f"p{i}") for i in range(10)] + [_rec("x1", "math.CO"), _rec("x2", "hep-ph")]
    z = _zip(tmp_path, records)
    indexed = {"p0", "p1", "p2"}
    a = sample_unindexed(z, indexed, 4, seed=7)
    b = sample_unindexed(z, indexed, 4, seed=7)
    assert a == b and len(a) == 4
    ids = {p["id"] for p in a}
    assert not ids & indexed and not ids & {"x1", "x2"}  # indexed and off-category excluded
    assert a[0]["url"] == "https://arxiv.org/abs/" + a[0]["id"]
    assert len(sample_unindexed(z, indexed, 50, seed=7)) == 7  # fewer matches than n


def test_sample_unindexed_cache_skips_zip_scan(tmp_path):
    z = _zip(tmp_path, [_rec(f"p{i}") for i in range(10)])
    cache = tmp_path / "cache"
    a = sample_unindexed(z, {"p0"}, 4, seed=7, cache_dir=cache)
    assert len(list(cache.glob("*.json"))) == 1
    z.unlink()  # a cache hit must not open the zip
    assert sample_unindexed(z, {"p0"}, 4, seed=7, cache_dir=cache) == a
    # other indexed set, n or seed -> different key -> rescan (zip gone, so it fails)
    for args in [({"p1"}, 4, 7), ({"p0"}, 3, 7), ({"p0"}, 4, 8)]:
        with pytest.raises(FileNotFoundError):
            sample_unindexed(z, args[0], args[1], seed=args[2], cache_dir=cache)


def test_token_jaccard_values():
    assert token_jaccard("a b c", "b c d") == 0.5
    assert token_jaccard("A, b!", "a B") == 1.0
    assert token_jaccard("", "") == 0.0


def test_build_counts_types_and_dev_split():
    items = build_answer_set(_cfg(), _dataset(), _unindexed(), _question_llm(), _no)
    types = [i["type"] for i in items]
    assert (types.count("answerable"), types.count("unindexed"), types.count("trap")) == (6, 3, 2)
    assert len({i["qid"] for i in items}) == len(items)
    assert sum(i["split"] == "dev" for i in items) == 4
    assert all(i["split"] in ("dev", "test") for i in items)
    answerable = [i for i in items if i["type"] == "answerable"]
    trap_sources = {i["source_id"] for i in items if i["type"] == "trap"}
    assert not trap_sources & {i["source_id"] for i in answerable}  # disjoint draws
    assert all(i["gold"] == i["source_id"] and i["question"] for i in answerable)
    assert items == build_answer_set(_cfg(), _dataset(), _unindexed(), _question_llm(), _no)


def test_calib_set_excludes_answer_set_papers():
    ds = _dataset()
    excluded = frozenset(sorted(ds.docs)[:4])
    items = build_answer_set(
        _cfg(separate_set="calib", n_dev=0),
        ds,
        _unindexed(),
        _question_llm(),
        _no,
        exclude_ids=excluded,
    )
    assert items and not {i["source_id"] for i in items} & excluded


def test_calib_items_all_calib_split():
    items = build_answer_set(
        _cfg(separate_set="calib", n_dev=0), _dataset(), _unindexed(), _question_llm(), _no
    )
    assert {i["split"] for i in items} == {"calib"}


def test_load_calib_items_keeps_parsed_under_max_jaccard(tmp_path, monkeypatch):
    rows = [
        {"qid": "a", "split": "calib", "fallback": False, "jaccard": 0.1},
        {"qid": "b", "split": "calib", "fallback": False, "jaccard": 0.5},
        {"qid": "c", "split": "calib", "fallback": True, "jaccard": 0.0},
    ]
    (tmp_path / "calib_set.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    monkeypatch.setattr(arxiv, "ARXIV_DIR", tmp_path)
    assert [i["qid"] for i in load_calib_items(_cfg(separate_set="calib", max_jaccard=0.2))] == [
        "a"
    ]


def test_trap_and_unindexed_have_no_gold():
    items = build_answer_set(_cfg(), _dataset(), _unindexed(), _question_llm(), _no)
    for item in items:
        if item["type"] in ("trap", "unindexed"):
            assert item["gold"] is None
        assert 0.0 <= item["jaccard"] <= 1.0
        assert item["source_text"]


def test_screen_yes_flags_question():
    seen = []

    def screen(question):
        seen.append(question)
        return True

    items = build_answer_set(_cfg(), _dataset(), _unindexed(), _question_llm(), screen)
    assert len(seen) == 3  # only unindexed items are screened
    for item in items:
        assert item["flagged"] == (item["type"] == "unindexed")


def test_make_screen_parses_yes_and_no():
    from ragscope.eval.answer_set import make_screen

    ds = _dataset()
    pipeline = SimpleNamespace(run=lambda q, r, rr, k: SimpleNamespace(ranking={"d00": 1.0}))
    cfg = SimpleNamespace(retrieval=None, rerank=None, k=10)
    for reply, expected in [("Yes, it does.", True), (" yes", True), ("No.", False), ("", False)]:
        judge = FakeLLM(lambda p, s, reply=reply: reply)
        assert make_screen(pipeline, cfg, ds, judge, top=3)("q?") is expected
    assert SCREEN_PROMPT.startswith("Does")


def test_unparseable_question_marked_fallback():
    items = build_answer_set(_cfg(), _dataset(), _unindexed(), _question_llm(""), _no)
    assert all(i["fallback"] and i["question"] == "" for i in items if i["type"] != "trap")
    assert len(items) == 11  # kept, not dropped or retried
    preamble = build_answer_set(_cfg(), _dataset(), _unindexed(), _question_llm("Sure, here:"), _no)
    assert all(i["fallback"] for i in preamble if i["type"] == "answerable")


def test_cli_writes_set_and_stats(tmp_path, monkeypatch):
    import ragscope.data.beir
    import ragscope.llm
    import ragscope.pipeline

    z = _zip(tmp_path, [_rec(f"u{i}") for i in range(5)])
    ds = _dataset()
    llm_cfg = tmp_path / "llm.yaml"
    llm_cfg.write_text("backend: ollama\nmodel: fake-q\n", encoding="utf-8")
    pipe_cfg = tmp_path / "pipe.yaml"
    pipe_cfg.write_text(
        f"name: p\ndataset: arxiv\ncache_dir: {(tmp_path / 'cache').as_posix()}\n", encoding="utf-8"
    )
    cfg_path = tmp_path / "answer_eval.yaml"
    cfg_path.write_text(
        f"pipeline_config: {pipe_cfg.as_posix()}\n"
        f"question_llm: {llm_cfg.as_posix()}\njudge_llm: {llm_cfg.as_posix()}\n"
        f"generators: {{local: {llm_cfg.as_posix()}}}\ncross_check_llm: {llm_cfg.as_posix()}\n"
        "n_answerable: 6\nn_traps: 2\nn_unindexed: 3\nn_dev: 4\n",
        encoding="utf-8",
    )

    class StubPipeline:
        def __init__(self, cfg, dataset, **kw):
            pass

        def run(self, q, retrieval, rerank, k, **kw):
            return SimpleNamespace(ranking={"d00": 1.0, "d01": 0.5})

    def fake_make_client(cfg, cache_dir=None):
        return FakeLLM(lambda p, s: "No." if p.startswith(SCREEN_PROMPT[:10]) else "A question?")

    monkeypatch.setattr(ragscope.data.beir, "load_dataset", lambda name, split: ds)
    monkeypatch.setattr(ragscope.pipeline, "Pipeline", StubPipeline)
    monkeypatch.setattr(ragscope.llm, "make_client", fake_make_client)
    monkeypatch.setattr(arxiv, "ARXIV_DIR", tmp_path / "processed")

    result = CliRunner().invoke(
        app,
        ["build-answer-set", "-c", str(cfg_path), "--source", str(z)]
        + ["--results-dir", str(tmp_path / "results")],
    )
    assert result.exit_code == 0, result.output
    rows = [
        json.loads(line)
        for line in (tmp_path / "processed" / "answer_set.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(rows) == 11 and {r["type"] for r in rows} == {"answerable", "unindexed", "trap"}
    stats = json.loads(
        (tmp_path / "results" / "arxiv" / "answer_set_stats.json").read_text("utf-8")
    )
    assert stats["by_type"] == {"answerable": 6, "unindexed": 3, "trap": 2}
    assert stats["by_split"] == {"dev": 4, "test": 7}
    assert stats["prompt_version"] == "m3-v1" and stats["question_model"] == "fake"
    assert stats["flagged"] == 0 and stats["fallbacks"] == 0
    assert set(stats["jaccard"]) == {"min", "p25", "median", "p75", "max"}


def test_cli_calib_set_is_disjoint_from_answer_set(tmp_path, monkeypatch):
    import ragscope.data.beir
    import ragscope.llm
    import ragscope.pipeline

    z = _zip(tmp_path, [_rec(f"u{i}") for i in range(10)])
    ds = _dataset()
    llm_cfg = tmp_path / "llm.yaml"
    llm_cfg.write_text("backend: ollama\nmodel: fake-q\n", encoding="utf-8")
    pipe_cfg = tmp_path / "pipe.yaml"
    pipe_cfg.write_text(
        f"name: p\ndataset: arxiv\ncache_dir: {(tmp_path / 'cache').as_posix()}\n", encoding="utf-8"
    )
    cfg_path = tmp_path / "calib_set.yaml"
    cfg_path.write_text(
        f"pipeline_config: {pipe_cfg.as_posix()}\n"
        f"question_llm: {llm_cfg.as_posix()}\njudge_llm: {llm_cfg.as_posix()}\n"
        f"generators: {{local: {llm_cfg.as_posix()}}}\ncross_check_llm: {llm_cfg.as_posix()}\n"
        "separate_set: calib\nn_answerable: 3\nn_traps: 1\nn_unindexed: 3\nn_dev: 0\n",
        encoding="utf-8",
    )
    processed = tmp_path / "processed"
    processed.mkdir()
    m3 = [
        {"type": "answerable", "source_id": "d00"},
        {"type": "trap", "source_id": "d01"},
        {"type": "unindexed", "source_id": "u0"},
        {"type": "unindexed", "source_id": "u1"},
    ]
    (processed / "answer_set.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in m3), encoding="utf-8"
    )

    class StubPipeline:
        def __init__(self, cfg, dataset, **kw):
            pass

        def run(self, q, retrieval, rerank, k, **kw):
            return SimpleNamespace(ranking={"d00": 1.0})

    monkeypatch.setattr(ragscope.data.beir, "load_dataset", lambda name, split: ds)
    monkeypatch.setattr(ragscope.pipeline, "Pipeline", StubPipeline)
    monkeypatch.setattr(
        ragscope.llm,
        "make_client",
        lambda cfg, cache_dir=None: FakeLLM(
            lambda p, s: "No." if p.startswith(SCREEN_PROMPT[:10]) else "A question?"
        ),
    )
    monkeypatch.setattr(arxiv, "ARXIV_DIR", processed)

    result = CliRunner().invoke(
        app,
        ["build-answer-set", "-c", str(cfg_path), "--source", str(z)]
        + ["--results-dir", str(tmp_path / "results")],
    )
    assert result.exit_code == 0, result.output
    rows = [
        json.loads(line) for line in (processed / "calib_set.jsonl").read_text("utf-8").splitlines()
    ]
    assert {r["split"] for r in rows} == {"calib"}
    assert not {r["source_id"] for r in rows} & {"d00", "d01", "u0", "u1"}
    assert (tmp_path / "results" / "arxiv" / "calib_set_stats.json").is_file()
    assert (processed / "answer_set.jsonl").read_text("utf-8").count("\n") == 4  # untouched


def _slow_llm(peak, overlap_barrier=None):
    """Replies after a short wait and records the most calls in flight at once."""
    import threading
    import time

    lock, live = threading.Lock(), [0]
    first_pair = {"used": False}

    def fn(prompt, system):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
            should_wait = overlap_barrier is not None and not first_pair["used"]
            if should_wait and live[0] >= overlap_barrier.parties:
                first_pair["used"] = True
        if should_wait:
            try:
                overlap_barrier.wait()
            except threading.BrokenBarrierError:
                pass
        else:
            time.sleep(0.01)
        with lock:
            live[0] -= 1
        return f"Q about {prompt[-12:]}?"

    return FakeLLM(fn)


def test_parallel_build_matches_sequential_and_overlaps_calls():
    import threading

    seq_peak, par_peak = [0], [0]
    seq = build_answer_set(_cfg(llm_workers=1), _dataset(), _unindexed(), _slow_llm(seq_peak), _no)
    par = build_answer_set(
        _cfg(llm_workers=4),
        _dataset(),
        _unindexed(),
        _slow_llm(par_peak, overlap_barrier=threading.Barrier(2, timeout=5)),
        _no,
    )
    assert par == seq  # same items, same order, same split
    assert seq_peak[0] == 1
    assert par_peak[0] > 1


def test_parallel_screen_flags_same_questions():
    items = build_answer_set(
        _cfg(llm_workers=4),
        _dataset(),
        _unindexed(),
        _slow_llm([0]),
        lambda q: "1 beta" in q,  # only u1's abstract ends in "1 beta"
    )
    assert [i["qid"] for i in items if i["flagged"]] == ["unindexed-u1"]
