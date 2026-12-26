from pathlib import Path

import pytest
from pydantic import ValidationError

from ragscope.config import RetrievalConfig, load_config
from ragscope.eval import CONFIG_ORDER

ROOT = Path(__file__).resolve().parents[1]


def test_load_fixture_config():
    cfg = load_config(ROOT / "configs" / "fixture.yaml")
    assert cfg.name == "fixture"
    assert cfg.dataset == "tests/fixtures/tiny"
    assert cfg.retrieval.method == "bm25"
    assert cfg.seed == 42


def test_base_merge_relative_to_file(tmp_path, monkeypatch):
    (tmp_path / "base.yaml").write_text("name: base\ndataset: scifact\nseed: 7\n")
    sub = tmp_path / "ablations"
    sub.mkdir()
    (sub / "child.yaml").write_text("base: ../base.yaml\nname: child\n")
    monkeypatch.chdir(ROOT)  # CWD must not matter

    cfg = load_config(sub / "child.yaml")

    assert cfg.name == "child"  # child wins
    assert cfg.seed == 7  # inherited from base
    assert cfg.dataset == "scifact"


def test_unknown_key_rejected(tmp_path):
    path = tmp_path / "typo.yaml"
    path.write_text("name: x\ndataset: fixture\nretreiver: bm25\n")
    with pytest.raises(ValidationError, match="retreiver"):
        load_config(path)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_dense_without_model_rejected(tmp_path):
    path = tmp_path / "dense.yaml"
    path.write_text("name: x\ndataset: scifact\nretrieval:\n  method: dense\n")
    with pytest.raises(ValidationError, match="dense_model"):
        load_config(path)


def test_bm25_cache_flag_defaults_off():
    assert RetrievalConfig().bm25_cache is False


def test_arxiv_configs_load():
    paths = sorted(
        p
        for p in (ROOT / "configs" / "arxiv").glob("*.yaml")
        if p.stem
        not in (
            "base",
            "answer_eval",
            "agent",
            "calib_set",
            "confirm_set",
            "train_set",
            "final_set",
            "final_frozen",
            "eval_frozen",
            "gate",
        )
    )
    cfgs = {p.stem: load_config(p) for p in paths}

    assert {c.name for c in cfgs.values()} == set(cfgs)  # names equal file stems
    assert set(cfgs) == set(CONFIG_ORDER) | {"serve"}
    for cfg in cfgs.values():
        assert cfg.dataset == "arxiv"
        assert cfg.retrieval.bm25_cache is True
    assert cfgs["serve"].k == 10
    assert cfgs["serve"].rerank.model is None


def test_answer_eval_config_loads_and_points_at_existing_files():
    from ragscope.config import load_answer_eval_config

    cfg = load_answer_eval_config(ROOT / "configs" / "arxiv" / "answer_eval.yaml")
    assert (cfg.n_answerable, cfg.n_unindexed, cfg.n_traps, cfg.n_dev) == (240, 40, 20, 50)
    assert set(cfg.generators) == {"local", "gemini"}
    for path in [cfg.pipeline_config, cfg.question_llm, cfg.judge_llm, cfg.cross_check_llm]:
        assert (ROOT / path).is_file()


def test_final_set_has_its_own_frozen_retrieval():
    """serve.yaml differs between checkouts; a file of its own is missing in an older one."""
    from ragscope.config import load_answer_eval_config

    cfg = load_answer_eval_config(ROOT / "configs" / "arxiv" / "final_set.yaml")
    assert cfg.pipeline_config == Path("configs/arxiv/final_frozen.yaml")
    frozen = load_config(ROOT / cfg.pipeline_config)
    r = frozen.retrieval
    assert (r.method, r.dense_model) == ("hybrid", "BAAI/bge-base-en-v1.5")
    assert (r.fusion, r.dense_weight, frozen.k) == ("weighted", 0.5, 10)
    assert frozen.rerank.model is None and frozen.dataset == "arxiv"


def test_docker_configs_change_only_the_addresses():
    from ragscope.config import load_llm_config

    docker, arxiv = (load_config(ROOT / "configs" / d / "serve.yaml") for d in ("docker", "arxiv"))
    assert docker.qdrant_url == "http://qdrant:6333"
    same = {"name": arxiv.name, "qdrant_url": arxiv.qdrant_url}
    assert docker.model_copy(update=same) == arxiv
    for name in ("ollama", "vllm"):
        docker_llm = load_llm_config(ROOT / "configs" / "docker" / f"{name}.yaml")
        host_llm = load_llm_config(ROOT / "configs" / "llm" / f"{name}.yaml")
        assert "host.docker.internal" in docker_llm.base_url
        assert docker_llm.model_copy(update={"base_url": host_llm.base_url}) == host_llm


def test_qdrant_address_can_come_from_the_environment(monkeypatch):
    path = ROOT / "configs" / "demo" / "serve.yaml"
    monkeypatch.delenv("QDRANT_URL", raising=False)
    assert load_config(path).qdrant_url == "http://127.0.0.1:6333"
    monkeypatch.setenv("QDRANT_URL", "https://cloud:6333")
    assert load_config(path).qdrant_url == "https://cloud:6333"


def test_the_demo_searches_like_the_server():
    demo, arxiv = (load_config(ROOT / "configs" / d / "serve.yaml") for d in ("demo", "arxiv"))
    assert demo.vector_store == "memory" and arxiv.retrieval.dense_weight == 0.5
    same = {"name": arxiv.name, "vector_store": arxiv.vector_store}
    assert demo.model_copy(update=same) == arxiv
