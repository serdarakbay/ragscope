"""scripts/pack_demo.py: the demo loads what it writes."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from ragscope.data.dataset import Doc
from ragscope.retrieve.dense import encode_corpus_cached

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import pack_demo  # noqa: E402


def test_packed_vectors_load_in_the_demo(tmp_path, monkeypatch):
    vectors = np.array([[0.6, 0.8], [0.8, -0.6]], np.float32)
    encoder = SimpleNamespace(name="a/b", encode_passages=lambda texts: vectors)
    docs = {i: Doc(i, i, "text") for i in "xy"}
    encode_corpus_cached(encoder, docs, tmp_path / "embeddings" / "tiny")
    retrieval = {"method": "dense", "dense_model": "a/b"}
    fields = {"name": "d", "dataset": "tiny", "cache_dir": str(tmp_path), "retrieval": retrieval}
    config = tmp_path / "demo.yaml"
    config.write_text(yaml.safe_dump(fields), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["pack_demo.py", "--config", str(config)])
    pack_demo.main()
    _, packed, _ = encode_corpus_cached(encoder, docs, tmp_path / "demo_vectors", cached_only=True)
    assert packed.dtype == np.float16 and np.allclose(packed, vectors, atol=1e-3)
