"""prefill_rewrites.py: parallel calls fill the cache that eval-retrieval's rewrites then read."""

import importlib.util
from pathlib import Path

from ragscope.llm import FakeLLM
from ragscope.llm.cache import CachedClient
from ragscope.rewrite import rewrite_query

spec = importlib.util.spec_from_file_location(
    "prefill_rewrites", Path(__file__).resolve().parents[1] / "scripts" / "prefill_rewrites.py"
)
prefill_rewrites = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prefill_rewrites)


def test_prefill_fills_cache_read_by_sequential_rewrites(tmp_path):
    fake = FakeLLM(lambda prompt, system: "a clearer search query")
    texts = [f"query {i}" for i in range(20)]
    fallbacks = prefill_rewrites.prefill(CachedClient(fake, tmp_path), texts, "rewrite", 3, 8)
    assert fallbacks == 0 and fake.calls == 20

    later = CachedClient(fake, tmp_path)  # a fresh client, as in a later eval-retrieval run
    for text in texts:
        r = rewrite_query(later, text, "rewrite", 3)
        assert r.cached and r.queries == ["a clearer search query"]
    assert fake.calls == 20  # every rewrite came from the cache
