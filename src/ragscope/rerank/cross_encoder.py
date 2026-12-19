"""Cross-encoder reranking of the top-N candidates of a ranking."""

from ragscope.data.dataset import Doc
from ragscope.hf import load_local_first

RERANK_MODELS = ["BAAI/bge-reranker-base", "cross-encoder/ms-marco-MiniLM-L6-v2"]


def merge_reranked(ranking: dict[str, float], top_ids: list[str], scores: list[float]):
    """Put the reranked top docs first (by cross-encoder score), then the rest in original order.

    The tail keeps its order but gets scores strictly below every reranked score, so
    deeper metrics like Recall@100 still see the full candidate list.
    """
    head = dict(sorted(zip(top_ids, scores, strict=True), key=lambda x: (-x[1], x[0])))
    floor = min(scores) if scores else 0.0
    tail_ids = [d for d in ranking if d not in head]
    tail = {doc_id: floor - 1.0 - i for i, doc_id in enumerate(tail_ids)}
    return head | tail


class CrossEncoderReranker:
    def __init__(self, model_name: str, batch_size: int = 64, max_length: int = 512):
        import torch
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.batch_size = batch_size
        # Raw logits, not sigmoid: same order, but no ties from saturated/fp16-rounded
        # probabilities (ties would fall back to doc-id order).
        self.model = load_local_first(
            CrossEncoder, model_name, max_length=max_length, activation_fn=torch.nn.Identity()
        )
        if torch.cuda.is_available():
            self.model.half()

    def rerank(
        self, query: str, ranking: dict[str, float], docs: dict[str, Doc], top_n: int
    ) -> dict[str, float]:
        """`ranking` must be sorted best first (as our retrievers and fusion return it)."""
        top_ids = list(ranking)[:top_n]
        return merge_reranked(ranking, top_ids, self.score(query, top_ids, docs))

    def score(self, query: str, doc_ids: list[str], docs: dict[str, Doc]) -> list[float]:
        """Raw cross-encoder scores of the given docs, in input order (no reordering or merge)."""
        pairs = [(query, docs[d].full_text) for d in doc_ids]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return [float(s) for s in scores]
