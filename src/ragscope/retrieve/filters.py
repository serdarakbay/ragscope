"""Search only among papers of some categories or dates. Applied inside each retriever, so a narrow
filter still returns as many papers as there are, not what is left of an unfiltered top 100."""

from dataclasses import dataclass

import numpy as np


class NoMatch(ValueError):
    """No paper of the corpus passes the filter."""


@dataclass(frozen=True)
class PaperFilter:
    """Dates are ISO strings, both ends included. A paper needs one of the categories."""

    categories: tuple[str, ...] = ()
    date_from: str | None = None
    date_to: str | None = None

    def matches(self, meta: dict) -> bool:
        date = meta.get("date") or ""
        return (
            (not self.categories or not set(self.categories).isdisjoint(meta["categories"]))
            and (self.date_from is None or date >= self.date_from)
            and (self.date_to is None or date <= self.date_to)
        )

    def mask(self, ids: list[str], meta: dict[str, dict]) -> np.ndarray:
        """1.0 for the papers that match, in the order of `ids`: a weight for the BM25 scores."""
        return np.fromiter((self.matches(meta[i]) for i in ids), dtype=np.float32, count=len(ids))

    def for_qdrant(self):
        from qdrant_client import models

        must = []
        if self.categories:
            must.append(
                models.FieldCondition(
                    key="categories", match=models.MatchAny(any=list(self.categories))
                )
            )
        if self.date_from or self.date_to:
            must.append(
                models.FieldCondition(
                    key="date", range=models.DatetimeRange(gte=self.date_from, lte=self.date_to)
                )
            )
        return models.Filter(must=must)
