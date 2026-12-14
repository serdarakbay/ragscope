"""Retrieval metrics via ir_measures (pytrec_eval backend), returned per query."""

import ir_measures

# Our report name -> ir_measures name. MRR@10 is called RR@10 in ir_measures.
_MEASURES = {
    "nDCG@10": "nDCG@10",
    "R@5": "R@5",
    "R@10": "R@10",
    "R@100": "R@100",
    "MRR@10": "RR@10",
}
METRICS = list(_MEASURES)


def evaluate(
    qrels: dict[str, dict[str, int]], run: dict[str, dict[str, float]]
) -> dict[str, dict[str, float]]:
    """Return {metric: {query_id: value}} for every query in qrels.

    A query with no results in the run scores 0 (ir_measures would silently skip it,
    which inflates the mean).
    """
    parsed = {name: ir_measures.parse_measure(m) for name, m in _MEASURES.items()}
    by_measure = {m: name for name, m in parsed.items()}
    per_query = {name: dict.fromkeys(qrels, 0.0) for name in METRICS}
    for metric in ir_measures.iter_calc(parsed.values(), qrels, run):
        if metric.query_id in qrels:
            per_query[by_measure[metric.measure]][metric.query_id] = float(metric.value)
    return per_query
