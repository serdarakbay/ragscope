"""Run-to-run variance: how much answers to the same questions change between repeated runs."""

from itertools import combinations

_VIEWS = {
    "text_changed": lambda r: r["answer"],
    "abstain_flipped": lambda r: r["abstained"],
    "citations_changed": lambda r: tuple(sorted(r["cited_doc_ids"])),
}


def _share(by_run: list[dict[str, dict]], qids: list[str], view) -> float:
    """Share of questions whose view takes more than one value across the given runs."""
    return sum(len({view(run[q]) for run in by_run}) > 1 for q in qids) / len(qids)


def _shares(by_run: list[dict[str, dict]], qids: list[str]) -> dict[str, float]:
    return {name: _share(by_run, qids, view) for name, view in _VIEWS.items()}


def variance_summary(runs: list[list[dict]], repeats: list[int] | None = None) -> dict:
    """Shares of questions that change across `runs` (one row list per run, matched by qid).

    `repeats` are the repeat numbers used in the pair keys (default 1..n).
    """
    if repeats is not None and len(repeats) != len(runs):
        raise ValueError(f"{len(repeats)} repeat numbers for {len(runs)} runs")
    by_run = []
    for rows in runs:
        run: dict[str, dict] = {}
        for r in rows:
            if r["qid"] in run:
                raise ValueError(f"duplicate qid {r['qid']} within a run")
            run[r["qid"]] = r
        by_run.append(run)
    qids = sorted(by_run[0])
    if any(sorted(run) != qids for run in by_run):
        raise ValueError("variance needs runs that cover the same qids")
    if not qids:
        raise ValueError("variance needs at least one question")
    repeats = repeats or list(range(1, len(runs) + 1))
    pairs = {
        f"r{repeats[i]}-r{repeats[j]}": _shares([by_run[i], by_run[j]], qids)
        for i, j in combinations(range(len(runs)), 2)
    }
    return {"n_questions": len(qids), "n_runs": len(runs), **_shares(by_run, qids), "pairs": pairs}
