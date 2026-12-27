"""SPECTER3 and Qwen3-Reranker on LitSearch (rule: the ready-made models design doc, 2026-12-25).

    python scripts/try_models.py choose                     # the GPT-4 questions, four systems
    python scripts/try_models.py guard --system <name>      # used arXiv questions and BEIR dev
        --beir results/arxiv/models_guard_beir.json         # BEIR half already done on GitHub
    python scripts/try_models.py confirm --system <name>    # the authors' questions, once

`choose` never touches the authors' questions, and `confirm` stops unless the guard passed. Corpus
vectors and reranker scores are kept in cache/try_models, so a stopped run goes on.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from check_beir import BASE, DEPTH, WEIGHT, top
from check_litsearch import compare, group, read, recall

from ragscope.data.dataset import Doc
from ragscope.retrieve.bm25 import BM25Retriever
from ragscope.retrieve.dense import PREFIXES
from ragscope.retrieve.hybrid import weighted

TASK = "Given a query, find relevant scientific papers using their title and abstract."
SPECTER, RERANKER = "allenai/specter3-base", "Qwen/Qwen3-Reranker-0.6B"
RERANK_TOP, MIN_GAIN, MAX_LOSS = 50, 0.03, 0.02
MAX_JACCARD = 0.1799  # as in the evaluation configs: copied questions are left out
SYSTEMS = ("today", "specter3", "today+rerank", "specter3+rerank")


def paper_text(doc: Doc) -> str:
    return f"Title: {doc.title}\n\nAbstract: {doc.text}"


def reorder(ranking: dict[str, float], scores: dict[str, float]) -> dict[str, float]:
    """The scored papers first, best score first; the others follow in their old order."""
    first = dict(sorted(scores.items(), key=lambda item: (-item[1], item[0])))
    return first | {d: s for d, s in ranking.items() if d not in first}


def choose(groups: dict[str, dict[str, dict]]) -> str | None:
    """`groups[system][group]` is the comparison with today's system."""
    ok = [
        s
        for s, g in groups.items()
        if g["llm_specific"]["difference"]["mean"] >= MIN_GAIN
        and g["llm_broad"]["difference"]["mean"] >= -MAX_LOSS
    ]
    return max(ok, key=lambda s: groups[s]["llm_specific"]["tuned"], default=None)


class Searcher:
    """The four systems over one corpus."""

    def __init__(self, docs: dict[str, Doc], name: str, cache: Path = Path("cache/try_models")):
        self.docs, self.ids, self.name, self.cache = docs, list(docs), name, cache
        cache.mkdir(parents=True, exist_ok=True)
        self.bm25 = BM25Retriever(docs)

    def _vectors(self, model, label: str, texts: list[str], batch: int) -> np.ndarray:
        """Encoded in blocks, one file each: hours of work survive a stop."""
        blocks = []
        for start in range(0, len(texts), 10_000):
            path = self.cache / f"{self.name}__{label}__{start}.npy"
            if not path.is_file():
                emb = model.encode(
                    texts[start : start + 10_000],
                    batch_size=batch,
                    normalize_embeddings=True,
                    show_progress_bar=True,
                )
                np.save(path, emb.astype(np.float16))
            blocks.append(np.load(path))
        return np.vstack(blocks).astype(np.float32)

    def first_stage(
        self, system: str, questions: list[str], weight: float = WEIGHT
    ) -> list[dict[str, float]]:
        import torch
        from sentence_transformers import SentenceTransformer

        specter = system.startswith("specter3")
        model = SentenceTransformer(
            SPECTER if specter else BASE,
            local_files_only=True,
            model_kwargs={"dtype": torch.float16},
        )
        if specter:
            model.max_seq_length = 1024  # a longer abstract is cut, as bge cuts at 512
            texts = [paper_text(d) for d in self.docs.values()]
            prompt = f"Instruct: {TASK}\nQuery: "
        else:
            texts = [d.full_text for d in self.docs.values()]
            prompt = PREFIXES[BASE][0]
        emb = self._vectors(model, "specter3" if specter else "bge", texts, 32 if specter else 64)
        q = model.encode([prompt + t for t in questions], normalize_embeddings=True)
        dense = [top(row, self.ids) for row in q.astype(np.float32) @ emb.T]
        sparse = [self.bm25.search(t, DEPTH) for t in questions]
        return [weighted([s, d], [1 - weight, weight]) for s, d in zip(sparse, dense, strict=True)]

    def rerank(self, questions: list[str], runs: list[dict[str, float]]) -> list[dict[str, float]]:
        """Scores are kept per (question, paper): the two reranked systems share many pairs."""
        import torch
        from sentence_transformers import CrossEncoder

        path = self.cache / f"{self.name}__rerank.json"
        known = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        model = CrossEncoder(
            RERANKER,
            local_files_only=True,
            max_length=1024,
            prompts={"papers": TASK},
            default_prompt_name="papers",
            model_kwargs={"dtype": torch.float16},
        )
        for n, (question, run) in enumerate(zip(questions, runs, strict=True)):
            have = known.setdefault(question, {})
            new = [d for d in list(run)[:RERANK_TOP] if d not in have]
            if new:
                pairs = [(question, paper_text(self.docs[d])) for d in new]
                scores = model.predict(pairs, batch_size=16, show_progress_bar=False)
                have |= {d: float(s) for d, s in zip(new, scores, strict=True)}
            if n % 25 == 24 or n == len(questions) - 1:
                path.write_text(json.dumps(known), encoding="utf-8")
                print(f"reranked {n + 1}/{len(questions)}", flush=True)
        return [
            reorder(run, {d: known[q][d] for d in list(run)[:RERANK_TOP]})
            for q, run in zip(questions, runs, strict=True)
        ]

    def run(self, systems: list[str], questions: list[str]) -> dict[str, list[dict[str, float]]]:
        out: dict[str, list[dict[str, float]]] = {}
        for stage in dict.fromkeys(s.split("+")[0] for s in systems):
            out[stage] = self.first_stage(stage, questions)
        for s in systems:
            if s.endswith("+rerank"):
                out[s] = self.rerank(questions, out[s.split("+")[0]])
        return out


def beir_from(path: Path, system: str) -> dict:
    """The BEIR half of the guard as measured on GitHub, which ran SPECTER3 only."""
    if system != "specter3":
        raise SystemExit(f"{path} is about specter3, not {system}")
    sets = json.loads(path.read_text(encoding="utf-8"))["sets"]
    return {name: {"n": g["n"]} | g["hybrid"] for name, g in sets.items()}


def beir_here(system: str) -> dict:
    from check_beir import BEIR_IDS, evaluate, load_dataset

    out = {}
    for name in BEIR_IDS:
        data = load_dataset(name, "dev")
        qids = list(data.queries)
        runs = Searcher(data.docs, name).run(
            ["today", system], [q.text for q in data.queries.values()]
        )
        ndcg = {
            s: evaluate(data.qrels, dict(zip(qids, runs[s], strict=True)))["nDCG@10"] for s in runs
        }
        out[name] = {"n": len(qids)} | compare(
            *([ndcg[s][q] for q in qids] for s in (system, "today"))
        )
        print(name, json.dumps(out[name]), flush=True)
    return out


def passes(groups: dict[str, dict]) -> bool:
    """All three BEIR sets and arXiv must be there, and none may lose more than 0.02."""
    from check_beir import BEIR_IDS

    if missing := {*BEIR_IDS, "arxiv"} - groups.keys():
        raise SystemExit(f"the guard has no result for {sorted(missing)}")
    return all(g["difference"]["mean"] >= -MAX_LOSS for g in groups.values())


def check_guard(folder: Path, system: str) -> None:
    """The authors' questions are used once, and only for a system that passed the guard."""
    path = folder / "models_guard.json"
    if not path.is_file():
        raise SystemExit(f"run the guard first: no {path}")
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["system"] != system or not result["passes"]:
        raise SystemExit(f"{system} did not pass the guard in {path}")
    if (done := folder / "models_confirm.json").is_file():
        raise SystemExit(f"the confirmation was already run once: {done}")


def used_questions() -> list[dict]:
    """The 378 arXiv questions that earlier choices and tests have used."""
    from ragscope.data import arxiv

    items = []
    for name in ("calib", "answer", "confirm"):
        for i in read(arxiv.ARXIV_DIR / f"{name}_set.jsonl"):
            used = i["type"] == "answerable" and (name != "answer" or i["split"] == "dev")
            if used and not i["fallback"] and i["jaccard"] <= MAX_JACCARD:
                items.append(i)
    return items


def guard(system: str, beir: Path | None) -> dict:
    """The chosen system against today's on the 378 used arXiv questions and the BEIR dev splits."""
    from ragscope.data import arxiv

    out = beir_from(beir, system) if beir else beir_here(system)
    items = used_questions()
    docs = arxiv.load_arxiv(arxiv.ARXIV_DIR).docs
    runs = Searcher(docs, "arxiv").run(["today", system], [i["question"] for i in items])
    hits = {
        s: [float(i["gold"] in list(run)[:5]) for i, run in zip(items, runs[s], strict=True)]
        for s in runs
    }
    out["arxiv"] = {"n": len(items)} | compare(hits[system], hits["today"])
    return {"system": system, "passes": passes(out)} | out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("choose", "guard", "confirm"))
    parser.add_argument("--system", choices=SYSTEMS[1:], help="the chosen one")
    parser.add_argument("--beir", type=Path, help="guard: the BEIR half from GitHub")
    parser.add_argument("--data", type=Path, default=Path("data/raw/litsearch"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if (args.step == "choose") == (args.system is not None):
        parser.error("guard and confirm need --system, choose takes none")
    if args.step == "guard":
        result = guard(args.system, args.beir)
        print("passes:", result["passes"])
        out = args.results_dir / "arxiv" / "models_guard.json"
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        return
    if args.step == "confirm":
        check_guard(args.results_dir / "arxiv", args.system)

    docs = {
        str(p["corpusid"]): Doc(str(p["corpusid"]), p["title"] or "", p["abstract"] or "")
        for p in read(args.data / "corpus.jsonl")
    }
    wanted = ("llm_specific", "llm_broad") if args.step == "choose" else ("author_specific",)
    rows = [r for r in read(args.data / "queries.jsonl") if group(r) in wanted]
    systems = list(SYSTEMS) if args.step == "choose" else ["today", args.system]
    runs = Searcher(docs, "litsearch").run(systems, [r["query"] for r in rows])
    values = {
        s: [
            recall([str(g) for g in r["corpusids"]], ranking, 5 if r["specificity"] else 20)
            for r, ranking in zip(rows, runs[s], strict=True)
        ]
        for s in systems
    }
    at = {g: [n for n, r in enumerate(rows) if group(r) == g] for g in wanted}
    groups = {
        s: {g: compare(*([values[x][n] for n in at[g]] for x in (s, "today"))) for g in wanted}
        for s in systems[1:]
    }
    result = {"n": {g: len(i) for g, i in at.items()}, "systems": groups}
    if args.step == "choose":
        result["chosen"] = choose(groups)
    print(json.dumps(result, indent=1))
    out = args.results_dir / "arxiv" / f"models_{args.step}.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
