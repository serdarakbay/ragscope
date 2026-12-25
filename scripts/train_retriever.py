"""LoRA on the dense retriever (docs/superpowers/specs/2026-12-25-m5-retriever-lora-design.md).

    python scripts/train_retriever.py --out cache/models/bge-base-lora-pilot

Needs peft, accelerate and datasets, which are not project dependencies. Mines the hard negatives
with the cached BM25 index and the cached embeddings, trains, and saves the model to --out.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ragscope.config import load_answer_eval_config, load_config
from ragscope.data.arxiv import ARXIV_DIR
from ragscope.data.beir import dataset_name, load_dataset
from ragscope.eval.answers import load_items
from ragscope.retrieve.bm25 import load_or_build_bm25
from ragscope.retrieve.dense import PREFIXES, encode_corpus_cached, model_slug

BASE = "BAAI/bge-base-en-v1.5"
SETS = ("answer", "calib", "confirm")
NEGATIVES_EACH, TOP, NEAR_COPY = 2, 20, 0.95
SEED = 42


def pick_negatives(rankings: list[list[str]], banned: set[str], each: int) -> list[str]:
    """The first `each` allowed papers of every ranking, no paper twice."""
    chosen: list[str] = []
    for ranking in rankings:
        allowed = [d for d in ranking if d not in banned and d not in chosen]
        chosen += allowed[:each]
    return chosen


def held_out(paper: str) -> bool:
    return int(hashlib.sha256(paper.encode()).hexdigest(), 16) % 10 == 0


def recall_at_1(model, rows: list[dict], docs) -> float:
    """Share of questions whose own abstract beats all other abstracts in `rows`."""
    prefix = PREFIXES[BASE][0]
    ids = sorted({d for r in rows for d in [r["gold"], *r["negatives"]]})
    q = model.encode([prefix + r["question"] for r in rows], normalize_embeddings=True)
    d = model.encode([docs[i].full_text for i in ids], normalize_embeddings=True, batch_size=32)
    best = (q @ d.T).argmax(axis=1)
    return float(np.mean([ids[b] == r["gold"] for b, r in zip(best, rows, strict=True)]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/arxiv/train_set.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=-1, help="for a quick try")
    args = parser.parse_args()
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss

    cfg = load_answer_eval_config(args.config)
    pipe_cfg = load_config(cfg.pipeline_config)
    data = load_dataset(pipe_cfg.dataset, pipe_cfg.split)
    docs, name = data.docs, dataset_name(pipe_cfg.dataset)
    items = [i for i in load_items(cfg, "train", "train_set.jsonl")[1] if i["type"] == "answerable"]
    sets_dir = ARXIV_DIR
    evaluation = {
        json.loads(line)["source_id"]
        for s in SETS
        for line in (sets_dir / f"{s}_set.jsonl").read_text("utf-8").splitlines()
    }
    assert not evaluation & {i["gold"] for i in items}, "training papers in an evaluation set"

    model = SentenceTransformer(BASE, local_files_only=True)
    model.max_seq_length = 512

    class Cached:  # the embeddings must come from the cache; nothing is encoded here
        name = BASE

        def encode_passages(self, texts):
            raise SystemExit(f"no cached embeddings for {model_slug(BASE)}")

    ids, emb, _ = encode_corpus_cached(
        Cached(), docs, Path(pipe_cfg.cache_dir) / "embeddings" / name
    )
    row = {d: n for n, d in enumerate(ids)}
    bm25, _ = load_or_build_bm25(docs, Path(pipe_cfg.cache_dir) / "bm25" / name)
    prefix = PREFIXES[BASE][0]
    vectors = model.encode([prefix + i["question"] for i in items], normalize_embeddings=True)
    rows = []
    for item, vec in zip(items, vectors, strict=True):
        dense = [ids[n] for n in np.argsort(-(emb @ vec))[:TOP]]
        sparse = list(bm25.search(item["question"], TOP))
        near = {
            d for d in {*dense, *sparse} if float(emb[row[d]] @ emb[row[item["gold"]]]) > NEAR_COPY
        }
        negatives = pick_negatives(
            [sparse, dense], evaluation | near | {item["gold"]}, NEGATIVES_EACH
        )
        if len(negatives) == 2 * NEGATIVES_EACH:
            rows.append(
                {"question": item["question"], "gold": item["gold"], "negatives": negatives}
            )
    train = [r for r in rows if not held_out(r["gold"])]
    check = [r for r in rows if held_out(r["gold"])]
    print(f"{len(items)} questions, {len(rows)} usable, train {len(train)}, check {len(check)}")
    del emb

    before = recall_at_1(model, check, docs)
    model.add_adapter(
        LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=32,
            lora_alpha=64,
            lora_dropout=0.1,
            target_modules=["query", "key", "value", "dense"],
        )
    )
    columns = {
        "anchor": [prefix + r["question"] for r in train],
        "positive": [docs[r["gold"]].full_text for r in train],
    } | {
        f"negative_{n}": [docs[r["negatives"][n]].full_text for r in train]
        for n in range(2 * NEGATIVES_EACH)
    }
    trainer = SentenceTransformerTrainer(
        model=model,
        args=SentenceTransformerTrainingArguments(
            output_dir=str(args.out) + "-checkpoints",
            num_train_epochs=5,
            max_steps=args.max_steps,
            per_device_train_batch_size=32,
            learning_rate=2e-4,
            warmup_steps=0.1,  # below 1: a share of all steps
            bf16=torch.cuda.is_available(),
            seed=SEED,
            save_strategy="no",
            logging_steps=10,
            report_to="none",
        ),
        train_dataset=Dataset.from_dict(columns),
        loss=CachedMultipleNegativesRankingLoss(model, scale=50.0, mini_batch_size=16),
    )
    trainer.train()
    after = recall_at_1(model, check, docs)
    print(f"held-out questions, own abstract first: {before:.3f} -> {after:.3f}")
    model.save_pretrained(str(args.out))
    info = {
        "base": BASE,
        "train": len(train),
        "check": len(check),
        "before": before,
        "after": after,
    }
    (args.out / "training.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    if torch.cuda.is_available():
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
