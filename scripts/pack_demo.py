"""The corpus vectors for the image of the public demo, in half the size (docs/DEMO.md).

python scripts/pack_demo.py    # cache/embeddings/arxiv -> cache/demo_vectors
"""

import argparse
import shutil
from pathlib import Path

import numpy as np

from ragscope.config import load_config
from ragscope.retrieve.dense import model_slug


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/demo/serve.yaml"))
    cfg = load_config(parser.parse_args().config)
    name = f"{model_slug(cfg.retrieval.dense_model)}.npy"
    source, out = cfg.cache_dir / "embeddings" / cfg.dataset, cfg.cache_dir / "demo_vectors"
    shutil.rmtree(out, ignore_errors=True)  # one model only: the folder goes into the image
    out.mkdir(parents=True)
    np.save(out / name, np.load(source / name).astype(np.float16))
    shutil.copy(source / Path(name).with_suffix(".fingerprint"), out)
    print(*sorted(p.name for p in out.iterdir()), "->", out)


if __name__ == "__main__":
    main()
