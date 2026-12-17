"""Fit the shared ranker on its reserved seed range and freeze it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from memrl_v2.config import RANKER_TRAIN_SEEDS, RANKER_VAL_SEEDS, SUITES, RunConfig, seed_list
from memrl_v2.ranker import RetrievalRanker


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the MemRL 2.0 retrieval ranker")
    parser.add_argument("--limit", type=int, default=None, help="Cap seeds in each range")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()
    cfg = RunConfig()
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    epochs = args.epochs if args.epochs is not None else cfg.ranker_epochs
    train_seeds = seed_list(RANKER_TRAIN_SEEDS, args.limit)
    val_seeds = seed_list(RANKER_VAL_SEEDS, args.limit)
    import random
    import numpy as np
    import torch
    random.seed(cfg.global_seed)
    np.random.seed(cfg.global_seed)
    torch.manual_seed(cfg.global_seed)
    ranker = RetrievalRanker(cfg)
    history = ranker.fit(train_seeds, val_seeds, SUITES, epochs)
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    ranker.save(cfg.ranker_path)
    meta = {
        "train_seeds": train_seeds,
        "val_seeds": val_seeds,
        "epochs": epochs,
        "threshold": ranker.threshold,
        "loss_history": history,
        "suites": list(SUITES),
    }
    Path(cfg.results_dir, "ranker_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"saved {cfg.ranker_path} threshold={ranker.threshold:.2f} "
        f"train={len(train_seeds)} val={len(val_seeds)} final_loss={history[-1]:.4f}"
    )


if __name__ == "__main__":
    main()
