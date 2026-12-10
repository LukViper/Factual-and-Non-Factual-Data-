"""python -m stacking_17 --size 4k --embedder tfidf"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from .runner import build_master, run_one

NEURAL_EMBEDDERS = ("minilm", "bert", "roberta", "t5")
ALL_EMBEDDERS = ("tfidf",) + NEURAL_EMBEDDERS


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="17-suite bases + top meta: normal & cross-fold stacking"
    )
    p.add_argument("--size", choices=["4k", "67k"], default="4k")
    p.add_argument(
        "--embedder",
        choices=list(ALL_EMBEDDERS),
        default="tfidf",
    )
    p.add_argument("--top-k-meta", type=int, default=3)
    p.add_argument(
        "--ratios",
        default="0,0.1,0.25,0.4",
        help="Cross-fold exchange ratios (comma-separated)",
    )
    p.add_argument("--all", action="store_true", help="All sizes × embedders")
    p.add_argument(
        "--hf-only",
        action="store_true",
        help="MiniLM/BERT/RoBERTa/T5 only (both sizes); skips TF-IDF",
    )
    p.add_argument("--master-only", action="store_true")
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if combined workbook already exists",
    )
    args = p.parse_args(argv)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.hf_only or args.force:
        # Clear leftover offline flags so HuggingFace can download real models.
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)

    if args.master_only:
        build_master()
        return

    ratios = [float(x) for x in args.ratios.split(",") if x.strip()]

    if args.hf_only:
        jobs = [(s, e) for s in ("4k", "67k") for e in NEURAL_EMBEDDERS]
    elif args.all:
        jobs = [(s, e) for s in ("4k", "67k") for e in ALL_EMBEDDERS]
    else:
        jobs = [(args.size, args.embedder)]

    force = bool(args.force or os.environ.get("FORCE"))
    for size, emb in jobs:
        marker = Path("results_stacking_17") / f"{size}_{emb}" / f"combined_{size}_{emb}.xlsx"
        if marker.exists() and not force:
            print(f"[skip] {marker}")
            continue
        run_one(
            size,
            emb,
            top_k_meta=args.top_k_meta,
            exchange_ratios=ratios,
        )

    build_master()


if __name__ == "__main__":
    main()
