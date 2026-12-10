#!/usr/bin/env python3
"""
Split precomputed claim embeddings into train and test sets.

This script does not generate embeddings. It only loads claim_embeddings.npy
and metadata.csv, then splits X (claim vectors) and y (verifiable labels)
with a fixed random_state so the split is reproducible.

Row i of the embedding matrix must correspond to row i of metadata.csv.
That alignment is checked before splitting; if it fails, the split would
silently attach the wrong labels to vectors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SCRIPT_DIR = Path(__file__).resolve().parent
EMBEDDINGS_DIR = SCRIPT_DIR / "embeddings"

EMBEDDINGS_PATH = EMBEDDINGS_DIR / "claim_embeddings.npy"
METADATA_PATH = EMBEDDINGS_DIR / "metadata.csv"


def main() -> None:
    if not EMBEDDINGS_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Missing embeddings. Run generate_embeddings.py first.\n"
            f"Expected: {EMBEDDINGS_PATH} and {METADATA_PATH}"
        )

    # mmap avoids an extra full copy until train_test_split materializes splits.
    X = np.load(EMBEDDINGS_PATH, mmap_mode="r")
    metadata = pd.read_csv(METADATA_PATH, encoding="utf-8")

    if len(metadata) != X.shape[0]:
        raise ValueError(
            f"Metadata/embedding row mismatch: "
            f"len(metadata)={len(metadata)} vs embeddings.shape[0]={X.shape[0]}. "
            "Row order must stay identical."
        )

    if "label" not in metadata.columns:
        raise ValueError("metadata.csv is missing the 'label' column.")

    y = metadata["label"].to_numpy(dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    np.save(EMBEDDINGS_DIR / "X_train.npy", X_train)
    np.save(EMBEDDINGS_DIR / "X_test.npy", X_test)
    np.save(EMBEDDINGS_DIR / "y_train.npy", y_train)
    np.save(EMBEDDINGS_DIR / "y_test.npy", y_test)

    print("Train size:", X_train.shape[0], "Test size:", X_test.shape[0])
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_train factual / non-factual:", int((y_train == 1).sum()), "/", int((y_train == 0).sum()))
    print("y_test factual / non-factual:", int((y_test == 1).sum()), "/", int((y_test == 0).sum()))
    print(f"Wrote splits to {EMBEDDINGS_DIR}")


if __name__ == "__main__":
    main()
