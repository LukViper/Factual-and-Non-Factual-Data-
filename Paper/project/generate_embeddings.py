#!/usr/bin/env python3
"""
Generate semantic embeddings for claim text using Sentence Transformers.

Sentence Transformers is used because it produces dense, semantically
meaningful sentence vectors from a pretrained transformer, without any
paid/external API. That lets similar claims sit close together in vector
space even when they do not share the same words.

Only the `claim` column is embedded: it is the input (X) for this
experiment. Evidence is left out of the encoder on purpose so the model
cannot leak supporting documents into the representation. Evidence, ids,
and labels stay in metadata (or are dropped from memory) rather than
being concatenated into the text passed to the model.

Embeddings and metadata must keep identical row order: row i of
claim_embeddings.npy is the vector for the claim in row i of
metadata.csv. Downstream train/test splits and classifiers depend on
that alignment.

The 384-dimensional vector is the fixed-size semantic representation
produced by all-MiniLM-L6-v2: each claim, regardless of length, is mapped
to 384 numbers that capture its meaning.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Paths are relative to this script so it can be run from any working directory.
SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_FILE = SCRIPT_DIR / "converted_dataset.csv"
OUTPUT_DIR = SCRIPT_DIR / "embeddings"

MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
ENCODE_BATCH_SIZE = 32
# Outer chunk size: encode() still uses batch_size=32 internally, but writing
# each chunk to a memmap avoids holding a second full copy of the matrix.
WRITE_CHUNK_SIZE = 4096
REQUIRED_COLUMNS = ["id", "verifiable", "claim", "evidence"]
LABEL_MAP = {"factual": 1, "non-factual": 0}


def validate_columns(csv_path: Path) -> None:
    """Fail fast if the CSV is missing any required column."""
    header = pd.read_csv(csv_path, nrows=0)
    missing = [col for col in REQUIRED_COLUMNS if col not in header.columns]
    if missing:
        raise ValueError(
            f"CSV is missing required column(s): {missing}. "
            f"Found columns: {list(header.columns)}"
        )


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    """
    Load id/verifiable/claim only.

    Evidence is required to exist in the file, but it is not read. Loading
    that nested JSON would waste memory and it is not used as embedding input.
    """
    validate_columns(csv_path)

    df = pd.read_csv(
        csv_path,
        usecols=["id", "verifiable", "claim"],
        encoding="utf-8",
    )

    n_raw = len(df)

    # Light cleaning only: drop unusable claims and strip edges.
    # Do not remove stopwords, punctuation, or apply stemming/lemmatization;
    # the sentence embedding model relies on natural sentence structure.
    df = df.dropna(subset=["claim"])
    df["claim"] = df["claim"].astype(str).str.strip()
    df = df.loc[df["claim"] != ""].copy()
    df = df.reset_index(drop=True)

    n_dropped = n_raw - len(df)
    if n_dropped:
        print(f"Dropped {n_dropped} row(s) with null/empty claims.")

    unknown = set(df["verifiable"].unique()) - set(LABEL_MAP)
    if unknown:
        raise ValueError(
            f"Unexpected verifiable values: {sorted(unknown)}. "
            f"Expected only: {sorted(LABEL_MAP)}"
        )

    # Numeric target for classifiers; original string labels are preserved.
    df["label"] = df["verifiable"].map(LABEL_MAP).astype(np.int64)

    return df[["id", "verifiable", "label", "claim"]]


def encode_claims_incrementally(
    claims: list[str],
    output_path: Path,
) -> np.memmap:
    """Encode claims in chunks and write them directly to a .npy memmap."""
    model = SentenceTransformer(MODEL_NAME)
    n_records = len(claims)

    embeddings = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float32,
        shape=(n_records, EMBEDDING_DIM),
    )

    for start in range(0, n_records, WRITE_CHUNK_SIZE):
        end = min(start + WRITE_CHUNK_SIZE, n_records)
        print(f"Encoding claims {start:,}–{end - 1:,} of {n_records:,}")
        chunk_vectors = model.encode(
            claims[start:end],
            batch_size=ENCODE_BATCH_SIZE,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        embeddings[start:end] = chunk_vectors
        embeddings.flush()

    if embeddings.shape != (n_records, EMBEDDING_DIM):
        raise ValueError(
            f"Unexpected embedding shape {embeddings.shape}; "
            f"expected {(n_records, EMBEDDING_DIM)}"
        )

    return embeddings


def validate_embeddings(metadata: pd.DataFrame, embeddings: np.ndarray) -> None:
    """Row alignment and numeric sanity checks."""
    if len(metadata) != embeddings.shape[0]:
        raise ValueError(
            f"Metadata/embedding row mismatch: "
            f"len(metadata)={len(metadata)} vs embeddings.shape[0]={embeddings.shape[0]}. "
            "Row order must stay identical."
        )

    if not np.isfinite(embeddings).all():
        n_bad = int(np.size(embeddings) - np.isfinite(embeddings).sum())
        raise ValueError(
            f"Embeddings contain {n_bad} NaN or infinite value(s)."
        )


def main() -> None:
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(f"Source CSV not found: {SOURCE_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = load_and_clean(SOURCE_FILE)
    claims = metadata["claim"].tolist()

    embeddings_path = OUTPUT_DIR / "claim_embeddings.npy"
    metadata_path = OUTPUT_DIR / "metadata.csv"
    info_path = OUTPUT_DIR / "embedding_info.json"

    embeddings = encode_claims_incrementally(claims, embeddings_path)

    # Write metadata after encoding so its row order matches the .npy matrix.
    metadata.to_csv(metadata_path, index=False)

    validate_embeddings(metadata, embeddings)

    info = {
        "model": MODEL_NAME,
        "embedding_dimension": int(embeddings.shape[1]),
        "normalized": True,
        "source_file": SOURCE_FILE.name,
        "number_of_records": int(embeddings.shape[0]),
    }
    info_path.write_text(json.dumps(info, indent=4) + "\n", encoding="utf-8")

    n_factual = int((metadata["label"] == 1).sum())
    n_non_factual = int((metadata["label"] == 0).sum())

    print("Number of records:", info["number_of_records"])
    print("Embedding shape:", embeddings.shape)
    print("Embedding dimension:", embeddings.shape[1])
    print("Factual samples:", n_factual)
    print("Non-factual samples:", n_non_factual)
    print(f"Wrote {embeddings_path}")
    print(f"Wrote {metadata_path}")
    print(f"Wrote {info_path}")


if __name__ == "__main__":
    main()
