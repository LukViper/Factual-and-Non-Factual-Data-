#!/usr/bin/env python3
"""
Train a conventional Logistic Regression baseline on frozen claim embeddings.

The Sentence Transformer is not fine-tuned here. Each claim is already a
384-d vector; this script only learns a linear decision boundary on those
fixed features.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

SCRIPT_DIR = Path(__file__).resolve().parent
EMBEDDINGS_DIR = SCRIPT_DIR / "embeddings"

X_TRAIN_PATH = EMBEDDINGS_DIR / "X_train.npy"
X_TEST_PATH = EMBEDDINGS_DIR / "X_test.npy"
Y_TRAIN_PATH = EMBEDDINGS_DIR / "y_train.npy"
Y_TEST_PATH = EMBEDDINGS_DIR / "y_test.npy"

TARGET_NAMES = ["non-factual", "factual"]


def main() -> None:
    missing = [
        path
        for path in (X_TRAIN_PATH, X_TEST_PATH, Y_TRAIN_PATH, Y_TEST_PATH)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing train/test files. Run prepare_dataset.py first.\n"
            "Missing:\n" + "\n".join(str(path) for path in missing)
        )

    X_train = np.load(X_TRAIN_PATH)
    X_test = np.load(X_TEST_PATH)
    y_train = np.load(Y_TRAIN_PATH)
    y_test = np.load(Y_TEST_PATH)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="binary")
    recall = recall_score(y_test, y_pred, average="binary")
    f1 = f1_score(y_test, y_pred, average="binary")
    matrix = confusion_matrix(y_test, y_pred)

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("Confusion matrix:")
    print(matrix)
    print()
    print("Classification report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=TARGET_NAMES,
            digits=4,
        )
    )


if __name__ == "__main__":
    main()
