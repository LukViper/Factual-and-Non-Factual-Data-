#!/usr/bin/env python3
"""Load saved 23CSE301 demo model and predict factual / non-factual for a claim."""
from __future__ import annotations

import sys
from pathlib import Path

import joblib

MODEL = Path(__file__).resolve().parent / "models" / "demo_tfidf_svd500_logreg_4k.joblib"


def main() -> None:
    claim = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Kurupt is a priest."
    bundle = joblib.load(MODEL)
    X = bundle["scaler"].transform(
        bundle["svd"].transform(bundle["tfidf"].transform([claim]))
    )
    pred = int(bundle["clf"].predict(X)[0])
    proba = float(bundle["clf"].predict_proba(X)[0, 1])
    name = bundle["label_map"][pred]
    print(f"Claim: {claim}")
    print(f"Prediction: {name} (label={pred})")
    print(f"P(non-factual): {proba:.4f}")
    print(f"Model metrics (test): {bundle['metrics'].get('svd500_test_accuracy')}")


if __name__ == "__main__":
    main()
