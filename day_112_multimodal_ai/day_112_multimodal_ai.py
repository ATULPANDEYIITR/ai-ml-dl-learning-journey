#!/usr/bin/env python3
"""
Day 112: Multimodal AI
Understand systems that learn from and connect multiple data modalities, especially vision-language representations, image-text alignment and multimodal embeddings.

This standalone learning lab implements the core idea with deterministic sample data.
It uses only the Python standard library. It is an educational reference, not a replacement
for PyTorch, FAISS, Gymnasium, MLflow or a production inference platform.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from typing import Iterable, Sequence

DAY = 112
TOPIC = "Multimodal AI"

def sigmoid(value: float) -> float:
    """Numerically stable logistic function."""
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)

def normalize(vector: Sequence[float]) -> list[float]:
    """Return an L2-normalized copy; a zero vector remains zero."""
    magnitude = math.sqrt(sum(x*x for x in vector))
    return [x/magnitude for x in vector] if magnitude else [0.0 for _ in vector]

def cosine(first: Sequence[float], second: Sequence[float]) -> float:
    """Cosine similarity with dimension and zero-vector checks."""
    if len(first) != len(second):
        raise ValueError("Vectors must have equal dimensions.")
    denominator = math.sqrt(sum(x*x for x in first) * sum(y*y for y in second))
    return sum(x*y for x,y in zip(first,second))/denominator if denominator else 0.0

def softmax(logits: Sequence[float]) -> list[float]:
    """Stable softmax using a max-logit shift."""
    if not logits:
        raise ValueError("Softmax requires at least one logit.")
    maximum = max(logits)
    exponents = [math.exp(x-maximum) for x in logits]
    total = sum(exponents)
    return [x/total for x in exponents]

def run_demo() -> None:
    """Execute the day-specific algorithmic example."""
    text_embedding = normalize([0.80,0.10,0.20,0.00])
    image_embedding = normalize([0.75,0.15,0.25,0.05])
    unrelated_image = normalize([0.00,0.10,0.90,0.20])
    temperature = 0.10
    positive = cosine(text_embedding, image_embedding)
    negative = cosine(text_embedding, unrelated_image)
    contrastive_loss = math.log1p(math.exp(-(positive-negative)/temperature))
    fused = normalize([0.5*(a+b) for a,b in zip(text_embedding,image_embedding)])
    print(f"matched text-image similarity={positive:.4f}")
    print(f"unmatched similarity={negative:.4f}; pairwise contrastive loss={contrastive_loss:.6f}")
    print("normalized fused representation:", [round(v,4) for v in fused])
    print("Cross-modal retrieval ranks candidates by shared-space similarity; production encoders are trained, not hand-authored.")

def main() -> int:
    parser = argparse.ArgumentParser(description=f"Day {DAY}: {TOPIC}")
    parser.add_argument("--json", action="store_true", help="Emit a small machine-readable run summary.")
    args = parser.parse_args()
    try:
        print(f"AI / ML / DL LEARNING LAB | DAY {DAY}: {TOPIC}")
        print("=" * 78)
        run_demo()
        if args.json:
            print(json.dumps({"day": DAY, "topic": TOPIC, "status": "completed", "note": "Sample demonstration completed."}, indent=2))
        return 0
    except (ValueError, TypeError, ArithmeticError) as error:
        print(f"Input or calculation error: {error}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
