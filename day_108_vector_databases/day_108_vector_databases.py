#!/usr/bin/env python3
"""
Day 108: Vector Databases
Understand vector databases as storage and retrieval systems for dense embeddings, including similarity measures, approximate-nearest-neighbour indexes and metadata filters.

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

DAY = 108
TOPIC = "Vector Databases"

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
    documents = [
        {"id":"doc-01","text":"vector search retrieves semantic neighbours","category":"engineering","embedding":[0.90,0.10,0.00,0.00]},
        {"id":"doc-02","text":"image encoders map pixels to vectors","category":"vision","embedding":[0.10,0.90,0.00,0.00]},
        {"id":"doc-03","text":"nearest neighbour search ranks embeddings","category":"engineering","embedding":[0.82,0.18,0.05,0.00]},
        {"id":"doc-04","text":"reinforcement learning optimizes policies","category":"research","embedding":[0.00,0.05,0.95,0.00]},
    ]
    query = [0.88, 0.12, 0.02, 0.00]
    category_filter = "engineering"
    candidates = [x for x in documents if x["category"] == category_filter]
    ranked = sorted(candidates, key=lambda x: (-cosine(query, x["embedding"]), x["id"]))
    print("Query vector:", query, "| metadata filter:", category_filter)
    for rank, item in enumerate(ranked[:2], 1):
        print(f"{rank}. {item['id']} cosine={cosine(query, item['embedding']):.4f} text={item['text']}")
    print("Indexing note: exact scan is O(N·d); ANN indexes trade a small amount of recall for lower search latency.")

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
