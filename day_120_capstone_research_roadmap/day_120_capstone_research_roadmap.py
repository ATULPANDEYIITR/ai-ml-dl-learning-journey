#!/usr/bin/env python3
"""
Day 120: Capstone + Research Roadmap
Build an end-to-end AI system covering data preparation, training, evaluation, deployment, monitoring and a structured research specialization roadmap.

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

DAY = 120
TOPIC = "Capstone + Research Roadmap"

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
    # Reproducible synthetic regression capstone: y = 2x + 1 + small deterministic noise.
    data=[(float(x),2.0*x+1.0+noise) for x,noise in [(0,-0.1),(1,0.1),(2,0.0),(3,-0.1),(4,0.1),(5,0.0),(6,0.1),(7,-0.1),(8,0.0),(9,0.1)]]
    train, validation, test = data[:6], data[6:8], data[8:]
    weight,bias,learning_rate=0.0,0.0,0.01
    for epoch in range(1,2001):
        grad_w=sum(2*(weight*x+bias-y)*x for x,y in train)/len(train)
        grad_b=sum(2*(weight*x+bias-y) for x,y in train)/len(train)
        weight-=learning_rate*grad_w; bias-=learning_rate*grad_b
    def rmse(rows):
        return math.sqrt(sum((weight*x+bias-y)**2 for x,y in rows)/len(rows))
    metrics={"train_rmse":rmse(train),"validation_rmse":rmse(validation),"test_rmse":rmse(test)}
    quality_gate=metrics["validation_rmse"]<0.20 and metrics["test_rmse"]<0.20
    artifact_hash=hashlib.sha256(f"{weight:.8f}:{bias:.8f}:seed-7".encode()).hexdigest()
    print(f"trained linear model: y={weight:.4f}x + {bias:.4f}; epochs=2000")
    print("metrics:",{k:round(v,5) for k,v in metrics.items()})
    print("artifact SHA-256:",artifact_hash)
    print("deployment decision:", "APPROVED" if quality_gate else "REJECTED")
    print("monitoring example: compare a production feature mean with the training mean before interpreting prediction shifts.")
    print("Research roadmap: formulate a question; read primary papers; reproduce a baseline; report uncertainty; benchmark compute and quality; publish code and limitations.")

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
