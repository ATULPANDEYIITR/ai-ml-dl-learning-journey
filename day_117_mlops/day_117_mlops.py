#!/usr/bin/env python3
"""
Day 117: MLOps
Understand operational practices for model versioning, experiment tracking, reproducibility, model registries and controlled deployment.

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

DAY = 117
TOPIC = "MLOps"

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
    runs = [
     {"run_id":"run-001","dataset":"dataset-v3","code":"git:7a12c9e","seed":11,"accuracy":0.91,"latency_ms":42,"artifact":"sha256:abc001"},
     {"run_id":"run-002","dataset":"dataset-v3","code":"git:7a12c9e","seed":11,"accuracy":0.94,"latency_ms":48,"artifact":"sha256:abc002"},
     {"run_id":"run-003","dataset":"dataset-v2","code":"git:1f90a2d","seed":19,"accuracy":0.96,"latency_ms":91,"artifact":"sha256:abc003"},
    ]
    minimum_accuracy, maximum_latency = 0.93, 70
    for run in runs:
        run["reproducible_lineage"] = bool(run["dataset"] and run["code"] and run["seed"] is not None and run["artifact"])
        run["eligible"] = run["accuracy"] >= minimum_accuracy and run["latency_ms"] <= maximum_latency and run["reproducible_lineage"]
        print(run["run_id"], "eligible=" + str(run["eligible"]), "accuracy=",run["accuracy"],"latency_ms=",run["latency_ms"])
    candidates = [r for r in runs if r["eligible"]]
    champion = max(candidates,key=lambda r:(r["accuracy"],-r["latency_ms"])) if candidates else None
    registry = {"name":"support-ticket-classifier","versions":[]}
    if champion:
        registry["versions"].append({"version":1,"run_id":champion["run_id"],"artifact":champion["artifact"],"stage":"Production"})
    print("Registry decision:", registry)
    print("Lineage binds dataset, source revision, random seed, metrics and artifact checksum to the same run.")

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
