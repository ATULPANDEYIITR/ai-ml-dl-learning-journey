#!/usr/bin/env python3
"""
Day 118: Production AI
Understand how AI models are exposed through APIs and production serving systems, and how monitoring covers drift, latency, errors and scalability.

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

DAY = 118
TOPIC = "Production AI"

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
    model = {"version":"classifier-2.1","weight":1.7,"bias":-0.2}
    requests = [
     {"id":"r1","feature":0.2,"latency_ms":34,"expected":0,"drift_score":0.10},
     {"id":"r2","feature":0.8,"latency_ms":41,"expected":1,"drift_score":0.18},
     {"id":"r3","feature":1.4,"latency_ms":125,"expected":1,"drift_score":0.72},
     {"id":"r4","feature":0.6,"latency_ms":51,"expected":1,"drift_score":0.22},
    ]
    records=[]
    for req in requests:
        probability = sigmoid(model["weight"]*req["feature"]+model["bias"])
        prediction = int(probability >= 0.5)
        records.append({**req,"probability":probability,"prediction":prediction,"error":prediction != req["expected"]})
    latencies=sorted(x["latency_ms"] for x in records)
    p95=latencies[min(len(latencies)-1,math.ceil(0.95*len(latencies))-1)]
    error_rate=sum(x["error"] for x in records)/len(records)
    drift=sum(x["drift_score"] for x in records)/len(records)
    print("Model:",model["version"],"| requests:",len(records),"| p95 latency:",p95,"ms")
    print(f"prediction error rate={error_rate:.2%}; mean drift score={drift:.3f}")
    for r in records: print(r["id"],"prediction=",r["prediction"],"probability=",round(r["probability"],3),"latency_ms=",r["latency_ms"])
    print("Operational gate:", "ATTENTION" if p95>100 or drift>0.5 else "HEALTHY")
    print("Production systems should monitor percentiles, not just averages, and compare drift with validated data-quality and outcome checks.")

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
