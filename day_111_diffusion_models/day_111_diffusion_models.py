#!/usr/bin/env python3
"""
Day 111: Diffusion Models
Understand diffusion models by following the forward corruption process and reverse denoising process, including noise schedules and timestep conditioning.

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

DAY = 111
TOPIC = "Diffusion Models"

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
    x0 = 0.75
    predicted_noise = 0.30
    schedule = [(1,0.90,0.90),(2,0.75,0.675),(3,0.60,0.405)]
    print(f"Original clean signal x0={x0:.3f}")
    for timestep, alpha, alpha_bar in schedule:
        observed_noise = 0.35
        xt = math.sqrt(alpha_bar)*x0 + math.sqrt(1-alpha_bar)*observed_noise
        x0_estimate = (xt - math.sqrt(1-alpha_bar)*predicted_noise)/math.sqrt(alpha_bar)
        alpha_previous = 1.0 if timestep == 1 else schedule[timestep-2][1]
        alpha_bar_previous = 1.0 if timestep == 1 else schedule[timestep-2][2]
        x_previous = math.sqrt(alpha_bar_previous)*x0_estimate + math.sqrt(1-alpha_bar_previous)*predicted_noise
        print(f"t={timestep}: alpha_bar={alpha_bar:.3f}, noisy_xt={xt:.4f}, estimated_x0={x0_estimate:.4f}, reverse_step={x_previous:.4f}")
    print("A learned denoiser estimates noise conditioned on timestep; schedule choice affects signal-to-noise at each step.")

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
