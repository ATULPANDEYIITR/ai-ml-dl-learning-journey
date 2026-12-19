#!/usr/bin/env python3
"""
Day 109: Generative Models
Understand how generative models learn data distributions, focusing on autoencoders, variational autoencoders, latent spaces and reconstruction loss.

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

DAY = 109
TOPIC = "Generative Models"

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
    x = 0.80
    mu = 0.50
    log_variance = -0.40
    epsilon = 0.25
    std = math.exp(0.5 * log_variance)
    z = mu + std * epsilon
    reconstruction_logit = 1.2 * z - 0.1
    x_hat = sigmoid(reconstruction_logit)
    reconstruction_bce = -(x * math.log(x_hat) + (1-x) * math.log(1-x_hat))
    kl = -0.5 * (1 + log_variance - mu*mu - math.exp(log_variance))
    beta = 1.0
    print(f"input={x:.3f}; encoder mu={mu:.3f}, log_var={log_variance:.3f}")
    print(f"reparameterized latent z={z:.4f}; decoder reconstruction={x_hat:.4f}")
    print(f"reconstruction BCE={reconstruction_bce:.4f}; KL={kl:.4f}; VAE loss={reconstruction_bce + beta*kl:.4f}")
    print("The epsilon sample is independent noise; gradients can flow through mu and std because epsilon is not learned.")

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
